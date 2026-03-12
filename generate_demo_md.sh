#!/bin/bash

API="http://localhost:8000/ask"
OUT="demo_results.md"

echo "# Travel AI Assistant Evaluation Report" > $OUT
echo "" >> $OUT
echo "*Auto-generated from API tests*" >> $OUT
echo "" >> $OUT
echo "This report evaluates the Travel AI Assistant across two task types:" >> $OUT
echo "" >> $OUT
echo "1. Train Policy Questions (RAG retrieval from policy documents)" >> $OUT
echo "2. Travel Planning (LLM itinerary generation)" >> $OUT
echo "" >> $OUT
echo "Responses include latency and source attribution where applicable." >> $OUT
echo "" >> $OUT
echo "Note: The first query incurs additional latency due to model initialization and embedding loading. Subsequent queries are typically served from cache and respond much faster." >> $OUT
echo "" >> $OUT

echo "## Summary Tables" >> $OUT
echo "" >> $OUT

QUESTIONS=(
"Can I refund my advance train ticket?"
"What happens if my train is cancelled?"
"What should I do if my train is delayed by 30 minutes?"
"If I miss my train can I take the next one?"
"Can I change my ticket after booking?"
"How do I request a refund for a cancelled train?"
"Do I need to print my train ticket?"
"How far in advance can I book train tickets?"
"What is Delay Repay compensation?"
"What if I lose my train ticket?"
"Can someone else use my train ticket?"
"How do I cancel a train booking?"
"Plan a 2 day trip to London"
"Plan a 3 day trip to Paris"
"Plan a weekend trip to Rome"
"Plan a cheap 2 day trip to Amsterdam"
"Suggest must-see attractions in Barcelona"
"I have only 4 hours in Paris between trains. What should I see?"
)

RAG_ROWS=""
LLM_ROWS=""
ANSWERS=""
TOTAL_QUESTIONS=0
RAG_QUESTIONS=0
LLM_QUESTIONS=0
RAG_FIRST_SUM=0
RAG_FIRST_COUNT=0
CACHED_SECOND_SUM=0
CACHED_SECOND_COUNT=0

append_row() {
local current="$1"
local row="$2"
if [ -z "$current" ]; then
echo "$row"
else
printf '%s\n%s' "$current" "$row"
fi
}

call_api_and_parse() {
local question="$1"
local response
local curl_code
local http_code
local tmp_file
local attempt

tmp_file=$(mktemp)
attempt=1

while [ "$attempt" -le 4 ]
do
response=""
http_code="000"

curl_code=$(curl -s --max-time 90 -o "$tmp_file" -w "%{http_code}" -X POST "$API" -H "Content-Type: application/json" -d '{"question":"'"$question"'"}')
response=$(cat "$tmp_file")
http_code="$curl_code"

if [ "$curl_code" = "200" ] && [ "$http_code" -eq 200 ] 2>/dev/null; then
break
fi

# Retry common transient failures and rate limits.
if [ "$http_code" = "429" ] || [ "$http_code" = "500" ] || [ "$http_code" = "502" ] || [ "$http_code" = "503" ] || [ "$http_code" = "504" ] || [ "$http_code" = "000" ]; then
sleep $((attempt * 2))
attempt=$((attempt + 1))
continue
fi

break
done

rm -f "$tmp_file"

if [ "$curl_code" != "200" ] || [ -z "$response" ]; then
response='{"answer":"No response from API.","sources":"","latency_ms":"","cached":false,"status":"request_failed"}'
fi

python3 - "$response" "${http_code:-000}" <<'PY'
import sys, json
status = "ok"
http_code = str(sys.argv[2])
try:
	data = json.loads(sys.argv[1])
except Exception:
	data = {"answer": "Invalid JSON returned by API.", "sources": "", "latency_ms": "", "cached": False}
	status = "invalid_json"

answer = data.get("answer", "")
detail = data.get("detail", "")
sources = data.get("sources", "")
latency = data.get("latency_ms", "")
cached = data.get("cached", False)

if not answer and detail:
	answer = str(detail)
	status = "error_detail"

if answer == "No response from API.":
	status = "no_response"

if http_code != "200":
	status = f"http_{http_code}"

if isinstance(sources, list):
	source_count = len(sources)
	sources_text = json.dumps(sources, ensure_ascii=False)
elif isinstance(sources, str):
	source_count = 0 if sources.strip() in ("", "[]") else 1
	sources_text = sources
else:
	source_count = 0
	sources_text = ""

sep = "\x1f"

print(sep.join([
	answer.replace("\n", "|||"),
	sources_text.replace("\n", " "),
	str(latency),
	"hit" if cached else "miss",
	str(source_count),
	status,
]))
PY
}

for Q in "${QUESTIONS[@]}"
do
TOTAL_QUESTIONS=$((TOTAL_QUESTIONS + 1))

FIRST_PARSED=$(call_api_and_parse "$Q")
SECOND_PARSED=$(call_api_and_parse "$Q")

IFS=$'\x1f' read -r FIRST_ANSWER_FLAT FIRST_SOURCES FIRST_LATENCY FIRST_CACHE FIRST_SOURCE_COUNT FIRST_STATUS <<< "$FIRST_PARSED"
IFS=$'\x1f' read -r SECOND_ANSWER_FLAT SECOND_SOURCES SECOND_LATENCY SECOND_CACHE SECOND_SOURCE_COUNT SECOND_STATUS <<< "$SECOND_PARSED"

if [ -z "$FIRST_STATUS" ]; then
FIRST_STATUS="parse_error"
fi

if [ -z "$SECOND_STATUS" ]; then
SECOND_STATUS="parse_error"
fi

# If first call failed but second succeeded, promote second as primary data
if [ "$FIRST_STATUS" != "ok" ] && [ "$SECOND_STATUS" = "ok" ]; then
FIRST_ANSWER_FLAT="$SECOND_ANSWER_FLAT"
FIRST_SOURCES="$SECOND_SOURCES"
FIRST_LATENCY="$SECOND_LATENCY"
FIRST_CACHE="$SECOND_CACHE"
FIRST_SOURCE_COUNT="$SECOND_SOURCE_COUNT"
FIRST_STATUS="ok"
fi

if [ "$FIRST_STATUS" != "ok" ]; then
RESPONSE_TYPE="ERROR"
elif [ "${FIRST_SOURCE_COUNT:-0}" -gt 0 ]; then
RESPONSE_TYPE="RAG"
else
RESPONSE_TYPE="LLM"
fi

if [ "$FIRST_STATUS" != "ok" ] || [ -z "$FIRST_LATENCY" ]; then
FIRST_LATENCY="N/A"
fi

if [ "$SECOND_STATUS" != "ok" ] || [ -z "$SECOND_LATENCY" ]; then
SECOND_LATENCY="N/A"
fi

ROW="| $Q | $FIRST_CACHE | $FIRST_LATENCY | $SECOND_CACHE | $SECOND_LATENCY |"

ANSWER=$(echo "$FIRST_ANSWER_FLAT" | sed 's/|||/\n/g')
SOURCES="$FIRST_SOURCES"
CACHE_STATUS="$FIRST_CACHE"
LATENCY="$FIRST_LATENCY"

if [ "$RESPONSE_TYPE" = "RAG" ]; then
RAG_QUESTIONS=$((RAG_QUESTIONS + 1))
RAG_ROWS="$(append_row "$RAG_ROWS" "$ROW")"
elif [ "$RESPONSE_TYPE" = "LLM" ]; then
LLM_QUESTIONS=$((LLM_QUESTIONS + 1))
LLM_ROWS="$(append_row "$LLM_ROWS" "$ROW")"
fi

if [ "$RESPONSE_TYPE" = "RAG" ] && [[ "$FIRST_LATENCY" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
RAG_FIRST_SUM=$(awk "BEGIN {printf \"%.6f\", $RAG_FIRST_SUM + $FIRST_LATENCY}")
RAG_FIRST_COUNT=$((RAG_FIRST_COUNT + 1))
fi

if [ "$SECOND_CACHE" = "hit" ] && [[ "$SECOND_LATENCY" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
CACHED_SECOND_SUM=$(awk "BEGIN {printf \"%.6f\", $CACHED_SECOND_SUM + $SECOND_LATENCY}")
CACHED_SECOND_COUNT=$((CACHED_SECOND_COUNT + 1))
fi

# Avoid tripping API rate limiter during report generation (default 30/min).
sleep 4.0

ANSWERS="$ANSWERS

### $Q

$ANSWER

**Sources:** $SOURCES
**Response Type:** $RESPONSE_TYPE
**Cache:** $CACHE_STATUS
**Latency:** ${LATENCY}

---

"

done

echo "" >> $OUT
echo "### RAG Questions" >> $OUT
echo "" >> $OUT
echo "| Question | First Call Cache | First Call Latency (ms) | Second Call Cache | Second Call Latency (ms) |" >> $OUT
echo "|---------|------------------|-------------------------|-------------------|--------------------------|" >> $OUT
echo "$RAG_ROWS" >> $OUT

echo "" >> $OUT
echo "### LLM Questions" >> $OUT
echo "" >> $OUT
echo "| Question | First Call Cache | First Call Latency (ms) | Second Call Cache | Second Call Latency (ms) |" >> $OUT
echo "|---------|------------------|-------------------------|-------------------|--------------------------|" >> $OUT
echo "$LLM_ROWS" >> $OUT

if [ "$RAG_FIRST_COUNT" -gt 0 ]; then
AVG_RAG_FIRST=$(awk "BEGIN {printf \"%.1f\", $RAG_FIRST_SUM / $RAG_FIRST_COUNT}")
else
AVG_RAG_FIRST="N/A"
fi

if [ "$CACHED_SECOND_COUNT" -gt 0 ]; then
AVG_CACHED=$(awk "BEGIN {printf \"%.1f\", $CACHED_SECOND_SUM / $CACHED_SECOND_COUNT}")
else
AVG_CACHED="N/A"
fi

if [[ "$AVG_RAG_FIRST" =~ ^[0-9]+(\.[0-9]+)?$ ]] && [[ "$AVG_CACHED" =~ ^[0-9]+(\.[0-9]+)?$ ]] && [ "$AVG_CACHED" != "0.0" ]; then
CACHE_IMPROVEMENT=$(awk "BEGIN {printf \"%.0f\", $AVG_RAG_FIRST / $AVG_CACHED}")
else
CACHE_IMPROVEMENT="N/A"
fi

echo "" >> $OUT
echo "## System Metrics" >> $OUT
echo "" >> $OUT
echo "Total Questions Tested: $TOTAL_QUESTIONS" >> $OUT
echo "RAG Queries: $RAG_QUESTIONS" >> $OUT
echo "LLM Queries: $LLM_QUESTIONS" >> $OUT
echo "" >> $OUT
echo "Average First Call Latency (RAG): ${AVG_RAG_FIRST} ms" >> $OUT
echo "Average Cached Latency: ${AVG_CACHED} ms" >> $OUT
echo "Cache Hit Improvement: ~${CACHE_IMPROVEMENT}x faster responses" >> $OUT

echo "" >> $OUT
echo "## Detailed Answers" >> $OUT
echo "$ANSWERS" >> $OUT

echo "Report generated in $OUT"
