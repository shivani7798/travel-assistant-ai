# Travel AI Assistant Evaluation Report

*Auto-generated from API tests*

This report evaluates the Travel AI Assistant across two task types:

1. Train Policy Questions (RAG retrieval from policy documents)
2. Travel Planning (LLM itinerary generation)

Responses include latency and source attribution where applicable.

Note: The first query incurs additional latency due to model initialization and embedding loading. Subsequent queries are typically served from cache and respond much faster.

## Summary Tables


### RAG Questions

| Question | First Call Cache | First Call Latency (ms) | Second Call Cache | Second Call Latency (ms) |
|---------|------------------|-------------------------|-------------------|--------------------------|
| Can I refund my advance train ticket? | miss | 5986.7 | hit | 0.1 |
| What happens if my train is cancelled? | miss | 14.3 | hit | 0.1 |
| What should I do if my train is delayed by 30 minutes? | miss | 31.4 | hit | 0.1 |
| If I miss my train can I take the next one? | miss | 15.2 | hit | 0.1 |
| Can I change my ticket after booking? | miss | 13.4 | hit | 0.1 |
| How do I request a refund for a cancelled train? | miss | 14.2 | hit | 0.1 |
| Do I need to print my train ticket? | miss | 14.6 | hit | 0.1 |
| How far in advance can I book train tickets? | miss | 13.8 | hit | 0.1 |
| What is Delay Repay compensation? | miss | 12.7 | hit | 0.1 |
| What if I lose my train ticket? | miss | 13.4 | hit | 0.1 |
| Can someone else use my train ticket? | miss | 13.4 | hit | 0.1 |
| How do I cancel a train booking? | miss | 14.0 | hit | 0.1 |

### LLM Questions

| Question | First Call Cache | First Call Latency (ms) | Second Call Cache | Second Call Latency (ms) |
|---------|------------------|-------------------------|-------------------|--------------------------|
| Plan a 2 day trip to London | miss | 2.5 | hit | 0.1 |
| Plan a 3 day trip to Paris | miss | 1.0 | hit | 0.1 |
| Plan a weekend trip to Rome | miss | 1.0 | hit | 0.1 |
| Plan a cheap 2 day trip to Amsterdam | miss | 1.1 | hit | 0.1 |
| Suggest must-see attractions in Barcelona | miss | 1.7 | hit | 0.1 |
| I have only 4 hours in Paris between trains. What should I see? | miss | 3.4 | hit | 0.1 |

## System Metrics

Total Questions Tested: 18
RAG Queries: 12
LLM Queries: 6

Average First Call Latency (RAG): 513.1 ms
Average Cached Latency: 0.1 ms
Cache Hit Improvement: ~5131x faster responses

## Detailed Answers


### Can I refund my advance train ticket?

Based on Trainline policy documents: If your train is cancelled, you are entitled to a full refund regardless of your ticket type. If you have an Advance ticket, you may be able to travel on the next available train at the conductor's discretion, but this is not guaranteed. If you have an Off-Peak or Anytime ticket, you can generally travel on the next available train on the same day.

ADVANCE TICKET RULES:
- Non-refundable: you cannot get a cash refund.
- Exchangeable: you can change to a later train for a £10 fee plus any fare difference. Must be done before the train departs.
- Fixed train and seat reservation: only valid on the specific train booked.
- Delay Repay: eligible for compensation if the train is delayed 15+ minutes.
- Tip: Book as early as possible for the cheapest prices.

**Sources:** ["help_center", "refund_policy", "fare_conditions"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 5986.7

---



### What happens if my train is cancelled?

Based on Trainline policy documents: If your train is cancelled, you are entitled to a full refund regardless of your ticket type. If you have an Advance ticket, you may be able to travel on the next available train at the conductor's discretion, but this is not guaranteed. It is always better to exchange your ticket before departure if you know you will miss your train.

**Sources:** ["help_center", "refund_policy"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 14.3

---



### What should I do if my train is delayed by 30 minutes?

Based on Trainline policy documents: DELAY REFUNDS If your train is delayed by 15 minutes or more, you may be entitled to compensation under the Delay Repay scheme, regardless of ticket type. === DELAYS AND DISRUPTIONS === Yes, under the Delay Repay scheme, if your train arrives 15 minutes or more late at your destination, you may be entitled to compensation. Delay Repay is a compensation scheme that entitles passengers to a refund if their train is delayed.

DELAY REPAY COMPENSATION (Tier (30–59 minutes)):
A delay of 30 minutes entitles you to: 50% of the single fare.

How to claim:
Step 1: Keep your ticket or take a screenshot of your e-ticket.
Step 2: Note the time your train actually arrived at your destination.
Step 3: Submit your claim within 28 days of the delayed journey via:

Note: Season ticket holders receive a pro-rated daily compensation.
Source: delay_repay_policy

**Sources:** ["refund_policy", "help_center", "delay_repay_policy"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 31.4

---



### If I miss my train can I take the next one?

Based on Trainline policy documents: If you have an Off-Peak or Anytime ticket, you can generally travel on the next available train on the same day. If you have an Advance ticket, you may be able to travel on the next available train at the conductor's discretion, but this is not guaranteed. It is always better to exchange your ticket before departure if you know you will miss your train.

**Sources:** ["help_center", "refund_policy"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 15.2

---



### Can I change my ticket after booking?

Based on Trainline policy documents: Yes, a booking confirmation and receipt are sent to your registered email address after every purchase. Some older ticket types may require collection from a ticket machine (using your booking reference). Cannot change after train has departed.

**Sources:** ["help_center", "fare_conditions"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 13.4

---



### How do I request a refund for a cancelled train?

Based on Trainline policy documents: If your train is cancelled, you are entitled to a full refund regardless of your ticket type. HOW TO REQUEST A REFUND - Online: Log in to your Trainline account and navigate to 'My Bookings'. Contact Trainline customer service or request a refund via the app or website.

**Sources:** ["help_center", "refund_policy"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 14.2

---



### Do I need to print my train ticket?

Based on Trainline policy documents: No need to print or collect from a ticket machine. You may need to purchase a new ticket for travel and then apply for a refund after proving your original purchase. You can show it on your phone at ticket barriers or to train staff.

**Sources:** ["help_center", "fare_conditions"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 14.6

---



### How far in advance can I book train tickets?

Based on Trainline policy documents: TRAINLINE HELP CENTER - FREQUENTLY ASKED QUESTIONS Last updated: January 2025 === BOOKING === You can book tickets via the Trainline website (www.trainline.com) or the Trainline app. Advance tickets become available up to 12 weeks before travel for most routes. It is generally recommended to book as early as possible for Advance fares.

ADVANCE TICKET RULES:
- Non-refundable: you cannot get a cash refund.
- Exchangeable: you can change to a later train for a £10 fee plus any fare difference. Must be done before the train departs.
- Fixed train and seat reservation: only valid on the specific train booked.
- Delay Repay: eligible for compensation if the train is delayed 15+ minutes.
- Tip: Book as early as possible for the cheapest prices.

**Sources:** ["help_center", "fare_conditions"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 13.8

---



### What is Delay Repay compensation?

Based on Trainline policy documents: Delay Repay is a compensation scheme that entitles passengers to a refund if their train is delayed. === DELAYS AND DISRUPTIONS === Yes, under the Delay Repay scheme, if your train arrives 15 minutes or more late at your destination, you may be entitled to compensation. ELIGIBILITY You are eligible for Delay Repay compensation if: - Your train arrives at your destination 15 minutes or more late.

**Sources:** ["delay_repay_policy", "help_center", "refund_policy"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 12.7

---



### What if I lose my train ticket?

Based on Trainline policy documents: If you have an Advance ticket, you may be able to travel on the next available train at the conductor's discretion, but this is not guaranteed. It is always better to exchange your ticket before departure if you know you will miss your train. If you have an Off-Peak or Anytime ticket, you can generally travel on the next available train on the same day.

**Sources:** ["help_center", "fare_conditions"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 13.4

---



### Can someone else use my train ticket?

Based on Trainline policy documents: If you have an Off-Peak or Anytime ticket, you can generally travel on the next available train on the same day. For most tickets, you can use e-tickets displayed on your phone. If you have an Advance ticket, you may be able to travel on the next available train at the conductor's discretion, but this is not guaranteed.

**Sources:** ["help_center", "fare_conditions"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 13.4

---



### How do I cancel a train booking?

Based on Trainline policy documents: Log in to your Trainline account, go to 'My Bookings', select the booking, and choose 'Cancel & Refund'. If your train is cancelled, you are entitled to a full refund regardless of your ticket type. You can also choose to travel on an alternative train.

**Sources:** ["help_center", "refund_policy"]
**Response Type:** RAG
**Cache:** miss
**Latency:** 14.0

---



### Plan a 2 day trip to London

🗺️  2-DAY ITINERARY: LONDON
   Interests: sightseeing

DAY 1
  Morning:   London City Centre
             Explore the main square and historic streets.
  Afternoon: Local Museum
             Discover the city's history and culture.
  Evening:   Dinner at a local restaurant - try London's signature dishes.

DAY 2
  Morning:   Street Food Tour
             Sample local cuisine and regional specialties.
  Afternoon: Scenic Viewpoint
             Find the best panoramic views of the city.
  Evening:   Dinner at a local restaurant - try London's signature dishes.

TRAVEL TIPS FOR LONDON:
• Buy a multi-day city transport pass to save on metro and bus fares.
• Book popular attractions in advance to avoid long queues.
• Carry a portable charger and a downloaded offline map.
• Stay hydrated and wear comfortable walking shoes.

**Sources:** []
**Response Type:** LLM
**Cache:** miss
**Latency:** 2.5

---



### Plan a 3 day trip to Paris

🗺️  3-DAY ITINERARY: PARIS
   Interests: sightseeing

DAY 1
  Morning:   Eiffel Tower & Champ de Mars
             Climb the tower or picnic below. Best at sunset.
  Afternoon: Louvre Museum
             World's largest art museum. Book tickets in advance.
  Evening:   Dinner at a local restaurant - try Paris's signature dishes.

DAY 2
  Morning:   Montmartre & Sacré-Cœur
             Bohemian neighbourhood with stunning views.
  Afternoon: Seine River Cruise
             1-hour cruise past Notre-Dame and key landmarks.
  Evening:   Dinner at a local restaurant - try Paris's signature dishes.

DAY 3
  Morning:   Musée d'Orsay
             Impressionist masterpieces - Monet, Van Gogh, Renoir.
  Afternoon: Palace of Versailles
             Day trip - book the skip-the-line pass.
  Evening:   Dinner at a local restaurant - try Paris's signature dishes.

TRAVEL TIPS FOR PARIS:
• Buy a multi-day city transport pass to save on metro and bus fares.
• Book popular attractions in advance to avoid long queues.
• Carry a portable charger and a downloaded offline map.
• Stay hydrated and wear comfortable walking shoes.

**Sources:** []
**Response Type:** LLM
**Cache:** miss
**Latency:** 1.0

---



### Plan a weekend trip to Rome

🗺️  3-DAY ITINERARY: ROME
   Interests: sightseeing

DAY 1
  Morning:   Colosseum & Roman Forum
             Book timed entry tickets well in advance.
  Afternoon: Vatican Museums & Sistine Chapel
             Book skip-the-line tickets. Dress modestly.
  Evening:   Dinner at a local restaurant - try Rome's signature dishes.

DAY 2
  Morning:   Pantheon & Piazza Navona
             Free entry to the Pantheon; baroque fountains nearby.
  Afternoon: Trastevere Evening Walk
             Cobblestone streets, local restaurants, vibrant nightlife.
  Evening:   Dinner at a local restaurant - try Rome's signature dishes.

DAY 3
  Morning:   Borghese Gallery
             Must book in advance - outstanding Bernini sculptures.
  Afternoon: Palatine Hill & Circus Maximus
             Ancient chariot-racing arena and hilltop gardens.
  Evening:   Dinner at a local restaurant - try Rome's signature dishes.

TRAVEL TIPS FOR ROME:
• Buy a multi-day city transport pass to save on metro and bus fares.
• Book popular attractions in advance to avoid long queues.
• Carry a portable charger and a downloaded offline map.
• Stay hydrated and wear comfortable walking shoes.

**Sources:** []
**Response Type:** LLM
**Cache:** miss
**Latency:** 1.0

---



### Plan a cheap 2 day trip to Amsterdam

🗺️  2-DAY ITINERARY: AMSTERDAM
   Interests: sightseeing

DAY 1
  Morning:   Rijksmuseum
             Dutch masters including Rembrandt and Vermeer.
  Afternoon: Anne Frank House
             Book tickets online well in advance.
  Evening:   Dinner at a local restaurant - try Amsterdam's signature dishes.

DAY 2
  Morning:   Canal Cruise
             See the city from its famous waterways.
  Afternoon: Van Gogh Museum
             Largest collection of Van Gogh's works. Book ahead.
  Evening:   Dinner at a local restaurant - try Amsterdam's signature dishes.

TRAVEL TIPS FOR AMSTERDAM:
• Buy a multi-day city transport pass to save on metro and bus fares.
• Book popular attractions in advance to avoid long queues.
• Carry a portable charger and a downloaded offline map.
• Stay hydrated and wear comfortable walking shoes.

**Sources:** []
**Response Type:** LLM
**Cache:** miss
**Latency:** 1.1

---



### Suggest must-see attractions in Barcelona

🗺️  2-DAY ITINERARY: BARCELONA
   Interests: sightseeing

DAY 1
  Morning:   Sagrada Família
             Gaudí's masterpiece. Book tickets months in advance.
  Afternoon: Park Güell
             Mosaic terraces and city panoramas. Book ahead.
  Evening:   Dinner at a local restaurant - try Barcelona's signature dishes.

DAY 2
  Morning:   Las Ramblas & Gothic Quarter
             Stroll the famous boulevard and medieval streets.
  Afternoon: Barceloneta Beach
             Urban beach - sunbathe, swim, and eat fresh seafood.
  Evening:   Dinner at a local restaurant - try Barcelona's signature dishes.

TRAVEL TIPS FOR BARCELONA:
• Buy a multi-day city transport pass to save on metro and bus fares.
• Book popular attractions in advance to avoid long queues.
• Carry a portable charger and a downloaded offline map.
• Stay hydrated and wear comfortable walking shoes.

**Sources:** []
**Response Type:** LLM
**Cache:** miss
**Latency:** 1.7

---



### I have only 4 hours in Paris between trains. What should I see?

🗺️  1-DAY ITINERARY: PARIS
   Interests: sightseeing

DAY 1
  Morning:   Eiffel Tower & Champ de Mars
             Climb the tower or picnic below. Best at sunset.
  Afternoon: Louvre Museum
             World's largest art museum. Book tickets in advance.
  Evening:   Dinner at a local restaurant - try Paris's signature dishes.

TRAVEL TIPS FOR PARIS:
• Buy a multi-day city transport pass to save on metro and bus fares.
• Book popular attractions in advance to avoid long queues.
• Carry a portable charger and a downloaded offline map.
• Stay hydrated and wear comfortable walking shoes.

**Sources:** []
**Response Type:** LLM
**Cache:** miss
**Latency:** 3.4

---


