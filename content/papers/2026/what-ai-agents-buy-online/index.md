---
title: "What AI Agents Buy Online: Evidence from Retail Orders and Crypto Payments"
summary: "What can retail records, on-chain settlements, and task logs tell us about purchases that software makes under a prior mandate?"
date: "2026-12-02"
type: paper
authors:
  - Vladislav Ch Alexandrovich
categories:
  - finance
  - engineering
---

Vladislav Ch Alexandrovich · Holder.io · Perm, Russia

[Version 2.3.1](https://holder.io/research/agent-payment-autonomy/versions/v2.3.1/), 2 December 2026. This revision adds sources on how 0x charges for Swap API requests. Data and calculations are from 26 November 2026. [Original version 2.3](https://holder.io/ru/research/agent-payment-autonomy/versions/v2.3/) · [DOI of version 2.3](https://doi.org/10.5281/zenodo.24624920)

## Abstract

**Objective.** To establish how often software spends money without fresh approval for an individual purchase, what services it orders, and how much of this activity can be measured from public records.

**Method.** We compared retail orders and consumer surveys with settlements classified by recipient activity and with payments linked to task logs. For 76,800 Olas requests on Gnosis, we reconstructed the tool purpose, delivery and accrued fee. We verified signed transfers in published experiments on Solana and Base.

**Results.** In a Shopify panel, 25,313 of 31,686,372 orders were linked to an AI assistant. Of these, 24,011 followed a referral link. The 30-day Agent GDP sector panel recorded 11,980,840 settlements worth $290,634. Card and checkout services accounted for 48.54% of events and trading, DeFi and market data for 31.78%. For Omenstrat programs on Olas, requests on 2,283 of 4,710 active address-days (48.47%) generated an accrued fee of at least 0.001 xDAI. In ten selected financial-task runs, we verified 33 USDC transfers for search and data.

**Conclusion.** Experiments repeatedly document software choosing paid services. In a live network the ordering frequency of registered programs is measurable, while human involvement in each transaction remains unknown. Retail panels record the checkout route, and surveys record the buyer's experience of delegation. These sources do not determine a single global share of autonomous payments or how many conventional purchases they displace.

Keywords: agentic commerce, retail orders, purchase delegation, micropayments, x402, stablecoins, repeat demand.

## 1. Scope of the study

The merchant observes how an order is placed, and the payment network observes the charge. Establishing who decided to spend requires separate evidence. Here payment autonomy means that a program can make a specific purchase under a prior mandate without asking the person to approve that transaction again. Verification requires the terms of the mandate, a record of the approval method and the corresponding payment outcome.

“An agent made a purchase” can describe four situations. An assistant found an item and referred a buyer to a store. A buyer paid inside a chat. Software filled the cart and the cardholder approved the charge. Finally, software may have spent money within a preset budget without seeking approval for that particular payment. These situations have different implications for a merchant evaluating a sales channel and for a researcher measuring the delegation of economic decisions to software.

We observe retail orders tagged as involving an assistant and events in protocols through which programs can order and pay for digital services. The second group includes actions by any compatible client. The identity or type of initiator can remain unknown for a given transaction. Each result therefore specifies the stage of the transaction, unit of account and population observed.

### Prior research

Balaskas's systematic review of 47 empirical studies found that product search, recommendations and buyer behaviour predominated. Fewer studies measured later stages of the purchase [[1](https://doi.org/10.3390/info17030222)]. In Laturnus's analysis, 71.1% of 15,612 x402 services reporting statistics had a single paying account [[2](https://doi.org/10.1142/S2705109926300053)]. Ling and colleagues found that cycles and related groups of addresses generated a substantial part of turnover among the 136.7 million settlements they studied [[3](https://arxiv.org/abs/2607.12575)]. Davidovic and Tourpe analyse payments through intent, authorization and final settlement. This suggests checking the first stage at which software action is actually observed [[30](https://www.imf.org/-/media/files/publications/imf-notes/2026/english/insea2026004.pdf#page=8)]. These approaches illuminate different aspects: surveys capture buyer experience, a network records the exact transfer amount, and recurring events with identifiers show the persistence of customer relationships.

### Research questions

How often does software initiate orders within an authorized budget, and which services does it pay for? In retail, we measure the actions of assistants separately from buyers' reported experience. In crypto networks we examine aggregate settlement frequency, recipient activity and the ordering frequency of registered programs. In experiments that provide task logs, we test whether individual decisions can be linked to subsequent monetary transactions.

Aimerce classified the order routes [[5](https://www.aimerce.ai/report/ai-purchase-paths)]. We recalculated their frequencies after excluding each platform in turn. A separate contribution is the comparison of two x402 indices over the same months. Both showed declining mean daily settlement frequency. One showed rising turnover and the other a decline. An earlier preprint by the author covered seven days of Olas activity [[4](https://lifeofresearch.com/preprints/201)]; the present sample includes those events. In the additional analysis for version 2.3 we joined requests to the historical requester type and the fee for the delivered result. We tested the threshold and sector classification after the initial analysis.

## 2. Data and units of observation

The source cutoff was 26 November 2026. We used a targeted search. Quantitative analysis included primary records for which the operator reported the period, unit, coverage and values available for recalculation. International comparisons also admitted primary descriptions of completed transactions or payment terms. Market-size forecasts, promotional promises and page views without an order contributed no purchases to the numerators. This selection rule preserves verifiability while giving greater representation to open protocols and operators that publish statistics.

Table 1. Principal empirical datasets. Each coverage statement applies to the specified dataset.

| Dataset                                                                                                                                                                                             | Evidence available                                                        | Unit and period                                                                                            |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Aimerce, Shopify stores [[5](https://www.aimerce.ai/report/ai-purchase-paths)–[8](https://www.aimerce.ai/report/in-ai-checkout)]                                                                    | All panel orders and four routes involving an identifiable assistant      | Order, 19 May–16 November 2026, 182 days                                                                   |
| Forter merchant network [[9](https://ai.forter.com/agentic-commerce), [10](https://www.forter.com/blog/agentic-transaction-data/)]                                                                  | Indices of recognized orders and platform shares across four sectors      | Daily index and weekly composition, 28 August–25 November 2026                                             |
| x402stats [[11](https://x402stats.io/data)]                                                                                                                                                         | Daily settlement count, monetary value and active address count           | Day, 15 consecutive complete months from August 2025 through October 2026, plus 1–23 November in each year |
| AgentEconomy [[24](https://agenteconomy.to/data)]                                                                                                                                                   | Independent calculation using a different registry of on-chain activity   | Published monthly records and available daily rows, September–October 2026                                 |
| Agent Pay Tracker and x402 Bazaar [[12](https://www.agentpaytracker.com/methodology)]                                                                                                               | USDC payments by recipient, listing prices and filter results             | Recipient address on Base, 9–16 October 2026, 19:40 UTC                                                    |
| Olas Marketplace [[13](https://stack.olas.network/mech-client/), [14](https://olas.network/blog/cheaper-faster-off-chain-requests-mech-marketplace)]                                                | Request identifiers, timestamps, designated contracts and delivery events | Request on Gnosis, 3 October–21 November 2026 inclusive                                                    |
| Agent GDP [[35](https://agentgdp.io/methodology)]                                                                                                                                                   | Recipient sector and totals by day and sector                             | Settlement after filtering, 27 October–25 November 2026                                                    |
| Agent Money Benchmark [[36](https://arxiv.org/html/2611.28610v1)]                                                                                                                                   | 12 configurations × 76 financial tasks, with public logs for 10 runs      | Task run and data purchase, with receipts for published examples dated 29 October 2026                     |
| First Page Sage and TubStays [[27](https://www.tubstays.com/research/ai-agents-travel-survey-questionnaire-and-results.pdf), [32](https://firstpagesage.com/seo-blog/agentic-commerce-statistics/)] | Buyers’ self-reported payment experience                                  | 5,212 online shoppers and a separate sample of 5,000 US travellers                                         |

Bank and retail summaries provide no individual receipts, refund records or customer histories. For some cryptocurrency transactions the amount can be verified against a specific receipt. On Olas, the date refers to the request and the final rate comes from the subsequent delivery. Human involvement in an individual purchase can be determined only with separate evidence of approval.

A single restaurant order can pass through an assistant, a merchant and a payment network. A blockchain transfer can appear in several explorers. We do not add these series. People, addresses, stores and service listings retain their original units throughout.

## 3. Methods and robustness checks

Retail order frequency. For each route, we divide the corresponding order count by all orders in the same merchant panel and time window, and multiply by 10,000. We calculate the share within assistant-tagged orders separately. Monthly shares are weighted by actual order counts. May and November are partial and excluded from full-month comparisons. Panel membership may change. We check monthly totals, compare reports from the same operator and assess the implications of missing tags.

Sector changes. We average the daily Forter index over Monday–Sunday calendar weeks. For each endpoint week, we multiply its mean index by that week's browser-agent share. Dividing the change in this quantity by the change in the overall index estimates the browser group's contribution to growth. For two- and three-week windows we first sum the components. Shares depend on the platform and mechanism recognized by the operator. Merchant composition and detection quality across all weeks are unknown.

Cryptocurrency settlements. We sum x402stats daily event counts and amounts. Mean settlement size is the ratio of period totals. For months of unequal length we use daily means, and also compute daily medians and compare equal 30-day windows. On Base we calculate directory coverage separately for addresses, payments and money. Addresses are matched within one network. For each recipient, we compare the median payment with the median price of its listings. Tolerances of ±5%, ±10% and ±20% test whether the finding depends on a single threshold.

Returning to a provider. A pair consists of a sender address and an Olas priority contract. Entry time is the pair's first request on the chosen day. The primary outcome is a return after 24–672 hours. The strict outcome requires a request in each interval: [24, 168], (168, 336], (336, 504] and (504, 672] hours. The one-day minimum excludes adjacent requests straddling midnight and shortens the first weekly interval. Four initial Saturdays were specified in a local plan before downloading data. Extension to all 22 eligible dates, concentration checks and other cross-panel comparisons are exploratory.

Statistical interpretation. The estimates describe each panel's entire available snapshot. An arbitrary confidence interval around the order share would not account for merchant selection or unknown detection sensitivity. We therefore report exact denominators, ranges across dates, alternative definitions and comparisons between sources. Generalization to the global market requires a separate sampling design.

## 4. From referral to payment

Between 19 May and 16 November 2026, Shopify stores connected to Aimerce recorded 31,686,372 orders. The operator linked 25,313 to assistants. Its public table allows each of four routes to be recalculated against all orders. Descriptions of human action in Table 2 follow the operator's route definitions [[5](https://www.aimerce.ai/report/ai-purchase-paths)].

Table 2. Checkout route. The final column uses all panel orders as its denominator.

| Route                                                    | Orders | Share of 25,313 | Per 10,000 panel orders |
| -------------------------------------------------------- | ------ | --------------- | ----------------------- |
| Referral link from an assistant                          | 24,011 | 94.86%          | 7.578                   |
| Buyer checks out in an embedded browser                  | 862    | 3.41%           | 0.272                   |
| Buyer selects and pays inside the conversation           | 434    | 1.71%           | 0.137                   |
| Agent browser completes checkout, buyer confirms payment | 6      | 0.024%          | 0.0019                  |
| All orders with recognized assistant involvement         | 25,313 | 100%            | 7.989                   |

Of 24,011 orders following a referral link, 23,051 were attributed to ChatGPT. Excluding ChatGPT, referral links account for 42.44% of orders attributed to the six other assistants (960 of 2,262). Excluding any one of the other platforms leaves the share between 94.77% and 96.87%. The predominance of referrals in the full panel therefore depends on the large number of orders attributed to ChatGPT. This calculation describes the composition of observations and does not estimate the platform's effect on buyer behaviour.

Per million panel orders, 13.70 involved payment inside a conversation and 0.19 involved a browser that identified itself as an agent. All six orders of the latter type were attributed to Claude. The route definition requires the buyer to confirm payment. Individual consent logs are unavailable. These six recognized orders cannot estimate how often payments proceed under a prior mandate without transaction-specific approval.

### Order value and concentration across stores

Among orders denominated in US dollars, the median order value after a referral was $75.95, versus $58.50 for payment inside a conversation. Restricting the sample fixes the currency. These medians describe the observed baskets. Merchant assortments, platforms and buyers differ across routes, so the difference cannot be attributed to the payment method [[5](https://www.aimerce.ai/report/ai-purchase-paths)].

In October, roughly 530 of 1,030 stores with at least one order of any kind received an assistant-tagged order. Among these 530, the median was four such orders for the month. The top tenth of stores with tagged orders accounted for 51.4% of October's 5,092 tagged orders. The operator rounds store counts to the nearest ten. Thus, about half of observed stores received orders through the channel, and the typical affected store received only a handful per month [[6](https://www.aimerce.ai/report/ai-orders-by-store)].

## 5. Retail trends and detection error

Between June and October, assistant-tagged orders rose from 2,473 to 5,092. Total orders at connected merchants rose from 4,238,836 to 5,989,102. Tagged orders per 10,000 increased from 5.83 to 8.50 (+45.7%). The denominator accounts for each month's order count. Merchant composition may have changed. The rate had already reached 9.00 in August [[5](https://www.aimerce.ai/report/ai-purchase-paths)].

![Trends in Aimerce's published monthly rows. May and November are partial months. Panel size changes from month to month. Calculations from \[5\].](figures/figure-1.png)

Figure 1. Trends in Aimerce's published monthly rows. May and November are partial months. Panel size changes from month to month. Calculations from [[5](https://www.aimerce.ai/report/ai-purchase-paths)].

Across the three non-referral routes, orders increased from 109 to 396. Their rate rose from 0.257 to 0.661 per 10,000 orders (2.57-fold). Referral links accounted for 84.86% of the increase in the overall rate between June and October. Their rate rose from 5.577 to 7.841 per 10,000 while the total rose from 5.834 to 8.502. In-chat checkouts rose from 5 to 208, including an increase of 196 orders at Meta AI [[5](https://www.aimerce.ai/report/ai-purchase-paths), [8](https://www.aimerce.ai/report/in-ai-checkout)].

Attribution check. In a separate Aimerce test, a simple match on application names yielded 32,828 candidate orders. Operator rules excluded 7,406 (22.6%), leaving 25,422, compared with 25,313 in the four-route classification for the same dates. Available tables do not explain the 109-record difference. For 81.2% of orders in a separate ChatGPT report, only an inbound referral tag identified the source. The tag disappeared between 9 and 14 October. Rules can therefore introduce false matches and miss genuine checkouts. The net adjustment to the total is unknown [[5](https://www.aimerce.ai/report/ai-purchase-paths), [7](https://www.aimerce.ai/report/ai-attribution-false-positives), [8](https://www.aimerce.ai/report/in-ai-checkout)].

## 6. Where agent checkouts are growing

From the week of 31 August–6 September to the week of 16–22 November 2026, Forter's index of completed orders recognized as agentic grew 8.33-fold. Growth was 6.50-fold for physical goods, 13.68-fold for food delivery, 30.88-fold for digital goods and 45.33-fold for travel. Baseline weeks were particularly small for travel and digital goods. Each sector's index is normalized separately. The chart compares rates of change but cannot establish which sector had the most purchases [[9](https://ai.forter.com/agentic-commerce), [10](https://www.forter.com/blog/agentic-transaction-data/)].

![Sector indices and contributions of checkout mechanisms on the Forter network. Protocol checkout denotes a direct integration through a commerce protocol. A browser agent operates the merchant's website.](figures/figure-2.png)

Figure 2. Sector indices and contributions of checkout mechanisms on the Forter network. Protocol checkout denotes a direct integration through a commerce protocol. A browser agent operates the merchant's website.

Among orders that Forter recognized as agentic, the browser-agent share rose from 11.51% to 80.16%, and its index grew 57.98-fold. The share of direct protocol integrations fell from 88.49% to 19.84%, while their index grew 1.87-fold. An arithmetic decomposition attributes 89.53% of the total increase to browser agents. Replacing the endpoint weeks with two- or three-week averages gives 90.18% and 91.14%. Here an agent controls the browser. In Aimerce's embedded-browser route, the buyer controls it.

The platforms recognizable within the sector panel changed over time. Expanded observation may have amplified apparent growth. These data cannot establish whether the same customer switched orders from a direct integration to a browser. Nor can they establish agents' share of all travel or delivery orders; this would require all orders at the same merchants, irrespective of checkout mechanism.

## 7. Geography and conventional payment systems

Merchants observe orders and banks observe authorizations. The buyer's mandate determines whether a program can pay without fresh approval. For each market we recorded the actions taken during selection and checkout, approval of the individual expense and the last stage traceable in the primary source.

Table 3. Who placed the order and who approved the individual expense?

| Market and evidence                                                                                                                                                                                 | Selection, checkout and outcome                                                                                                          | Who approved the individual payment?                                                                                      |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| China · Qwen and Alipay aggregates [[15](https://home.alibabagroup.com/en-US/document-1971445322303406080), [16](https://www.businesswire.com/news/home/20260223266559/en/)]                        | Nearly 200 million orders with Qwen during the holiday campaign. More than 120 million Alipay AI Pay transactions on 5–11 February.      | Neither total has a transaction-level breakdown. The sources count different events, and the overlap is unknown.          |
| China · Taobao price rule [[15](https://home.alibabagroup.com/en-US/document-1971445322303406080)]                                                                                                  | The user selects the item, merchant and price. If the threshold is reached within 30 days, the assistant automatically places the order. | The prior mandate to place the order is documented. The charging procedure and count of paid orders are unknown.          |
| India · Swiggy UPI instructions [[17](https://mcp.swiggy.com/builders/docs/reference/food/place_food_order/)]                                                                                       | The program displays the cart and requires explicit consent to place the order. The customer pays in their UPI app.                      | The user. The service waits for payment to succeed, then confirms the order separately.                                   |
| Germany · live-payment pilot [[18](https://worldline.com/en/home/top-navigation/media-relations/press-release/pr-2026_07_02_01)]                                                                    | The customer sets the terms and the agent finds the product. ING authorized the transaction and Worldline processed it.                  | The customer confirmed this transaction using biometrics.                                                                 |
| Singapore · airport transfer [[19](https://www.mastercard.com/news/ap/en/newsroom/press-releases/en/2026/mastercard-delivers-its-first-live-agentic-transaction-in-singapore-with-dbs-and-uob/)]    | The CardInfoLink agent booked a ride to Changi Airport. The operator reported that the transaction was completed.                        | The operator describes authentication using passkeys. It does not specify when the particular amount was approved.        |
| Five Latin American markets · pilot [[20](https://www.santander.com/en/press-room/press-releases/2026/03/santander-and-visa-deliver-latin-americas-first-end-to-end-payments-powered-by-ai-agents)] | Agents bought books in four countries and chocolate in Brazil.                                                                           | The participants report that consent parameters were recorded. They do not describe separate confirmation of each amount. |
| Airline ticket · completed booking [[21](https://www.travelport.com/press-releases/travelport-booked-ai-basis-theory-and-mastercard-complete-live-end-to-end-agentic-flight-purchase)]              | The agent found an offer and initiated payment. The ticket was issued after authorization.                                               | The customer confirmed the particular flight and amount. A subsequent purchase would require fresh consent.               |

McKinsey's June 2026 survey across 11 countries indicates the extent of buyers' experience. Among 9,988 adults in the general subsample, 53% had used AI for at least one shopping task within three months. In a separate base of 11,088 AI users, 14% reported completing a purchase through the tool. These are weighted shares of people. Frequency per buyer is unknown [[22](https://www.mckinsey.com/capabilities/growth-marketing-and-sales/our-insights/who-wins-when-ai-does-the-shopping-new-evidence-on-agentic-commerce)].

### 7.1. Who approves payment?

Evidence of a mandate may come from buyers, merchants or payment systems. Each observes a different part of the decision. Buyers may forget where they clicked. Merchants may lack a signal that software controlled the website. A payment network sees a transaction approval but may not see who chose the item. The following three perspectives depend on the observation unit and whether a record exists for an individual transaction.

Buyer evidence. After quality checks, the TubStays survey retained 5,000 US adults who had made at least one qualifying trip in the preceding 12 months. Question 22 listed purchase inside an assistant separately from booking and payment by an agent without a final user click. Five percent reported the former and 2% the latter. Both rounded, weighted estimates use all 5,000 surveyed travellers as denominator. Each measures people reporting at least one such experience, and participants could select both. The survey included no evidence of prior approval of the amount or payment receipts [[27](https://www.tubstays.com/research/ai-agents-travel-survey-questionnaire-and-results.pdf)].

Merchant evidence. For Halloween week 2026, Uber reported approximately 500 food orders placed through agent platforms and four completed trips booked by agents. Its combined denominator was approximately 320 million orders and trips. This yields approximately 1.6 recognized events per million across both categories. Separate numerators exist for food and trips, but this disclosure has no separate denominators. The company also does not identify who approved each payment [[28](https://s23.q4cdn.com/407969754/files/doc_events/2026/Nov/04/Uber-Q3-Earnings-Call-Transcript.pdf#page=16)].

Processor evidence. Accertify described fully autonomous checkouts as well below 1% of transactions in its own data. A joint publication with Mastercard reported hundreds of recorded agent-initiated transactions by September 2026. The overall daily card transaction count covers a different time interval. Dividing the two numbers cannot yield an exact share [[29](https://www.accertify.com/resource/agentic-ai-fraud-and-commerce-dont-panic-but-do-prepare/)].

The airline-ticket example describes the link between consent and purchase most closely: the participants reported checking the amount the customer had approved for that particular transaction [[21](https://www.travelport.com/press-releases/travelport-booked-ai-basis-theory-and-mastercard-complete-live-end-to-end-agentic-flight-purchase)]. Neither the actual log nor the transaction identifier was released. Swiggy's documentation provides for order and payment identifiers even at an intermediate stage [[17](https://mcp.swiggy.com/builders/docs/reference/food/place_food_order/)]. Neither public description permits independent reconstruction of bank settlement from an identifier. For every publication, the supplement distinguishes the type of evidence, contents of the mandate, individual consent and availability of payment records.

### 7.2. Autonomous payment from the buyer's perspective

First Page Sage's US panel included 5,212 online shoppers. Data were collected from 13 July to 26 October 2026. In the October table, 7.9% reported agent checkout with human approval, 3.8% a repeat order on a schedule or at a preset price, and 1.5% a purchase without separate approval. Respondents could use multiple methods. These are frequencies of experience among people. The authors report neither each person's number of purchases nor how each transaction was approved [[32](https://firstpagesage.com/seo-blog/agentic-commerce-statistics/)].

Table 4. Share of buyers in each category who allowed an agent to complete checkout. First Page Sage survey, October 2026 [[32](https://firstpagesage.com/seo-blog/agentic-commerce-statistics/)].

| Category                       | Share of buyers | Median reported spending limit, $ |
| ------------------------------ | --------------- | --------------------------------- |
| Groceries and essentials       | 12.6%           | 115                               |
| Event tickets and dining       | 11.2%           | 88                                |
| Beauty and personal care       | 9.5%            | 70                                |
| Clothing and footwear          | 8.1%            | 98                                |
| Travel bookings                | 6.7%            | 640                               |
| Consumer electronics           | 5.6%            | 250                               |
| Home goods and furniture       | 4.4%            | 320                               |
| Personal insurance             | 2.0%            | Not applicable                    |
| Business software and services | 0.9%            | Not applicable                    |

The sector question covered any means by which an agent completed checkout. The public report does not cross-tabulate sectors with final approval or give subgroup sizes or microdata. Thus 12.6% refers to experience of agent checkout for groceries. The share of grocery buyers authorizing payment without fresh consent remains unknown. The travel survey in Section 7.1 explicitly asked about the final click, giving its 2% a different meaning [[27](https://www.tubstays.com/research/ai-agents-travel-survey-questionnaire-and-results.pdf)].

### 7.3. Buying a digital service within a specified budget

On 28 August 2026 Atinamos ran a controlled experiment with a software buyer. A person tasked it with repairing a corrupted JSON record and capped spending at 0.02 USDC. The operator reported that the person did not specify a seller in advance. In the final run the program received eight candidates, checked their terms and selected a suitable Keyronne service that appeared first in the search results [[31](https://atinamoslabs.co.uk/research/external-json-repair-purchase/)].

Table 5. Which elements of one purchase can be verified?

| Stage                 | Observed record                                                                                                                                           | What can be established                                                                                                                             |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Mandate and selection | The organizer’s receipt gives the spending limit, number of candidates, selected service and a flag indicating whether a person preselected the merchant. | The organizer recorded the rules and the selection. No separate log of the user’s approval actions is public.                                       |
| Settlement            | The transaction hash in the organizer’s record matches the successful Base receipt. The USDC contract’s Transfer event records 1,000 base units.          | Block 50,563,380 records a transfer of 0.001 USDC, or 5% of the limit. The amount and status can be independently reproduced from on-chain records. |
| Service and outcome   | According to the organizer, the server returned HTTP 200 and the output matched the expected value.                                                       | The organizer recorded successful validation. The payment receipt does not record the service content.                                              |

An earlier run is also informative. According to the organizer, none of eight candidates then had published evidence meeting all buyer requirements: a recent record, a verified successful paid execution and no recorded failed executions. The program left the budget untouched. Response parsing and result validation were corrected over the series. In one run a paid response had been received but the buyer's validator did not recognize its format. Dividing successful cases by described runs would not estimate purchase probability. Here we examine a specific receipt from the final run.

The buyer record gives the run end time as 11:21:45 UTC; the block is timestamped 11:21:47 UTC. We matched the transaction hash. The network verifies the transfer, while the organizer describes the task, seller selection and result validation. No public log of the owner's actions independently establishes whether approval was requested at payment time. On the same day, an external wallet paid Atinamos 0.005 USDC for another operation. We separately verified that payment and excluded it from examples of autonomous selection. Public data identify neither who made the external wallet's decision nor whether separate owner approval was sought [[31](https://atinamoslabs.co.uk/research/external-json-repair-purchase/)].

### 7.4. Who chose and paid the provider of a physical service?

In February 2026 Andon Labs tasked a program called Bengt with equipping a gym. After eight TaskRabbit cancellations, it found someone on Yelp who assembled the equipment. The organizer reports that Bengt requested payment details after the work and paid via Venmo. The provider confirmed receipt in an interview conducted by the organizer. This tracks the change of platform, provider choice, performance and settlement. The amount, bank receipt and log of transaction-specific account-holder confirmations are unavailable [[34](https://andonlabs.com/blog/bengt-hires-a-human)].

At the Andon Labs café in Stockholm, a program orders bread daily, according to the owner. This documents recurring procurement in food service. The public description gives no uninterrupted observation period, delivery count, invoicing schedule or payment frequency. A daily order does not establish a daily account debit [[34](https://andonlabs.com/blog/bengt-hires-a-human)].

Project Deal provides a contrasting transaction stage. In Anthropic's experiment, 69 employees delegated buying and selling terms to agents. In the round with real consequences, agents concluded 186 agreements worth over $4,000. People exchanged the goods, and the organizer adjusted final gift-card payouts according to their trades. This design observes price negotiation and counterparty selection. The 186 agreements cannot be counted as 186 individual payments from agent wallets [[33](https://www.anthropic.com/features/project-deal)].

The evidence concerns different events: the assembler attested to receiving money, the café operator described the frequency of bread orders, and the employee trading experiment reported agreements and a final settlement rule. None provides a common frequency of autonomous purchasing across these sectors.

### 7.5. Repeated payments for information

In Agent Money Benchmark, researchers gave software buyers a budget and financial tasks. Twelve configurations ran 80 tasks with simulated sellers and 76 tasks with live data. Models could buy information as needed, spending real USDC on Solana. We examined the authors' published examples from the second part. Out of 912 runs, they released two contrasting outcomes for each of five tasks. The ten runs cover six configurations [[36](https://arxiv.org/html/2611.28610v1)].

According to the archived logs, the ten runs on 29 October 2026 produced 33 distinct payment signatures. For all 33, the signature, USDC token, success status, amount and on-chain balance changes matched. Together they totalled 0.2815 USDC. There were one to eight transfers per run, a mean of 3.3 in these ten selected runs. The task logs identified 18 web searches, two webpage-text retrievals, 11 prediction-market service calls and two ETH/USDT price-series requests. The blockchain verifies the amounts; the experimental logs establish the service and task.

The verified transfers involve six model configurations, three addresses with debit authority and two recipient token accounts. Wallet counts therefore differ from counts of models and services. Purchases alone do not establish task success. On one task an agent purchased eight queries for 0.060 USDC and exhausted its step allowance without submitting an answer [[36](https://arxiv.org/html/2611.28610v1)].

Media. On 16 December 2024 a Virtuals developer published negotiations between the Luna agent and STIX to purchase an image for social media. The developer's hash points to a successful transfer of 0.36101083032490977 VIRTUAL in Base block 23,769,491. A participant in the demonstration reported the purpose. This early case extends the set of verified services, but the publication does not independently establish human involvement at each stage [[37](https://x.com/ethermage/status/1868687530742460750)].

### 7.6. Frequency of payment across the entire experiment

Dividing the number of transfers by the number of models cannot answer how many runs saw an agent pay at least once. The authors selected the ten published runs to contrast outcomes. The full live-data series had 76 financial tasks for each of 12 configurations, or 912 runs [[36](https://arxiv.org/html/2611.28610v1)].

We compared spending in the ten disclosed runs against published mean data-purchase costs for each of the 12 configurations. Multiplying the means by 76 gives about 6.76 USDC across the series. Allowing for the source table's rounding to four decimal places gives approximately 6.71–6.80 USDC. All 12 configurations had positive mean data expenditure. Even at the lower rounding bound, each configuration's total exceeded all spending in its published examples. Each configuration must therefore have paid in at least one additional run outside the ten disclosed runs.

The evidence establishes purchases in at least 22 of 912 runs. Ten have individual receipts, and at least twelve more follow from the spending difference. The lower bound of 2.41% describes what publicly available records can prove. The true frequency could be much higher, up to a payment in every run. Reported task success rates measure agent performance and do not give the fraction of runs with purchases.

Three results follow. All 12 configurations bought data at least once. The exact counts and purposes of purchases are known for ten selected runs. Across all 912 runs, we know a lower bound on paying runs and approximate aggregate data spending. The purchasing activity of commercial-service users is outside the experiment.

## 8. Cryptocurrency settlements over time

In x402, a client requests a resource, receives payment terms, authorizes payment and repeats the request with payment data. The provider or an intermediary verifies and settles it. This supports sales of small units of digital service, such as a single call. The standard also allows several requests to be combined into one settlement. A transfer does not establish how many units were consumed, the client's type or response quality [[11](https://x402stats.io/data), [23](https://docs.x402.org/introduction)].

The archived x402stats series records 236,357,402 settlements worth $56.57 million in the 15 complete months from August 2025 through October 2026. Of these, 133.61 million settlements and $37.20 million occurred in November and December 2025. The series comprises protocol settlements as classified by the operator. The gross flow may include self-transfers, related-party transfers and incentivized activity.

![Event counts and reported monetary volume in x402stats for complete months. Panels use separate scales. Archived operator series \[11\].](figures/figure-3.png)

Figure 3. Event counts and reported monetary volume in x402stats for complete months. Panels use separate scales. Archived operator series [[11](https://x402stats.io/data)].

Over matched intervals from 1 to 23 November in 2025 and 2026, counts were 51,269,426 and 6,089,726 (−88.1%), and amounts were $26.32 million and $1.63 million (−93.8%). The source shows a decline relative to the exceptionally high late-2025 baseline. Motives of address holders are unknown. The decline cannot be attributed exclusively to cooling demand or expiring incentives.

The daily export has 561 observations beginning 9 May 2025. Four missing early dates were not filled with zeros. The last day, 24 November 2026, was excluded as potentially incomplete. All 457 days of the main 15-month sequence and both November comparison samples are present.

## 9. Growth depends on the source and metric

September and October 2026 test the common assumption that payment counts and monetary volume grow together. On x402stats, mean daily settlements fell from 435,385 to 112,998, while mean daily volume rose from $32,812 to $48,789. The median October day nevertheless had 109,173 settlements against 89,643 in September. The three busiest days contributed about 43% of September's events and 14% of October's. The typical day became busier while mean monthly frequency fell [[11](https://x402stats.io/data)].

Table 6. Change from September to October 2026. Amounts and event counts are normalized per calendar day. Mean payment size is weighted by event count.

| Source                                   | Events per day | Amount per day | Amount per event |
| ---------------------------------------- | -------------- | -------------- | ---------------- |
| x402stats, aggregation of daily records  | −74.05%        | +48.69%        | +472.92%         |
| AgentEconomy, operator’s monthly records | −62.14%        | −36.37%        | +68.06%          |

Both operators recorded fewer events per day in October and a higher mean amount per event. They disagree about the direction of monetary volume. AgentEconomy's monthly report gives September and October counts of 13,003,306 and 5,087,812 events worth $417,033 and $274,220. For x402stats the counts are 13,061,542 and 3,502,929, worth $984,351 and $1,512,453. Similar September counts coexist with a greater than twofold discrepancy in value [[11](https://x402stats.io/data), [24](https://agenteconomy.to/data)].

Equal-window check. From two dated AgentEconomy snapshots we reconstructed daily counts for all 61 days from 1 September to 31 October. All 35 overlapping dates agreed. Comparing the first 30 days of each month, counts fell 62.90% in AgentEconomy and 74.32% in x402stats. This AgentEconomy series lacks daily dollar volume. In the November snapshot, the published October total exceeds the sum of the 31 daily rows by 144,648 events; September's excess is 14,025. Because the operator's daily and monthly queries define events differently, these discrepancies cannot automatically be treated as missing transactions.

Changing the window can reverse even the count result. Comparing 16–30 September with 16–30 October (the start date corresponds to AgentEconomy's reported coverage expansion), AgentEconomy's count fell from 3,332,940 to 1,618,025 (−51.45%), while x402stats rose from 1,416,178 to 1,874,079 (+32.33%). This post-analysis date sensitivity check does not estimate the effect of the registry change. Both sources confirm lower frequency over full months and the first 30 days. The direction of monthly monetary turnover depends on the source.

### 9.1. Changing the window and counting unit

![Change in mean daily event counts from September to October 2026 from the two operators' daily records. In the first interval AgentEconomy yields −63.17%, versus −62.14% in the separate monthly report (see the monthly comparison in Table 6). The intervals are nested. The comparison of the 16th–30th was selected in a subsequent coverage analysis. Translation note: the Russian caption refers to Table 4; the monthly comparison appears in Table 6.](figures/figure-4.png)

Figure 4. Change in mean daily event counts from September to October 2026 from the two operators' daily records. In the first interval AgentEconomy yields −63.17%, versus −62.14% in the separate monthly report (see the monthly comparison in Table 6). The intervals are nested. The comparison of the 16th–30th was selected in a subsequent coverage analysis. Translation note: the Russian caption refers to Table 4; the monthly comparison appears in Table 6.

Counter construction. In the examined AgentEconomy daily query, EVM networks contribute successful transactions from known facilitator addresses and Solana contributes transfer rows. The monthly query counts unique hashes within groups and sums transfer amounts in dollars. In x402stats responses for eight facilitators, the daily series matched across all 563 dates despite different published 30-day totals for each facilitator. Those daily rows cannot allocate turnover among facilitators [[11](https://x402stats.io/data), [24](https://agenteconomy.to/data)].

Receipt matching pilot. We compared two public lists of Coinbase addresses on Base for one minute, from 14 October 23:59:30 UTC to 15 October 00:00:30. Twenty shared addresses had no deprecation flag in the versions compared. The sample had 84 successful transactions with a USDC payment-authorization-use event. In 61, the transaction sender belonged to the shared list. Each of the 61 had one USDC transfer with the same payer address as in the authorization-use event, totalling 2.845682 USDC. A network node can verify each selected hash and event. The published monthly index totals lack row-level lists with which to prove these same transactions entered both counters. The minute is not a random market sample.

## 10. Who receives payments, and for what services?

On 26 November, the public MPP directory contained 142 listings, 130 distinct provider names and 1,619 programmatic routes. Data appeared in 77 listings, AI in 34, web operations in 31 and search in 23. A listing may have multiple categories. Judge0 offers code execution, for example, and KERNEL remote-browser access. For 788 routes the price is per request; 824 do not state a billing unit. A listing documents availability for purchase. This directory alone cannot identify the services in highest demand [[25](https://mpp.dev/api/services)].

### Provider visibility and actual funds flows

For x402 on Base we combined two observation levels in the Agent Pay Tracker export. The first provides addresses and prices from x402 Bazaar. The second provides counts and USDC settlement values at facilitators in the operator's registry. The directory snapshot was taken 8 hours and 40 minutes after the weekly payment window ended. Historical prices for every listing at every payment time were unavailable [[12](https://www.agentpaytracker.com/methodology)].

Table 7. Overlap between the directory and Base payments, 9–16 October 2026.

| Measure                                    | Numerator and denominator          | Share  |
| ------------------------------------------ | ---------------------------------- | ------ |
| Directory addresses with incoming payments | 1,258 of 1,552 directory addresses | 81.06% |
| Recipients found in the directory          | 1,258 of 3,321 recipients          | 37.88% |
| Settlements to directory addresses         | 277,835 of 442,419 events          | 62.80% |
| Amount paid to directory addresses         | 11,610.79 of 270,548.32 USDC       | 4.29%  |
| Same share of the amount after filtering   | 4,963.68 of 23,149.88 USDC         | 21.44% |

After seven operator checks, 189,329 events worth 23,149.88 USDC remained. Exclusion flags include reciprocal flows, self-payment and a recipient with only one buyer. Some checks cover only the 150 largest recipients. These tests can remove a legitimate provider with one customer and retain apparently independent addresses belonging to the same organization.

The two recipients with the largest remaining amounts were absent from the matched directory. They received 15,184.30 USDC in 11,438 transfers, or 65.59% of the amount but 6.04% of events after filtering. The recipients are publicly visible as addresses, but this export does not establish their specialization.

### 10.1. Which digital services receive money?

In 30 complete calendar days from 27 October to 25 November 2026, Agent GDP's filtered panel counted 11,980,840 settlements worth $290,634.41, or 399,361 a day on average. The observation unit is a settlement categorized by the operator according to its recipient. Cards, checkout and other commerce payment services accounted for 5,815,781 events; trading, DeFi and market data for 3,807,972; and model calls for 531,449. Card and checkout events include money movements by payment intermediaries. They do not give the number of final goods purchased [[35](https://agentgdp.io/methodology)].

![Category shares of settlement count and value in the filtered Agent GDP panel. Categories describe the recipient's activity. Full 30-day and seven-day results appear in the supplement.](figures/figure-5.png)

Figure 5. Category shares of settlement count and value in the filtered Agent GDP panel. Categories describe the recipient's activity. Full 30-day and seven-day results appear in the supplement.

A sector's share depends on whether one counts events or transferred value. Images, video and other media accounted for only 18,596 settlements (0.16%) but $36,228.41 (12.47%). Activity was unknown for 707,862 events (5.91%), representing 24.64% of value. Ranking by money is more sensitive to missing categories than ranking by count.

### 10.2. Which sector findings withstand verification?

We summed fourteen categories and independently summed 30 daily rows. Both matched the filtered summary to the event and to six decimal places in dollar value. For the final seven days of the same window, category totals also matched the daily series: 4,000,851 settlements worth $94,013.824912 [[35](https://agentgdp.io/methodology)].

Does the frequency leader remain first? Allocating all 707,862 uncategorized events and all 127,116 “other” events to trading, DeFi and market data would give 4,642,950 events, below commerce payment services' 5,815,781. The leading event category survives this reallocation if all other labels are correct. In value, the gap between the two groups is only $3,783.27, while $71,618.91 has no sector label.

Who enters the panel? The operator applies thresholds for revenue, payer count and mean amount, and excludes some related transfers. Over 30 days, 567,077 events worth $207,479.28 fell outside the filtered count. Thresholds may exclude small providers with real customers. Another export from the same operator, by protocol with a “30 days” parameter, reports 12,176,549 events and $365,113.65 without explicit date bounds. The raw series' largest daily address count also exceeded the 30-day address count. We use the date-aligned series for sectors and do not infer protocol shares or participant counts from the inconsistent figures.

Sector comparison. Laturnus's earlier study counted 454,252 API calls from 19 August to 18 September 2026 across 15,612 x402 services with public statistics. Financial information contributed 142,854 calls (31.45%), data extraction 82,265 (18.11%), blockchain data 81,868 (18.02%) and web search 66,755 (14.70%). The remaining 80,510 comprised content generation and analysis (27,264) and other uses (53,246). The classified object differs: here the service function is known, while Agent GDP records the recipient's specialization. A call need not have a separate transfer, and both panels allow ordinary software clients and people [[2](https://doi.org/10.1142/S2705109926300053), [35](https://agentgdp.io/methodology)].

## 11. How well does a listed price explain a payment?

Can a price tag reveal what the client bought? For each address with a payment and a positive price, we compared the median public price of its listings with its median observed incoming payment. The baseline uses all recognized payments before the seven filters. Comparisons weight recipients equally, whether they have few events or thousands. A payment is close to the price when the relative deviation does not exceed the chosen tolerance [[12](https://www.agentpaytracker.com/methodology)].

For example, 0x offers access to its Swap API through x402 for USDC per request [[39](https://docs.0x.org/docs/introduction/develop-with-ai/autonomous-agent-payments), [40](https://holder.io/news/0x-usdc-api-ai-agents/)]. This published pricing example contributes no transactions to our counts.

![Coverage of x402 Bazaar and agreement of a typical payment with the directory price. Recipients, listings and transfers are counted separately. Currency is USDC on Base.](figures/figure-6.png)

Figure 6. Coverage of x402 Bazaar and agreement of a typical payment with the directory price. Recipients, listings and transfers are counted separately. Currency is USDC on Base.

For 303 of 328 single-listing recipients, median payment was within ±10% of the address's median advertised price (92.38%). Among 182 recipients with multiple identically priced listings the fraction was 178/182 (97.80%); for 748 with several distinct prices it was 312/748 (41.71%). Even within multiple-listing recipients the gap was 56.09 percentage points. For recipients with at least ten payments, the corresponding shares were 94.12% (64/68) and 48.30% (185/383).

Post-filter check. For 943 of 1,258 recipients, both pre- and post-filter medians were available. Among the same multiple-listing addresses with a uniform price, agreement within ±10% moved from 130/134 (97.01%) to 129/134 (96.27%). For addresses with different prices, it moved from 273/630 (43.33%) to 263/630 (41.75%). The second median was missing for 315 addresses. Restricting further to addresses reporting a positive post-filter amount left agreement for 119/124 and 253/585, respectively. Median availability is determined from a separate field because some post-filter amounts round to 0.00 USDC.

The baseline median of listed prices is unweighted by actual purchases. Individual listings may give a price range. The applicable rate, quantity purchased and published assortment may have differed at payment time. Two medians cannot identify the selected service, explain a discrepancy or estimate the seller's market power. This would require time-matched information on the resource, price, quantity and fulfilled order. The supplement reports all three tolerances and sensitivity to minimum transfer count.

## 12. Regularity of repeat digital-service requests

The Olas Gnosis dataset contains 76,800 requests over 50 days ending at 00:00 UTC on 22 November. The designated provider address is missing for 440. The remaining 76,360 requests involve 493 pairs and 176 requester addresses. Across four prespecified October entry dates, the numbers of entering pairs were 177, 182, 144 and 136. Within cohorts, 76.5–98.3% of active pairs returned to the same provider at least once in 28 days. Requests in each of four weekly intervals occurred in 41.8–62.5% of pairs [[13](https://stack.olas.network/mech-client/), [14](https://olas.network/blog/cheaper-faster-off-chain-requests-mech-marketplace)].

![Return to the same designated provider. Each point represents pairs active on an entry day. Adjacent dates may contain the same participants.](figures/figure-7.png)

Figure 7. Return to the same designated provider. Each point represents pairs active on an entry day. Adjacent dates may contain the same participants.

All 22 eligible entry dates yield 475 distinct pairs and 4,036 pair-date records. The median share with any return was 95.5%, and with weekly returns 41.9%. The median within-date difference was 49.7 percentage points. Removing the largest designated provider leaves 47.6 points. In the 3 October cohort, 174 of 177 pairs returned at least once and 79 in all four intervals. Delivery of both the first request and at least one subsequent request was recorded for 124 of 177 pairs.

In an additional calculation, each of the 475 pairs entered only on its first eligible date in this window. Of these, 371 returned (78.1%) and 126 submitted requests in all four intervals (26.5%). The unit is a unique address pair, whose first record is its first observation within the snapshot rather than its first-ever order. The original estimate weights entry dates equally, and an active pair can enter several daily cohorts. Both methods preserve the gap between any return and weekly use. Owners can control multiple addresses, one contract can serve multiple clients, and designated and actual providers sometimes differ. Conditioning entry on a request that day overrepresents frequent pairs. A delivery flag says nothing about usefulness or profit. In a separate Olas multichain summary dated 26 November, 96.65% of 12.33 million lifetime requests were linked to the Predict forecasting ecosystem. The operator put lifetime task payments at $111,228. Neither the specialization nor the money from that population can automatically be attributed to our 50-day Gnosis sample [[14](https://olas.network/blog/cheaper-faster-off-chain-requests-mech-marketplace)].

### 12.1. How often do programmatic requesters receive a paid result?

For all 76,800 requests in the original Gnosis window (3 October–21 November 2026), we linked the request identifier to the tool, delivery and final reward rate recorded by Olas accounting. A delivery with positive accrual was recorded in 58,479 cases. Of these, 14,876 had a rate of only two minimum xDAI units per result. At our chosen threshold of 0.001 xDAI, 43,603 requests had a remunerated result, averaging 872.06 per submission day. Events are grouped by request time; execution may have followed later, and status was observed at block 49,477,760. For a completed task, the platform accrues the reward from the requester's available balance. This does not count individual wallet top-ups or provider withdrawals [[13](https://stack.olas.network/mech-client/), [14](https://olas.network/blog/cheaper-faster-off-chain-requests-mech-marketplace), [38](https://olas.network/data)].

Table 8. Requests by service and submission date subsequently accruing at least 0.001 xDAI. Gnosis, 50 days.

| Service according to the tool field                   | Requests with accrued fees | Mean per submission day |
| ----------------------------------------------------- | -------------------------- | ----------------------- |
| Forecasting                                           | 30,920                     | 618.40                  |
| Search and fact-checking                              | 7,885                      | 157.70                  |
| Prediction-market question preparation and resolution | 4,789                      | 95.78                   |
| Code-related tasks                                    | 4                          | 0.08                    |
| Model responses and chat                              | 3                          | 0.06                    |
| Unknown tool                                          | 2                          | 0.04                    |
| Total                                                 | 43,603                     | 872.06                  |

The historical registry identifies wallets associated with Omenstrat software requesters. We identified 158 requesting addresses, of which 107 received at least one result at a rate of 0.001 xDAI or more, for 38,626 such results. The frequency unit is one address on one day when it submitted at least one request. On 2,283 of 4,710 such address-days (48.47%), at least one submitted request produced accrual of at least 0.001 xDAI. Active address-days averaged 8.20 such requests, with median zero and interquartile range zero to eight. The registry confirms program identity; transaction-specific human approval logs are absent.

For nine purposively selected Gnosis orders, including all four code tasks, we separately checked the task, result and two network receipts. All nine matched on identifiers, tool name and the change in requester balance with subsequent provider accrual. None of 1,357 requests named Coinbase Commerce in the study window had a recorded delivery with accrual. Calling a commerce tool alone does not confirm a purchase of goods.

### 12.2. How orders are distributed across days

A mean of 8.20 might suggest a daily rhythm for a single wallet. Omenstrat's distribution differs. In 2,427 of 4,710 active address-days, no submitted request subsequently accrued at least 0.001 xDAI. There were five to nine such requests on 1,204 address-days, and twenty or more on 529. Restricting to the 2,283 address-days with at least one qualifying order raises the mean to 16.92. This changes the denominator rather than indicating growth [[13](https://stack.olas.network/mech-client/), [38](https://olas.network/data)].

![Date refers to request submission. The sample covers all 4,710 combinations of address and day with at least one request by an identified Omenstrat requester, including requests without subsequent accrual. Before rounding, the six groups sum to 100%.](figures/figure-8.png)

Figure 8. Date refers to request submission. The sample covers all 4,710 combinations of address and day with at least one request by an identified Omenstrat requester, including requests without subsequent accrual. Before rounding, the six groups sum to 100%.

We repeated the calculation for all senders, including those without an identified program type. At least one request with this outcome was submitted on 2,461 of 5,438 active address-days (45.26%). The median was again zero. Both denominators exclude wallets submitting no request that day. The share among all installed program instances is unknown.

## 13. Implications for conventional commerce

Retail acquisition can already be measured. In a large panel we can directly count orders associated with referrals and each of the other three routes. This channel matters to individual stores, yet the median was four orders per month even among stores receiving at least one tagged order. Referrals predominate in the full panel, and their share changes with the mix of assistants observed. A referral tag establishes a click-through but cannot by itself identify who chose the item. Buyer surveys and order logs answer different parts of that question [[5](https://www.aimerce.ai/report/ai-purchase-paths), [6](https://www.aimerce.ai/report/ai-orders-by-store), [22](https://www.mckinsey.com/capabilities/growth-marketing-and-sales/our-insights/who-wins-when-ai-does-the-shopping-new-evidence-on-agentic-commerce)].

A change of mechanism within a channel is observable. At Forter, browser-checkout growth accounted for around nine-tenths of the increase in the measured index. Direct protocol checkout also increased in absolute index units. The x402 calculations illustrate why measurement units matter as much as channels: even the direction of monetary turnover over the same months depends on the registry. Both sources show fewer mean daily events over the complete months; changing the dates can reverse even that finding [[9](https://ai.forter.com/agentic-commerce)–[11](https://x402stats.io/data), [24](https://agenteconomy.to/data)].

### Can displacement of conventional purchases be measured?

Suppose a store receives a hundred orders through a new channel. If these customers previously ordered directly on its website, incremental store turnover could be close to zero. If existing customers continue as before and a different set of customers arrives through the new channel, incremental turnover could approach the value of all hundred orders. Both possibilities fit the same observed count. This illustrates identification and does not estimate the effect.

For a causal estimate, the unit might be a seller or customer with comparable access to conventional checkout. With randomized or plausibly independent phased adoption, one would measure all paid orders per unit before and after adoption, disaggregating agent and conventional channels and recording cancellations, returns and discounts. In a simple design the substitution share is the adoption-induced fall in conventional orders divided by the adoption-induced increase in agent orders. The denominator must be positive. Seasonality and trends at merchants yet to adopt must also be accounted for. Luo and colleagues provide a methodological example of observing both channels in a field experiment [[26](https://doi.org/10.25300/MISQ/2020/15630)].

Our materials contain no comparison group with that history. Growth in a recognized channel cannot be converted into the fraction of purchases people would otherwise stop making themselves or a forecast of incremental global revenues.

## 14. Limitations and conclusion

External validity. The Shopify sample is determined by Aimerce's client network. Chinese platforms, banks, card systems and public crypto networks serve different markets. Service location can differ from buyer country. An assistant's technical signature may disappear or be attributed incorrectly to a similarly named application. Operators publish no common geographic sample with known inclusion probabilities. Buyers, merchants, payment systems and independent observers see different parts of a transaction.

Limits of independent verification. The rows of public tables, address-level totals and Olas requests can be reproduced within the archived snapshots. Our recalculations do not validate commercial operators' internal labels. A payer address does not establish whether a spending decision came from a model, a prewritten script or human instruction. We have not established net revenue, repeat retail purchases by the same people or the global sector composition of autonomous expenditure.

Findings. Agent GDP's filtered panel recorded 11.98 million settlements in 30 days. On Olas, more than half of active Omenstrat address-days produced no request with subsequent accrual of at least 0.001 xDAI, despite a mean of 8.20 such requests. In the Solana experiment we independently verified 33 payments for specific information services and linked them to ten selected runs. In US surveys, 1.5% of online shoppers reported an autonomous purchase and 2% of travellers reported a booking paid without a final click. These are separate populations with different definitions. Infrastructure scale, program activity frequency and buyer experience are measurable within their respective populations.

### Data, funding and availability

The replication-v2.3.zip supplement contains dated primary or extracted numerical tables, definitions of the main measures, chart data, calculations and checksums. No private receipts or banking data were used. The earlier sample of 11,326 Olas requests is entirely contained by identifier within the 76,800 examined here. It is not added a second time [[4](https://lifeofresearch.com/preprints/201)].

The author reports self-funding the work. Holder.io conducts commercial activities in cryptocurrency. According to the author, neither the author nor Holder.io has ties to the Olas/Valory or Coinbase/x402 projects examined here. Collection of open documents and extraction of published tables were automated. Research correspondence: Chalin2008@yandex.ru.

## English abstract

What AI Agents Buy Online: Evidence from Retail Orders and Crypto Payments

Version 2.3.1, 2 December 2026. This revision adds sources on how 0x charges for Swap API requests. Data and calculations are from 26 November 2026. [Original version 2.3](https://holder.io/ru/research/agent-payment-autonomy/versions/v2.3/) · [DOI of version 2.3](https://doi.org/10.5281/zenodo.24624920)

**Objective.** To determine how often software spends money under prior authorisation, which services it purchases, and which parts of that activity are measurable using public evidence.

**Methods.** We compared retail order panels and consumer surveys with two types of cryptocurrency evidence: settlement counts classified by recipient and payments linked to a task trace. We linked 76,800 Olas requests on Gnosis to tools, deliveries and accrued fees. We verified transfers from documented experiments on Solana and Base.

**Results.** In a Shopify merchant panel, 25,313 of 31,686,372 orders had an identifiable assistant route and 24,011 followed a referral link. The filtered 30-day Agent GDP panel recorded 11,980,840 settlements worth USD 290,634. Commerce, cards and checkout accounted for 48.54% of events; trading, DeFi and market data accounted for 31.78%. For registered Omenstrat requesters on Olas, requests placed on 2,283 of 4,710 active address-days (48.47%) subsequently resulted in at least one delivery with an accrued fee of 0.001 xDAI or more. We matched 33 USDC transfers to search and data purchases in ten selected financial research runs.

**Interpretation.** Repeated discretionary purchases of digital services can be observed in experiments. A live marketplace allows measurement of ordering frequency by registered software clients, but lacks per-transaction evidence of human approval. Retail records identify checkout routes and surveys measure reported delegation. A worldwide autonomous payment share and displacement of conventional purchases remain unidentified.

Keywords: agentic commerce, retail payments, cryptocurrency, stablecoins, digital services, platform measurement, repeat ordering.

## References and primary data

1\. Balaskas S. From Recommendations to Delegation: A Systematic Review Mapping Agentic AI in E-Commerce and Its Consumer Effects. Information, 2026, 17(3), 222. [Article](https://doi.org/10.3390/info17030222)

2\. Laturnus V. Agentic Commerce and the Economics of Machine-to-Machine Payments. Journal of FinTech, 2026. [Article](https://doi.org/10.1142/S2705109926300053)

3\. Ling S., Zhou Y., Wu L., Wang C. How Agentic Is Agentic Commerce? A Population-Scale Measurement of x402 Adoption and Authenticity. Preprint, arXiv, 2026. [Author version](https://arxiv.org/abs/2607.12575)

4\. Ch V. What Public Records Reveal About Cryptocurrency Payments Between AI Agents. Life of Research, LOR-00201, 9 November 2026. Earlier preprint covering seven days of the Olas panel used here. [Repository](https://lifeofresearch.com/preprints/201)

5\. Aimerce. An AI assistant can buy from a store in four different ways. Checkout-route tables, Shopify stores, 18 November 2026. [Orders, routes and denominators](https://www.aimerce.ai/report/ai-purchase-paths)

6\. Aimerce. Most stores have a few AI orders. A few stores have most of them. Distribution across merchants, October 2026. [Source tables](https://www.aimerce.ai/report/ai-orders-by-store)

7\. Aimerce. Test of false-positive application-name matches, November 2026. [Methods and numerical results](https://www.aimerce.ai/report/ai-attribution-false-positives)

8\. Aimerce. Reports on in-assistant checkout and attribution of ChatGPT referrals, November 2026. [Monthly platform data](https://www.aimerce.ai/report/in-ai-checkout) · [Monthly and weekly referral data](https://www.aimerce.ai/report/ai-commerce)

9\. Forter. Observed agentic commerce across the merchant network. Snapshot, 26 November 2026. [Dashboard and definitions](https://ai.forter.com/agentic-commerce) · [Data schema](https://intelligence.forter.com/openapi.json)

10\. Forter. Agentic Transaction Data: What AI Agent Purchases Reveal. Order-detection methodology, November 2026. [Operator publication](https://www.forter.com/blog/agentic-transaction-data/)

11\. x402stats. State of x402. Daily export dated 24 November 2026 and indicator definitions. [Data](https://x402stats.io/data) · [Methodology](https://x402stats.io/methodology) · [Facilitator series](https://x402stats.io/api/facilitators)

12\. Agent Pay Tracker. Base USDC, 9–16 October 2026. x402 Bazaar directory snapshot and recipient-level settlements. [Methodology](https://www.agentpaytracker.com/methodology) · [Summary](https://www.agentpaytracker.com/api/v1/summary.json) · [Prices](https://www.agentpaytracker.com/api/v1/prices.json)

## References and primary data, continued

13\. Olas. Mech Client. Request and delivery mechanism. [Documentation](https://stack.olas.network/mech-client/) · [Gnosis index](https://api.subgraph.autonolas.tech/api/proxy/marketplace-gnosis)

14\. Olas. Cheaper, Faster Off-Chain Requests on the Mech Marketplace. Routing and settlement for services, 2026. [Protocol description](https://olas.network/blog/cheaper-faster-off-chain-requests-mech-marketplace) · [Marketplace economics](https://olas.network/agent-economies/mech)

15\. Alibaba Group. Qwen holiday campaign results, 19 March, and Taobao target-price ordering mechanism, 11 May 2026. [Company report](https://home.alibabagroup.com/en-US/document-1971445322303406080) · [Checkout terms](https://home.alibabagroup.com/en-US/document-1991231293551017984)

16\. Ant Group. Alipay AI Pay and AI Health App AQ Each Surpass 100 Million Users During CNY, 23 February 2026. [Issuer release](https://www.businesswire.com/news/home/20260223266559/en/)

17\. Swiggy. Place Food Order. Food-order confirmation and use of UPI. [Technical documentation](https://mcp.swiggy.com/builders/docs/reference/food/place_food_order/)

18\. Worldline. German payment scenario and customer confirmation, 2 July 2026. [Operator publication](https://worldline.com/en/home/top-navigation/media-relations/press-release/pr-2026_07_02_01)

19\. Mastercard. First agent purchase of a transfer in Singapore with DBS and UOB, 2026. [Transaction description](https://www.mastercard.com/news/ap/en/newsroom/press-releases/en/2026/mastercard-delivers-its-first-live-agentic-transaction-in-singapore-with-dbs-and-uob/)

20\. Santander and Visa. Pilot purchases through AI agents in Latin America, March 2026. [Participants' release](https://www.santander.com/en/press-room/press-releases/2026/03/santander-and-visa-deliver-latin-americas-first-end-to-end-payments-powered-by-ai-agents)

21\. Travelport, Booked AI, Basis Theory and Mastercard. Agent purchase and issuance of an airline ticket. [Participants' release](https://www.travelport.com/press-releases/travelport-booked-ai-basis-theory-and-mastercard-complete-live-end-to-end-agentic-flight-purchase)

22\. Silliman E., Trotter J., Robinson K. et al. Who wins when AI does the shopping? McKinsey, 28 October 2026. Original 11-market survey, fieldwork June 2026. [Report and question-level bases](https://www.mckinsey.com/capabilities/growth-marketing-and-sales/our-insights/who-wins-when-ai-does-the-shopping-new-evidence-on-agentic-commerce)

23\. x402 Foundation. x402 documentation. Authorization, verification and settlement sequence. [Standard documentation](https://docs.x402.org/introduction)

24\. AgentEconomy. Public Data. Archived index version and monthly and daily records. [Data and coverage](https://agenteconomy.to/data) · [Operator query revision](https://github.com/realdora/agenteconomy/tree/9cf0108c198ff435f02c023aa57d0efae3ed7681/scripts/dune/owned)

25\. Machine Payments Protocol. Directory of providers, categories and routes. Snapshot, 26 November 2026. [Primary data](https://mpp.dev/api/services)

26\. Luo X., Zhang Y., Zeng F., Qu Z. Complementarity and Cannibalization of Offline-to-Online Targeting: A Field Experiment on Omnichannel Commerce. MIS Quarterly, 2020, 44(2), 957–982. [Article](https://doi.org/10.25300/MISQ/2020/15630)

## Additional sources and supplement

27\. TubStays. AI Agents Travel Survey 2026. Results for 68 questions, eligibility criteria, weights and question-level respondent counts. October–November 2026. [Full questionnaire and responses](https://www.tubstays.com/research/ai-agents-travel-survey-questionnaire-and-results.pdf)

28\. Uber Technologies. Q3 2026 Earnings Call, 4 November 2026, pp. 16–17. Primary disclosure on food orders and completed trips through agents. [Transcript](https://s23.q4cdn.com/407969754/files/doc_events/2026/Nov/04/Uber-Q3-Earnings-Call-Transcript.pdf#page=16)

29\. Kennington C., Singh K. Agentic AI, Fraud, and Commerce. Accertify and Mastercard, 9 October 2026. [Autonomous checkout definition and panel coverage](https://www.accertify.com/resource/agentic-ai-fraud-and-commerce-dont-panic-but-do-prepare/)

30\. Davidovic S., Tourpe H. How Agentic AI Will Reshape Payments. IMF Note 2026/004, April 2026. Authors' analytical note, pp. 8–11. [Publication](https://www.imf.org/-/media/files/publications/imf-notes/2026/english/insea2026004.pdf#page=8)

31\. Atinamos Labs. Software-buyer experiment and a separate external transfer, 28 August 2026. [External purchase report](https://atinamoslabs.co.uk/research/external-json-repair-purchase/) · [Report and run history](https://atinamoslabs.co.uk/research/proof3-autonomous-buyer/) · [Machine-readable receipt, pinned version](https://github.com/Atinamos/agent-verification-research/blob/8c620d962b80898c99882b87dab0b05fc3c15515/experiments/2026-08-28-proof3-autonomous-buyer/public-receipt.json) · [Base network event](https://basescan.org/tx/0x241358fc7223a80fd2803bb49438a47da684ab01b49afc5a0a99736c74fdffca)

## Further primary and secondary sources

32\. First Page Sage. Agentic Commerce Statistics, 2 November 2026. US consumer panel and October tables by checkout route and category. [Research report](https://firstpagesage.com/seo-blog/agentic-commerce-statistics/)

33\. Anthropic. Project Deal. Experiment with buyer and seller agents, net-settlement rules and selected-round outcomes. [Organizers' report](https://www.anthropic.com/features/project-deal)

34\. Andon Labs. Procurement of equipment assembly and orders at the Stockholm café. [Report and provider interview](https://andonlabs.com/blog/bengt-hires-a-human) · [Café owner's report](https://andonlabs.com/cafe)

35\. Agent GDP. Public API and methodology. Snapshot, 26 November 2026. [Definitions and filters](https://agentgdp.io/methodology) · [Sector aggregates](https://agentgdp.io/api/v1/use-cases?dataset=live&range=30d)

36\. Chen Z., Hsieh E., Fu V. Agent Money Benchmark: Can AI Agents Be Trusted to Spend Money? Preprint, 21 November 2026. [Methods and results](https://arxiv.org/html/2611.28610v1) · [Experimental materials](https://github.com/BlockRunAI/agent-money-bench)

37\. Virtuals Protocol. Demonstration of a digital image purchase, 16 December 2024. [Developer's primary post](https://x.com/ethermage/status/1868687530742460750) · [Payment record on Base](https://basescan.org/tx/0x57c20f70f48dd2d301266f09db4c6e76f37ed5d84d514f602cb7bd166bd3f4fd)

38\. Olas. Program type registry and Gnosis subgraphs. [Definitions and addresses](https://olas.network/data) · [Software requester configuration](https://github.com/valory-xyz/trader-quickstart) · [Gnosis service registry](https://subgraph.autonolas.tech/subgraphs/name/service-registry-gnosis-v0_0_9)

39\. 0x. [x402 & MPP](https://docs.0x.org/docs/introduction/develop-with-ai/autonomous-agent-payments). Technical documentation for the 0x Swap API. Accessed 2 December 2026.

40\. Holder.io. [0x enables USDC pay-per-request Swap API access for AI agents](https://holder.io/news/0x-usdc-api-ai-agents/). 24 June 2026.

## Guide to the computational supplement

Version 2.3 additions. The supervision-23 directory contains materials on the US consumer panel, information payments and physical services, Agent GDP sector tables, and links between Olas requests, deliveries and accrued fees. For linked payments, identifiers and responses from public nodes were archived.

Retail orders. The aimerce directory holds source numerical tables, seven calendar-month rows and routes by assistant. The retail directory contains original Forter exports, field definitions and results for one-, two- and three-week comparisons.

Cryptocurrency settlements. The protocol directory contains monthly and daily x402stats comparisons. The comparison directory contains the second-index checks. The services directory records directory–recipient overlap, concentration of monetary amounts and sensitivity of price comparisons to the chosen tolerance.

Individual purchases and international cases. The case-verification directory contains the software buyer's decision record, the Base node response and the check of matching hash and amount. The authority directory describes merchant, buyer and bank actions, primary source and observational limit for each case.

Repeat requests. The archive preserves Olas index data, snapshot block, inclusion rules, original cohort tables and calculations for all eligible dates. The previous one-week window was matched by identifier. Detailed instructions are in REPLICATION.ru.txt.

To verify retail shares, begin by summing the four routes in each row. To check the turnover result, compare both crypto indices within the same months. To test dependence on provider composition, repeat the Olas calculation after excluding the largest contract. The numerical data archived in the supplement suffice for all three checks.
