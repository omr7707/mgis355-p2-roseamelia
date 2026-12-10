# Model card · Who to call in a term deposit campaign

| Field | What goes in it |
|---|---|
| **Decision and user** | A call center agent at a bank in Portugal going through their call list during a term deposit campaign. Before each call they have to decide if this client is worth calling right now or if they should skip to the next one. They are making that call over and over every shift. |
| **Unit of prediction** | One row per client contact in the campaign, scored before the call is made. |
| **Target** | 1 if the client subscribed to a term deposit as a result of this campaign (y = "yes"), 0 if not. It is the bank's recorded outcome. It does not cover clients who subscribed later through another channel. |
| **Data** | UCI Bank Marketing, bank-full.csv. 45,211 calls, May 2008 to November 2010, real data, CC BY 4.0. |
| **Features** | age, job, marital, education, default, balance, housing, loan, contact, day, month, campaign_prior, pdays_clean, never_contacted, previous, poutcome. Known at prediction time? Yes for all 16. |
| **Excluded on purpose** | duration (length of this call, only exists after the call ends, AUC jumps from 0.797 to 0.927 with it). campaign as given (it counts the current call, replaced by campaign − 1). pdays as given (−1 is a code, replaced by never_contacted and pdays_clean). |
| **Split** | Random 70/30, stratified on the target, random_state=42. 31,647 train, 13,564 test. A time split was rejected because the subscribe rate goes from 5.8% in the first 70% of the file to 25.4% in the last 30%, so it would mostly test a change in campaign. |
| **Baseline** | Predict "no" for everyone, which means calling nobody. 88.3% accurate, 0 subscribers found, AUC 0.50, test-set cost $119,025. |
| **Model** | Random forest (min_samples_leaf=10), test AUC 0.797. Logistic regression got 0.770. Baseline 0.50. At the chosen cutoff the forest costs $47,745 on the test set, against $119,025 for calling nobody, $59,885 for calling everybody and $98,425 at the default 0.5. |
| **Threshold and cost** | $5 per call that doesn't convert (a few minutes of agent time) and $75 per subscriber skipped (middle of a $50 to $100 guess at the value of a deposit). Both are my assumptions, not bank figures. A miss costs 15 times a wasted call, which puts the cheapest cutoff at 0.08. At that cutoff the agent makes 6,064 of 13,564 calls and reaches 80% of subscribers. |
| **Where it is weakest** | Clients whose contact type is "unknown." AUC 0.58 for them, against 0.79 for cell phone clients. That is 3,920 of the 13,564 test clients. |
| **Do not use it for** | Don't use it to decide who's allowed to get the product, or to rank people for credit or anything besides who to call first. All it learned is who said yes to a sales call, nothing other than that. |
| **What would change the recommendation** | If a missed deposit is worth $50 the cutoff moves to 0.12, and at $100 it moves to 0.06. If the next campaign's subscribe rate is far from 11.7% (the early calls ran at 5.8%, the late ones at 25.4%), the model needs to be rechecked first, because on a time split its AUC fell to 0.686. |
