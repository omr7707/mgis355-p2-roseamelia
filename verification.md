# Verification log

## Two traced numbers

Both are rebuilt in model.ipynb, Step 24, by a different route than the app uses.

**1. The 11.7% average subscribe rate** (shown on the Predict tab as "the average client (11.7%)").
The app reads it from model_info.json, which the notebook computed with pandas. In Step 24 I read the raw CSV line by line with Python's csv module and counted "yes" in the last column. 5,289 of 45,211 rows, which is 11.7%. **Matched.**

**2. The $47,745 test-set cost at the 0.08 cutoff** (shown on the How good is it tab).
The app gets it from the saved threshold table (counts made with confusion_matrix) times the two prices. In Step 24 I counted by hand with plain comparisons on the test probabilities. 4,794 calls that didn't convert and 317 subscribers skipped, so 4,794 × $5 + 317 × $75 = $47,745. **Matched.**

## Leakage check

**Feature I was most suspicious of.** duration, the length of the call in seconds.

**What I did.** Refit the same random forest with duration added back in, same split, same settings (Step 20).

**What changed.** Test AUC went from 0.797 without it to 0.927 with it.

**Which one this is.** A big jump does not prove leakage by itself, but here it is leakage. duration is only recorded once the call is over, and a long call usually means the client was already interested. The agent deciding whether to dial has no way to know it. The model would look excellent in the notebook and be impossible to use at the moment the decision is made, so it stays out.

## Other checks

The saved model.joblib was loaded back and its test predictions compared with the original (Step 23). The largest difference was around 1e-16, which is rounding noise. Running this check is also what caught an early version where all three models shared one preprocessing object and fitting the time-split model changed the saved forest's encoder.
