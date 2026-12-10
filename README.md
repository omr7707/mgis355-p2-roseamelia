# mgis355-p2-roseamelia

Predicts which bank clients are worth a call in a term deposit campaign, so the agent calls the likely subscribers first.

**App** https://mgis355-p2-roseamelia-64rdjklaapahfgzvyqd6rn.streamlit.app

**Video** (added as file to mycourses)

## Files

| File | What it is |
|---|---|
| app.py | The Streamlit app |
| model.ipynb | Loads, checks, splits, fits and evaluates the model, then saves it |
| model.joblib | The trained random forest the app loads |
| model_info.json | Threshold counts, costs and test results the app displays |
| requirements.txt | Packages for Streamlit Cloud (scikit-learn pinned to 1.10.0) |
| data/bank-full.csv | UCI Bank Marketing data |
| model_card.md | One page on what the model is for and how far to trust it |
| data.md | Where the data came from and three problems it hid |
| verification.md | Two traced numbers and a leakage check |
| disclosure.md | What the AI agent did and what I did |

To rerun, open model.ipynb in the same folder as data/ and Run All, then `streamlit run app.py`.
