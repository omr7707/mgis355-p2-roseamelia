import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
import streamlit as st

TEAL, AMBER, INK, MUTED, RULE = "#0F8DA6", "#E09A20", "#2E4752", "#6E8892", "#DCE7EB"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "font.size": 10,
})

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="Who to call", layout="wide")


# ---------------------------------------------------------------- 1. load
@st.cache_resource
def load_model():
    return joblib.load(HERE / "model.joblib")


@st.cache_data
def load_info():
    return json.loads((HERE / "model_info.json").read_text())


info = load_info()

# The saved model only loads under the scikit-learn version that saved it
if sklearn.__version__ != info["sklearn_version"]:
    st.error(
        f"**Wrong environment.** This model was saved with scikit-learn "
        f"{info['sklearn_version']}, but this app is running {sklearn.__version__}. "
        f"Pin scikit-learn=={info['sklearn_version']} in requirements.txt."
    )
    st.stop()

model = load_model()
cats = info["categories"]
rng = info["ranges"]

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

# ---------------------------------------------------------------- 2. ask
with st.sidebar:
    st.header("The client")

    st.subheader("About them")
    age = st.slider("Age", rng["age"][0], rng["age"][1], 40)
    job = st.selectbox("Job", cats["job"], index=cats["job"].index("management"))
    marital = st.selectbox("Marital status", cats["marital"], index=cats["marital"].index("married"))
    education = st.selectbox("Education", cats["education"], index=cats["education"].index("secondary"))

    st.subheader("Their money")
    balance = st.number_input("Average yearly balance (euros)", rng["balance"][0], rng["balance"][1],
                              1500, step=100)
    housing = st.radio("Housing loan", ["no", "yes"], horizontal=True)
    loan = st.radio("Personal loan", ["no", "yes"], horizontal=True)
    default = st.radio("Credit in default", ["no", "yes"], horizontal=True)

    st.subheader("This campaign")
    contact = st.selectbox("Contact type", cats["contact"])
    month = st.selectbox("Month of the call", [m for m in MONTHS if m in cats["month"]],
                         index=MONTHS.index("may"))
    day = st.slider("Day of the month", rng["day"][0], rng["day"][1], 15)
    campaign_prior = st.slider("Calls already made to them this campaign",
                               rng["campaign_prior"][0], 20, 1)

    st.subheader("Past campaigns")
    before = st.radio("Contacted in an earlier campaign?", ["No", "Yes"], horizontal=True)
    if before == "Yes":
        pdays = st.slider("Days since that contact", 1, rng["pdays_clean"][1], 180)
        previous = st.slider("Contacts before this campaign", 1, 30, 2)
        poutcome = st.selectbox("How the last campaign went",
                                [c for c in cats["poutcome"] if c != "unknown"])
    else:
        pdays, previous, poutcome = 0, 0, "unknown"

# ---------------------------------------------------------------- 3. predict
# Build a row that looks exactly like a training row.
# Never contacted always means pdays_clean 0, previous 0, poutcome "unknown" in the data (notebook Step 21).
row = {
    "age": age, "balance": balance, "day": day,
    "campaign_prior": campaign_prior,
    "pdays_clean": pdays,
    "never_contacted": 1 if before == "No" else 0,
    "previous": previous,
    "job": job, "marital": marital, "education": education, "default": default,
    "housing": housing, "loan": loan, "contact": contact, "month": month, "poutcome": poutcome,
}
X = pd.DataFrame([row])
p = float(model.predict_proba(X)[0, 1])

# ---------------------------------------------------------------- 4. page
st.title("Should the agent call this client?")
st.markdown(
    "For call center agents working a term deposit campaign. Before each call, the app estimates "
    "the chance this client subscribes and says whether the call is worth making."
)

table = pd.DataFrame(info["thresholds"])
n_sub = info["test_subscribers"]
n_not = info["test_rows"] - n_sub

tab_predict, tab_good, tab_limits = st.tabs(["Predict one client", "How good is it", "When not to trust it"])

# Prices and threshold live above the tabs' content so every tab uses the same ones
with tab_good:
    st.subheader("What each mistake costs")
    c1, c2 = st.columns(2)
    cost_fp = c1.number_input("Cost of a call that doesn't convert ($)", 0, 500, info["cost_fp"], step=1)
    cost_fn = c2.number_input("Value lost on a subscriber we skip ($)", 0, 5000, info["cost_fn"], step=5)

table["cost"] = cost_fn * table["fn"] + cost_fp * table["fp"]
usable = table[(table["threshold"] > 0) & (table["threshold"] < 1)]
cheapest = float(usable.loc[usable["cost"].idxmin(), "threshold"])

with tab_good:
    threshold = st.slider("Call clients at or above this probability", 0.02, 0.98, cheapest, 0.02)

at = table.loc[(table["threshold"] - threshold).abs().idxmin()]
cost_model = int(at["cost"])
cost_all = n_not * cost_fp
cost_none = n_sub * cost_fn
cost_50 = int(table.loc[(table["threshold"] - 0.5).abs().idxmin(), "cost"])

# ---------------------------------------------------------------- predict tab
with tab_predict:
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.metric("Chance of subscribing", f"{p:.0%}",
                  delta=f"{(p - info['base_rate']) * 100:+.0f} pts vs. average")
        if p >= threshold:
            st.success(f"**Call.** {p:.0%} is at or above the {threshold:.2f} cutoff.")
        else:
            st.info(f"**Skip for now.** {p:.0%} is below the {threshold:.2f} cutoff.")

        times = p / info["base_rate"]
        st.markdown(
            f"This client is **{times:.1f} times** as likely to subscribe as the average client "
            f"({info['base_rate']:.1%})."
        )
        if contact == "unknown":
            st.warning(
                f"Contact type is unknown. The model ranks these clients worst of any group "
                f"(AUC {info['contact_auc']['unknown']:.2f}), so treat this number as a rough guess."
            )

    with right:
        with st.expander("The row the model scored"):
            st.dataframe(X.T.rename(columns={0: "value"}).astype(str))
        with st.expander("About this model"):
            st.markdown(
                f"- Random forest trained on {info['train_rows']:,} past calls, "
                f"{info['base_rate']:.1%} of which ended in a subscription.\n"
                f"- Test AUC **{info['test_auc']:.3f}** against 0.50 for the baseline and "
                f"{info['logit_auc']:.3f} for logistic regression.\n"
                f"- Leaves out call length, because the agent can't know it before dialing.\n"
                f"- Built with scikit-learn {info['sklearn_version']}."
            )

# ---------------------------------------------------------------- how good tab
with tab_good:
    st.markdown(
        f"At **${cost_fp}** per wasted call and **${cost_fn}** per missed subscriber, calling everyone "
        f"at or above **{threshold:.2f}** would have cost **${cost_model:,}** on the "
        f"{info['test_rows']:,} test clients. That is **${cost_all - cost_model:,}** "
        f"{'less' if cost_model <= cost_all else 'more'} than calling everybody and "
        f"**${cost_none - cost_model:,}** less than calling nobody. "
        f"The cheapest cutoff at these prices is **{cheapest:.2f}**."
    )

    compare = pd.DataFrame({
        "approach": ["Call nobody (baseline)", "Call everybody", "Model at 0.50", f"Model at {threshold:.2f}"],
        "test-set cost ($)": [cost_none, cost_all, cost_50, cost_model],
    })
    st.dataframe(compare, hide_index=True, use_container_width=True)

    g1, g2 = st.columns([1.3, 1], gap="large")
    with g1:
        fig, ax = plt.subplots(figsize=(6.5, 2.8))
        ax.plot(usable["threshold"], usable["cost"] / 1000, color=TEAL, linewidth=2, label="model")
        ax.axhline(cost_all / 1000, color=MUTED, linestyle=":", linewidth=1.5, label="call everybody")
        ax.axvline(threshold, color=AMBER, linestyle="--", linewidth=2)
        ax.set_xlabel("Cutoff")
        ax.set_ylabel("Test-set cost ($ thousands)")
        ax.legend(frameon=False)
        st.pyplot(fig)
    with g2:
        st.markdown(f"**Confusion matrix at {threshold:.2f}** (test set)")
        cm = pd.DataFrame(
            [[int(at["tn"]), int(at["fp"])], [int(at["fn"]), int(at["tp"])]],
            index=["Didn't subscribe", "Subscribed"],
            columns=["Skipped", "Called"],
        )
        st.dataframe(cm, use_container_width=True)
        calls = int(at["tp"] + at["fp"])
        recall = at["tp"] / n_sub
        precision = at["tp"] / calls if calls else 0
        st.markdown(
            f"- **{calls:,}** calls made, **{int(at['tp']):,}** of {n_sub:,} subscribers reached ({recall:.0%})\n"
            f"- Of the clients called, **{precision:.0%}** subscribed\n"
            f"- **{int(at['fn']):,}** subscribers skipped, costing **${int(at['fn']) * cost_fn:,}**\n"
            f"- **{int(at['fp']):,}** calls that didn't convert, costing **${int(at['fp']) * cost_fp:,}**"
        )

# ---------------------------------------------------------------- limits tab
with tab_limits:
    st.subheader("When not to trust it")
    st.markdown(
        f"- **Weakest group, contact type unknown.** AUC {info['contact_auc']['unknown']:.2f} for these "
        f"clients, against {info['contact_auc']['cellular']:.2f} for cell phone clients. For them it "
        f"barely beats guessing.\n"
        f"- **New campaigns.** Trained on May 2008 to November 2010 at one Portuguese bank. When the "
        f"model was trained on the early calls and tested on the later ones, AUC fell from "
        f"{info['test_auc']:.2f} to {info['time_split_auc']:.2f}, because later campaigns converted "
        f"far more often. Recheck it before using it on a new campaign.\n"
        f"- **Inputs it has seen.** Age {rng['age'][0]} to {rng['age'][1]}, balance "
        f"{rng['balance'][0]:,} to {rng['balance'][1]:,} euros. 99.5% of clients had 20 or fewer calls this "
        f"campaign and 99.9% had 30 or fewer earlier contacts, so the app stops there.\n"
        f"- **The prices are guesses.** $5 a call and $75 a missed deposit are my assumptions, not "
        f"the bank's. At $50 the best cutoff moves to 0.12, at $100 it moves to 0.06.\n"
        f"- **It ranks, it doesn't explain.** It says who subscribed in the past, not whether the call "
        f"caused it."
    )
    st.markdown("**Do not use it** to decide who gets offered the product at all, or to rank clients "
                "for anything other than call order. It was only trained on who answered a sales call.")
