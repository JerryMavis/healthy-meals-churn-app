"""
GEN BUS 895 - Assignment 2, Part 2, Q1
Interactive churn prediction app for Optima Life 'Healthy Meals'.

Deployed on Streamlit Community Cloud. Users enter predictor values in the UI
and receive a churn probability as output.

Model: XGBoost pipeline trained on 130,543 customers up for renewal in 2023.
Test-set AUC: 0.7464
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Healthy Meals Churn Predictor",
    page_icon="🥗",
    layout="wide",
)

MODEL_PATH = "churn_model.pkl"

# The model was trained with scale_pos_weight to counteract an 11.2% base rate.
# That inflates raw predicted probabilities by roughly 2.5x. The closed-form
# prior correction below divides the predicted ODDS by the training weight:
#
#     odds_true = odds_model / w        ->   p_true = p / (p + (1 - p) * w)
#
# Validated against the held-out test set: mean absolute error between predicted
# and observed churn rate across deciles falls from 0.313 to 0.008.
APPLY_CALIBRATION = True


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(path: str):
    """Load the fitted pipeline and pull defaults/levels straight out of it."""
    if not os.path.exists(path):
        return None, None

    model = joblib.load(path)

    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]

    numeric_cols = list(prep.transformers_[0][2])
    categorical_cols = list(prep.transformers_[1][2])

    # Medians and modes learned by the imputers become our defaults, so the app
    # needs no companion metadata file.
    numeric_defaults = dict(
        zip(numeric_cols, prep.named_transformers_["num"].named_steps["impute"].statistics_)
    )
    categorical_defaults = dict(
        zip(categorical_cols, prep.named_transformers_["cat"].named_steps["impute"].statistics_)
    )
    categorical_levels = {
        col: list(levels)
        for col, levels in zip(
            categorical_cols,
            prep.named_transformers_["cat"].named_steps["onehot"].categories_,
        )
    }

    scale_pos_weight = float(getattr(clf, "scale_pos_weight", 1.0) or 1.0)

    info = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "feature_cols": numeric_cols + categorical_cols,
        "numeric_defaults": {k: float(v) for k, v in numeric_defaults.items()},
        "categorical_defaults": categorical_defaults,
        "categorical_levels": categorical_levels,
        "scale_pos_weight": scale_pos_weight,
    }
    return model, info


def calibrate(p: float, w: float) -> float:
    """Undo the scale_pos_weight distortion: p_true = p / (p + (1-p)*w)."""
    if w is None or w <= 0:
        return p
    denom = p + (1.0 - p) * w
    return p / denom if denom > 0 else p


def risk_band(prob: float) -> tuple:
    """Map a calibrated probability to a label, colour and recommended action."""
    if prob >= 0.20:
        return ("Very High Risk", "#b3261e",
                "Immediate high-touch outreach: personal call, retention offer.")
    if prob >= 0.12:
        return ("High Risk", "#e8710a",
                "Targeted retention campaign: discount or plan review.")
    if prob >= 0.05:
        return ("Moderate Risk", "#b58900",
                "Automated re-engagement email, monitor next quarter.")
    return ("Low Risk", "#1e8e3e",
            "No intervention needed. Candidate for upsell instead.")


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("🥗 Healthy Meals — Customer Churn Predictor")
st.caption(
    "Optima Life subscription analytics · GEN BUS 895 Assignment 2 · "
    "XGBoost classifier, test-set AUC 0.7464"
)

model, info = load_model(MODEL_PATH)

if model is None:
    st.error(
        f"Could not find `{MODEL_PATH}`. Make sure the model file sits in the same "
        "folder as `app.py` in the repository."
    )
    st.stop()

st.markdown(
    "Enter a customer's prior-year engagement, subscription and demographic "
    "details below. The model returns the probability that the customer will "
    "**not renew** at their next renewal date."
)

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
nd = info["numeric_defaults"]
cl = info["categorical_levels"]
cd = info["categorical_defaults"]


def level_index(col: str) -> int:
    levels = cl[col]
    default = cd.get(col)
    return levels.index(default) if default in levels else 0


left, mid, right = st.columns(3)

with left:
    st.subheader("Prior-year engagement")
    st.caption("Activity during the 12 months before renewal.")

    total_sessions = st.number_input(
        "Total sessions", min_value=0, max_value=2000,
        value=int(nd["total_sessions_2022"]), step=1,
        help="Sum of all sessions across the year.",
    )
    gross_session_length = st.number_input(
        "Gross session length (minutes)", min_value=0, max_value=200000,
        value=int(nd["gross_session_length_2022"]), step=10,
        help="Total minutes across every session in the year.",
    )
    active_days = st.number_input(
        "Active days", min_value=0, max_value=366,
        value=int(nd["active_days_2022"]), step=1,
        help="Number of distinct days with any recorded activity.",
    )
    active_quarters = st.slider(
        "Active quarters", min_value=0, max_value=4,
        value=int(nd["active_quarters_2022"]),
        help="How many of the four quarters had at least one active day.",
    )
    days_since_last = st.number_input(
        "Days since last activity", min_value=0, max_value=999,
        value=int(nd["days_since_last_activity"]), step=1,
        help="Days between the customer's final activity and the renewal date.",
    )

with mid:
    st.subheader("Subscription")

    subscription_amount = st.number_input(
        "Subscription amount ($)", min_value=0.0, max_value=1000.0,
        value=float(round(nd["subscription_amount"], 2)), step=1.0,
    )
    tenure_days = st.number_input(
        "Tenure at renewal (days)", min_value=0, max_value=5000,
        value=int(nd["tenure_days_at_snapshot"]), step=10,
        help="Days between subscription start and the renewal decision date.",
    )
    renewal_month = st.slider(
        "Renewal month", min_value=1, max_value=12,
        value=int(nd["renewal_month"]),
    )

    st.subheader("Demographics")
    age = st.slider("Age", min_value=18, max_value=90, value=int(nd["age"]))
    tech_comfort = st.slider(
        "Tech comfort score", min_value=1, max_value=10,
        value=int(nd["tech_comfort_score"]),
    )

with right:
    st.subheader("Profile")

    income_level = st.selectbox(
        "Income level", cl["income_level"], index=level_index("income_level")
    )
    education = st.selectbox(
        "Education", cl["education"], index=level_index("education")
    )
    device_type = st.selectbox(
        "Device type", cl["device_type"], index=level_index("device_type")
    )

    with st.expander("Advanced / seasonal detail"):
        sessions_q1 = st.number_input(
            "Q1 sessions", min_value=0, max_value=1000,
            value=int(nd["sessions_q1_2022"]), step=1,
        )
        sessions_q4 = st.number_input(
            "Q4 sessions", min_value=0, max_value=1000,
            value=int(nd["sessions_q4_2022"]), step=1,
        )
        active_days_q4 = st.number_input(
            "Q4 active days", min_value=0, max_value=92,
            value=int(nd["active_days_q4_2022"]), step=1,
        )
        h2_h1_ratio = st.number_input(
            "H2 / H1 session ratio", min_value=0.0, max_value=50.0,
            value=float(round(nd["h2_to_h1_session_ratio"], 3)), step=0.1,
            help="Second-half sessions divided by first-half sessions. "
                 "Above 1 means engagement was rising.",
        )
        days_since_first = st.number_input(
            "Days since first activity", min_value=0, max_value=999,
            value=int(nd["days_since_first_activity"]), step=1,
        )
        active_months = st.slider(
            "Active months", min_value=0, max_value=12,
            value=int(nd["active_months_2022"]),
        )

# ---------------------------------------------------------------------------
# Derived features
#
# The four intensity ratios are COMPUTED here rather than typed by the user,
# using exactly the same arithmetic as the Snowflake feature query. Letting a
# user enter, say, 0 sessions alongside 500 minutes per session would produce an
# internally impossible row and a meaningless prediction.
# ---------------------------------------------------------------------------
def safe_div(numerator: float, denominator: float) -> float:
    """Snowflake DIV0NULL equivalent: 0 when the denominator is 0 or null."""
    if denominator is None or denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


avg_sessions_per_quarter = safe_div(total_sessions, active_quarters)
avg_length_per_session = safe_div(gross_session_length, total_sessions)
avg_length_per_active_day = safe_div(gross_session_length, active_days)
avg_sessions_per_active_day = safe_div(total_sessions, active_days)
had_no_activity = 1 if active_days == 0 else 0

st.divider()
with st.expander("Derived features the model actually consumes", expanded=False):
    st.caption(
        "These are calculated from your inputs using the same formulas as the "
        "Snowflake feature-engineering query, so the row is always internally consistent."
    )
    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Avg length / active day", f"{avg_length_per_active_day:,.1f}")
    d2.metric("Avg sessions / active day", f"{avg_sessions_per_active_day:,.2f}")
    d3.metric("Avg sessions / quarter", f"{avg_sessions_per_quarter:,.2f}")
    d4.metric("Avg length / session", f"{avg_length_per_session:,.2f}")
    d5.metric("No activity flag", str(had_no_activity))

# ---------------------------------------------------------------------------
# Assemble the feature row
# ---------------------------------------------------------------------------
row = {
    "total_sessions_2022": total_sessions,
    "gross_session_length_2022": gross_session_length,
    "active_days_2022": active_days,
    "active_quarters_2022": active_quarters,
    "avg_sessions_per_active_quarter": avg_sessions_per_quarter,
    "avg_length_per_session": avg_length_per_session,
    "avg_length_per_active_day": avg_length_per_active_day,
    "avg_sessions_per_active_day": avg_sessions_per_active_day,
    "sessions_q1_2022": sessions_q1,
    "sessions_q4_2022": sessions_q4,
    "active_days_q4_2022": active_days_q4,
    "h2_to_h1_session_ratio": h2_h1_ratio,
    "days_since_last_activity": days_since_last,
    "days_since_first_activity": days_since_first,
    "active_months_2022": active_months,
    "had_no_activity_2022": had_no_activity,
    "subscription_amount": subscription_amount,
    "tenure_days_at_snapshot": tenure_days,
    "renewal_month": renewal_month,
    "age": age,
    "tech_comfort_score": tech_comfort,
    "income_level": income_level,
    "education": education,
    "device_type": device_type,
}

# Guard against drift between the app and the saved pipeline.
missing = [c for c in info["feature_cols"] if c not in row]
if missing:
    st.error(f"Feature row is missing columns the model expects: {missing}")
    st.stop()

X = pd.DataFrame([row])[info["feature_cols"]]

# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
st.divider()

if st.button("Predict churn probability", type="primary", use_container_width=True):
    raw_prob = float(model.predict_proba(X)[:, 1][0])
    prob = calibrate(raw_prob, info["scale_pos_weight"]) if APPLY_CALIBRATION else raw_prob

    label, colour, action = risk_band(prob)
    base_rate = 0.1121
    ratio = prob / base_rate if base_rate else 0.0

    st.markdown(
        f"""
        <div style="background-color:{colour};padding:26px;border-radius:12px;text-align:center;">
            <div style="color:#ffffff;font-size:15px;letter-spacing:1px;
                        text-transform:uppercase;opacity:0.9;">
                Predicted churn probability
            </div>
            <div style="color:#ffffff;font-size:60px;font-weight:700;line-height:1.15;">
                {prob:.1%}
            </div>
            <div style="color:#ffffff;font-size:21px;font-weight:600;">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn probability", f"{prob:.2%}")
    m2.metric("Portfolio base rate", f"{base_rate:.2%}")
    m3.metric("Relative risk", f"{ratio:.2f}x",
              delta=f"{(ratio - 1) * 100:+.0f}% vs average")

    st.progress(min(prob / 0.5, 1.0))
    st.info(f"**Recommended action:** {action}")

    with st.expander("Model detail"):
        st.write(
            f"- Raw model output: **{raw_prob:.4f}**\n"
            f"- Calibrated output: **{prob:.4f}**\n"
            f"- Training `scale_pos_weight`: **{info['scale_pos_weight']:.3f}**\n\n"
            "The classifier was trained with class weighting to handle an 11.2% "
            "churn base rate, which inflates raw probabilities. The calibrated "
            "figure divides the predicted odds by that weight, recovering "
            "probabilities that match observed churn rates on the held-out test set."
        )
        st.dataframe(X.T.rename(columns={0: "value"}), use_container_width=True)
else:
    st.info("Set the customer's details above, then click **Predict churn probability**.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Model: XGBoost (300 trees, depth 6, lr 0.01) on 21 numeric + 3 categorical "
    "features · Trained on 130,543 Healthy Meals customers up for renewal in 2023 · "
    "Test AUC 0.7464 vs 0.7404 logistic baseline · GEN BUS 895 Assignment 2."
)
