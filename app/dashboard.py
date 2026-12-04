"""Streamlit dashboard.   Run from the project root:  streamlit run app/dashboard.py"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.business import expected_profit
from src.data import MODEL_DIR, load_clean_data, split_xy
from src.explain import make_explainer, top_reasons
from src.features import ChurnFeatures  # noqa: F401

st.set_page_config(page_title="Churn Radar", page_icon="📡", layout="wide")

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
FEATURES = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
            "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
            "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]
INTERNET_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                     "TechSupport", "StreamingTV", "StreamingMovies"]

# feature name (as returned by SHAP) -> (readable driver, suggested retention action)
ACTIONS = {
    "Contract_Month-to-month": ("Month-to-month contract", "Offer a discounted 1-year contract"),
    "tenure": ("Short tenure", "Enroll in an onboarding / check-in program for the first 6 months"),
    "OnlineSecurity_No": ("No online security", "Offer a free trial of Online Security"),
    "TechSupport_No": ("No tech support", "Offer complimentary tech support for a period"),
    "InternetService_Fiber optic": ("Fiber optic plan", "Review service quality and plan pricing"),
    "PaymentMethod_Electronic check": ("Pays by electronic check", "Incentivize switching to automatic payment"),
    "MonthlyCharges": ("High monthly bill", "Propose a better-fitting plan or a discount"),
    "AvgCharge": ("High average charge", "Propose a better-fitting plan or a discount"),
    "PaperlessBilling_No": ("Paper billing", "Personal outreach instead of paper bills"),
    "MultipleLines_No": ("Single phone line", "Offer an extra line at a reduced price"),
    "OnlineBackup_No": ("No online backup", "Offer free online backup for a trial period"),
    "NoProtection": ("No protection or support add-ons", "Offer a discounted protection bundle"),
    "TenureGroup_0-6": ("First 6 months as a customer", "Proactive welcome call and a loyalty perk after month 3"),
    "TenureGroup_7-12": ("First year as a customer", "Check in around the 6-month mark and offer a loyalty perk"),
    "ChargeDiff": ("Bill higher than usual", "Check for a recent price increase and offer a credit"),
}

PRIMARY, GREEN, AMBER, RED = "#4f46e5", "#10b981", "#f59e0b", "#ef4444"

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown("""
<style>
  .block-container {padding-top: 1.6rem; max-width: 1250px;}
  #MainMenu, footer {visibility: hidden;}
  .hero {background: linear-gradient(135deg,#4f46e5 0%,#7c3aed 100%); color: #fff;
         padding: 26px 32px; border-radius: 18px; margin-bottom: 18px;
         box-shadow: 0 10px 30px rgba(79,70,229,.25);}
  .hero h1 {margin: 0; font-size: 2rem; color: #fff;}
  .hero p {margin: 6px 0 0 0; opacity: .9; font-size: 1rem;}
  .chip {display:inline-block; background: rgba(255,255,255,.18); padding: 4px 12px;
         border-radius: 999px; font-size: .78rem; margin: 12px 8px 0 0;}
  .kpi {background:#fff; border:1px solid #e5e7eb; border-radius:14px; padding:16px 18px;
        box-shadow: 0 1px 2px rgba(0,0,0,.04);}
  .kpi .label {color:#6b7280; font-size:.78rem; text-transform:uppercase; letter-spacing:.04em;}
  .kpi .value {font-size:1.7rem; font-weight:700; color:#111827; margin-top:2px;}
  .kpi .sub {color:#6b7280; font-size:.8rem; margin-top:2px;}
  .card {background:#fff; border:1px solid #e5e7eb; border-radius:16px; padding:20px 22px;
         box-shadow: 0 1px 3px rgba(0,0,0,.05);}
  .section-title {font-weight:700; font-size:1.05rem; color:#111827; margin: 4px 0 10px 0;}
  .badge {display:inline-block; padding:5px 14px; border-radius:999px; font-weight:700; font-size:.85rem;}
  .reason {background:#f9fafb; border:1px solid #eef0f4; border-radius:12px; padding:12px 14px; margin-bottom:10px;}
  .reason .title {font-weight:600; color:#111827;}
  .reason .action {color:#4b5563; font-size:.88rem; margin-top:2px;}
  .bar-bg {background:#eceefe; border-radius:999px; height:7px; margin-top:8px;}
  .bar-fg {background:#4f46e5; border-radius:999px; height:7px;}
  .muted {color:#6b7280; font-size:.85rem;}
  div[data-testid="stTabs"] button {font-weight:600;}
</style>
""", unsafe_allow_html=True)


def kpi(label, value, sub=""):
    st.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


def gauge_svg(p, thr):
    color = RED if p >= max(thr, 0.7) else AMBER if p >= thr else GREEN
    mx = 100 - 80 * math.cos(math.pi * thr)
    my = 100 - 80 * math.sin(math.pi * thr)
    return f"""
    <svg viewBox="0 0 200 125" width="100%" style="max-width:340px;display:block;margin:auto">
      <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="#e5e7eb" stroke-width="16"
            stroke-linecap="round" pathLength="100"/>
      <path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="{color}" stroke-width="16"
            stroke-linecap="round" pathLength="100" stroke-dasharray="{p * 100:.1f} 100"/>
      <circle cx="{mx:.1f}" cy="{my:.1f}" r="5" fill="#111827" stroke="#fff" stroke-width="2"/>
      <text x="100" y="92" text-anchor="middle" font-size="30" font-weight="700" fill="#111827">{p:.0%}</text>
      <text x="100" y="112" text-anchor="middle" font-size="9" fill="#6b7280">churn probability</text>
    </svg>"""


def risk_tier(p, thr):
    if p >= max(thr, 0.7):
        return "High risk", RED, "#fee2e2"
    if p >= thr:
        return "Medium risk", AMBER, "#fef3c7"
    return "Low risk", GREEN, "#d1fae5"


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#d1d5db")
    ax.spines["bottom"].set_color("#d1d5db")
    ax.tick_params(colors="#6b7280")
    ax.grid(axis="y", color="#eef0f4")
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------
# Load artifacts (cached: runs once)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    pipe = joblib.load(MODEL_DIR / "churn_pipeline.joblib")
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    X, _ = split_xy(load_clean_data())
    explainer = make_explainer(pipe, X.sample(200, random_state=42))
    options = {c: sorted(X[c].unique().tolist()) for c in X.select_dtypes(exclude="number").columns}
    oof = np.load(MODEL_DIR / "oof.npz")
    return pipe, meta, explainer, options, oof


pipe, meta, explainer, OPTIONS, OOF = load_artifacts()


def prepare_batch(df):
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce").fillna(0)
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):
        df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
    return df


def explain_row(row_df, n=3):
    out = []
    found = top_reasons(pipe, explainer, row_df, n + 3)
    if any(name == "tenure" for name, _ in found):          # avoid showing tenure twice
        found = [(nm, v) for nm, v in found if not nm.startswith("TenureGroup_")]
    for name, val in found[:n]:
        label, action = ACTIONS.get(name, (name.replace("_", " = "), "Review this customer's account"))
        out.append((label, action, val))
    return out


# ----------------------------------------------------------------------------
# Sidebar: campaign assumptions
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Campaign economics")
    st.caption("Change these and the optimal decision threshold updates instantly.")
    offer_cost = st.slider("Cost per retention offer ($)", 5, 200, 20, 5)
    success_rate = st.slider("Offer success rate", 0.05, 0.90, 0.30, 0.05, format="%.2f")
    months_saved = st.slider("Months of revenue saved", 3, 24, 12)

thresholds = np.linspace(0.05, 0.95, 91)
kw = dict(offer_cost=offer_cost, success_rate=success_rate, months_saved=months_saved)
profit_curve = [expected_profit(OOF["y"], OOF["proba"], OOF["monthly"], t, **kw) for t in thresholds]
recommended = float(thresholds[int(np.argmax(profit_curve))])

with st.sidebar:
    st.divider()
    st.markdown("### 🎯 Decision threshold")
    st.success(f"Profit-optimal threshold: **{recommended:.2f}**")
    threshold = st.slider("Threshold in use", 0.05, 0.95, recommended, 0.01,
                          help="Customers with churn probability above this value receive the offer.")
    st.divider()
    st.caption("All dollar figures are expected values based on the assumptions above, "
               "not measured company results.")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(f"""
<div class="hero">
  <h1>📡 Churn Radar</h1>
  <p>Predict which telecom customers are about to leave, understand why, and decide who is worth a retention offer.</p>
  <span class="chip">Model: {meta['best_model']}</span>
  <span class="chip">Test ROC-AUC {meta['test']['roc_auc']:.3f}</span>
  <span class="chip">Test PR-AUC {meta['test']['pr_auc']:.3f}</span>
  <span class="chip">Threshold {threshold:.2f}</span>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🧑 Customer Scorer", "📂 Batch Scoring", "💰 Profit Simulator", "🔍 Model Insights"])

# ----------------------------------------------------------------------------
# Tab 1: single customer
# ----------------------------------------------------------------------------
with tab1:
    left, right = st.columns([1.35, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown('<div class="section-title">Customer profile</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            with a:
                gender = st.selectbox("Gender", OPTIONS["gender"])
                partner = st.selectbox("Partner", OPTIONS["Partner"])
                tenure = st.slider("Tenure (months)", 0, 72, 3)
                contract = st.selectbox("Contract", OPTIONS["Contract"])
                payment = st.selectbox("Payment method", OPTIONS["PaymentMethod"])
                phone = st.selectbox("Phone service", OPTIONS["PhoneService"], index=1)
            with b:
                senior = st.selectbox("Senior citizen", OPTIONS["SeniorCitizen"])
                dependents = st.selectbox("Dependents", OPTIONS["Dependents"])
                monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, 80.0)
                paperless = st.selectbox("Paperless billing", OPTIONS["PaperlessBilling"])
                internet = st.selectbox("Internet service", OPTIONS["InternetService"], index=1)
                lines = ("No phone service" if phone == "No"
                         else st.selectbox("Multiple lines", ["No", "Yes"]))

        with st.container(border=True):
            st.markdown('<div class="section-title">Add-on services</div>', unsafe_allow_html=True)
            if internet == "No":
                st.info("No internet service: add-ons are not applicable.")
            extras = {}
            cols = st.columns(3)
            for i, col in enumerate(INTERNET_SERVICES):
                with cols[i % 3]:
                    extras[col] = ("No internet service" if internet == "No"
                                   else st.selectbox(col, ["No", "Yes"], key=f"x_{col}"))

    customer = {"gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
                "tenure": tenure, "PhoneService": phone, "MultipleLines": lines,
                "InternetService": internet, **extras, "Contract": contract,
                "PaperlessBilling": paperless, "PaymentMethod": payment,
                "MonthlyCharges": monthly, "TotalCharges": round(tenure * monthly, 2)}
    row = pd.DataFrame([customer])[FEATURES]
    proba = float(pipe.predict_proba(row)[0, 1])
    tier, tier_color, tier_bg = risk_tier(proba, threshold)
    gain = proba * monthly * months_saved * success_rate - offer_cost

    with right:
        st.markdown(
            f'<div class="card">{gauge_svg(proba, threshold)}'
            f'<div style="text-align:center;margin-top:6px">'
            f'<span class="badge" style="background:{tier_bg};color:{tier_color}">{tier}</span></div>'
            f'<div class="muted" style="text-align:center;margin-top:8px">'
            f'Black dot = decision threshold ({threshold:.2f})</div></div>', unsafe_allow_html=True)

        st.write("")
        m1, m2 = st.columns(2)
        with m1:
            kpi("Expected profit of offer", f"${gain:,.0f}",
                "worth sending" if gain > 0 else "not worth sending")
        with m2:
            kpi("Yearly revenue at risk", f"${monthly * 12:,.0f}", f"${monthly:,.0f} / month")

        st.write("")
        st.markdown('<div class="section-title">Why this score & what to do</div>', unsafe_allow_html=True)
        reasons = explain_row(row)
        if reasons:
            top = max(v for _, _, v in reasons)
            for label, action, val in reasons:
                st.markdown(
                    f'<div class="reason"><div class="title">{label}</div>'
                    f'<div class="action">➜ {action}</div>'
                    f'<div class="bar-bg"><div class="bar-fg" style="width:{val / top * 100:.0f}%"></div></div>'
                    f'<div class="muted">impact on risk: {val:+.2f} (log-odds)</div></div>',
                    unsafe_allow_html=True)
        else:
            st.success("No notable risk drivers for this customer.")
        st.caption("Total charges are estimated as tenure × monthly charges.")

# ----------------------------------------------------------------------------
# Tab 2: batch scoring
# ----------------------------------------------------------------------------
with tab2:
    st.markdown('<div class="section-title">Score a list of customers</div>', unsafe_allow_html=True)
    st.caption("Upload a CSV with the original Telco columns. A ready-made sample is in the repo: sample_customers.csv")
    with st.expander("Required columns"):
        st.code(", ".join(FEATURES))
    up = st.file_uploader("Customer CSV", type="csv", label_visibility="collapsed")

    if up is not None:
        raw = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in raw.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            data = prepare_batch(raw)
            data["churn_probability"] = pipe.predict_proba(data[FEATURES])[:, 1]
            data["risk_pct"] = (data["churn_probability"] * 100).round(1)
            data["send_offer"] = data["churn_probability"] >= threshold
            data["tier"] = data["churn_probability"].apply(lambda p: risk_tier(p, threshold)[0])
            data = data.sort_values("churn_probability", ascending=False)

            sel = data[data["send_offer"]]
            n_t = len(sel)
            exp_saved = (sel["churn_probability"] * sel["MonthlyCharges"] * months_saved * success_rate).sum()
            revenue_at_risk = (sel["churn_probability"] * sel["MonthlyCharges"] * 12).sum()

            k1, k2, k3, k4 = st.columns(4)
            with k1: kpi("Customers scored", f"{len(data):,}")
            with k2: kpi("Offers to send", f"{n_t:,}", f"{n_t / len(data):.0%} of customers")
            with k3: kpi("Campaign cost", f"${n_t * offer_cost:,.0f}")
            with k4: kpi("Expected net profit", f"${exp_saved - n_t * offer_cost:,.0f}",
                         f"${revenue_at_risk:,.0f} yearly revenue at risk")

            st.write("")
            c1, c2 = st.columns([1, 2], gap="large")
            with c1:
                st.markdown('<div class="section-title">Risk distribution</div>', unsafe_allow_html=True)
                fig, ax = plt.subplots(figsize=(5, 3.4))
                ax.hist(data["churn_probability"], bins=20, color=PRIMARY, alpha=.85, edgecolor="white")
                ax.axvline(threshold, color="#111827", ls="--", lw=1.2)
                ax.text(threshold + .01, ax.get_ylim()[1] * .92, "threshold", fontsize=8, color="#111827")
                ax.set_xlabel("Churn probability"); ax.set_ylabel("Customers")
                style_axes(ax)
                st.pyplot(fig, clear_figure=True)
            with c2:
                st.markdown('<div class="section-title">Highest-risk customers</div>', unsafe_allow_html=True)
                show = [c for c in ["customerID", "risk_pct", "tier", "Contract", "tenure", "MonthlyCharges"]
                        if c in data.columns]
                st.dataframe(
                    data[show].head(200), hide_index=True, width="stretch", height=330,
                    column_config={
                        "customerID": "Customer",
                        "risk_pct": st.column_config.ProgressColumn("Churn risk", min_value=0, max_value=100,
                                                                    format="%.0f%%"),
                        "tier": "Tier", "Contract": "Contract", "tenure": "Tenure",
                        "MonthlyCharges": st.column_config.NumberColumn("Monthly $", format="$%.2f"),
                    })
            st.download_button("⬇️ Download scored customers (CSV)",
                               data.drop(columns=["risk_pct"]).to_csv(index=False).encode("utf-8"),
                               "churn_scored.csv", "text/csv", type="primary")
    else:
        st.info("Upload a CSV to see risk scores, campaign cost and expected profit.")

# ----------------------------------------------------------------------------
# Tab 3: profit simulator
# ----------------------------------------------------------------------------
with tab3:
    st.markdown('<div class="section-title">Which threshold makes the most money?</div>', unsafe_allow_html=True)
    best_profit = max(profit_curve)
    target_all = expected_profit(OOF["y"], OOF["proba"], OOF["monthly"], 0.0, **kw)
    at_thr = expected_profit(OOF["y"], OOF["proba"], OOF["monthly"], threshold, **kw)

    k1, k2, k3 = st.columns(3)
    with k1: kpi("Best threshold", f"{recommended:.2f}", f"profit ${best_profit:,.0f}")
    with k2: kpi("Target everyone", f"${target_all:,.0f}", "no model, offer to all customers")
    with k3: kpi("Profit at your threshold", f"${at_thr:,.0f}", f"threshold {threshold:.2f}")

    st.write("")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(thresholds, profit_curve, color=PRIMARY, lw=2.4)
    ax.fill_between(thresholds, profit_curve, alpha=.08, color=PRIMARY)
    ax.axvline(recommended, color=GREEN, ls="--", lw=1.6, label=f"Best = {recommended:.2f}")
    ax.axvline(threshold, color="#111827", ls=":", lw=1.4, label=f"Selected = {threshold:.2f}")
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Expected profit ($)")
    ax.legend(frameon=False)
    style_axes(ax)
    st.pyplot(fig, clear_figure=True)
    st.info("Cheap offers favor a low threshold (contact many customers). Expensive offers or low success rates "
            "favor a high threshold (contact only the most likely churners), and that is where the model adds the most value. "
            "Curve computed on out-of-fold predictions of the training set.")

# ----------------------------------------------------------------------------
# Tab 4: model insights
# ----------------------------------------------------------------------------
with tab4:
    st.markdown('<div class="section-title">Model comparison (5-fold cross-validation)</div>', unsafe_allow_html=True)
    cv = pd.DataFrame(meta["cv"]).T.rename(columns={"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}).round(3)
    cv["Selected"] = ["✅" if n == meta["best_model"] else "" for n in cv.index]
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.dataframe(cv, width="stretch")
        st.markdown(
            f'<div class="muted">Held-out test set: ROC-AUC <b>{meta["test"]["roc_auc"]:.3f}</b> · '
            f'PR-AUC <b>{meta["test"]["pr_auc"]:.3f}</b></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown("""
**How it works**
1. Raw customer data goes in; feature engineering happens *inside* the pipeline (no train/serve skew).
2. Engineered features: average charge, charge difference, number of services, no-protection flag, auto-pay flag, tenure group.
3. The model outputs a churn probability; a profit-optimized threshold turns it into a decision.
4. SHAP explains each prediction and maps the drivers to retention actions.
""")
    with c2:
        shap_img = ROOT / "shap_summary.png"
        if shap_img.exists():
            st.markdown('<div class="section-title">What drives churn overall (SHAP)</div>', unsafe_allow_html=True)
            st.image(str(shap_img), width="stretch")
        else:
            st.info("Run `python -m src.explain` to generate the SHAP summary plot.")