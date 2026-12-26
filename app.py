"""Streamlit demo for the Fraud Risk Scoring System.   Run:  streamlit run app.py

Pages: 1) Score a transaction  2) Live stream simulator  3) Cost & threshold explorer  4) Drift monitor
The model runs inside the app (no backend needed); page 1 can optionally call your deployed API instead.
"""
import time

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from src.config import ROOT
from src.cost import risk_score
from src.drift import drift_report, psi
from src.explain import shap_values
from src.features import FEATURES, RAW_COLS, build_features
from src.scoring import FraudScorer

st.set_page_config(page_title="Fraud Risk Scoring", page_icon="🛡️", layout="wide")
DEMO_PATH = ROOT / "data" / "demo_stream.csv"
RED, BLUE, GREEN, GREY = "#d62728", "#1f77b4", "#2ca02c", "#888888"


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading model...")
def load_scorer() -> FraudScorer:
    return FraudScorer()


@st.cache_data(show_spinner=False)
def load_demo() -> pd.DataFrame:
    return pd.read_csv(DEMO_PATH).sort_values("Time").reset_index(drop=True)


S = load_scorer()
META = S.meta
COSTS = META["cost_assumptions"]
if not DEMO_PATH.exists():
    st.error("`data/demo_stream.csv` is missing. Run `python -m src.make_demo_data` and commit the file.")
    st.stop()
DEMO = load_demo()


# ----------------------------------------------------------------------------- scoring helpers
def decide(score: float) -> str:
    return "BLOCK" if score >= S.block_score else "REVIEW" if score >= S.review_score else "APPROVE"


def score_frame(raw: pd.DataFrame):
    """Vectorised scoring. Returns (features, probability, 0-100 risk score)."""
    X = build_features(raw)
    p = S.model.predict_proba(X)[:, 1]
    return X, p, risk_score(p, S.threshold)


def score_one_local(row: dict) -> dict:
    t = time.perf_counter()
    X, p, sc = score_frame(pd.DataFrame([row]))
    sv = shap_values(S.explainer, X)[0]
    order = np.argsort(-np.abs(sv))[:6]
    reasons = [{"feature": FEATURES[j], "value": round(float(X.iloc[0, j]), 3), "shap": round(float(sv[j]), 3),
                "effect": "raises_risk" if sv[j] > 0 else "lowers_risk"} for j in order]
    return {"fraud_probability": float(p[0]), "risk_score": float(sc[0]), "decision": decide(sc[0]),
            "reasons": reasons, "latency_ms": (time.perf_counter() - t) * 1000}


def score_one_api(url: str, row: dict) -> dict:
    t = time.perf_counter()
    r = requests.post(url.rstrip("/") + "/predict", json={**row, "transaction_id": "streamlit_demo"}, timeout=90)
    r.raise_for_status()
    out = r.json()
    out["latency_ms"] = (time.perf_counter() - t) * 1000      # full round trip incl. network
    return out


def default_api_url() -> str:
    try:
        return st.secrets.get("API_URL", "")
    except Exception:
        return ""


def decision_banner(decision: str):
    {"APPROVE": st.success, "REVIEW": st.warning, "BLOCK": st.error}[decision](f"### Decision: {decision}")


# ----------------------------------------------------------------------------- page 1
def page_score():
    st.header("Score a transaction")
    st.caption("Pick a real transaction from the held-out test period, tweak the most influential fields, "
               "and watch the risk score and the SHAP explanation react.")
    left, right = st.columns([1, 1.1], gap="large")

    with left:
        kind = st.selectbox("Start from", ["A real FRAUD transaction", "A real LEGITIMATE transaction"])
        pool = DEMO[DEMO.Class == (1 if "FRAUD" in kind else 0)].reset_index(drop=True)
        n = int(st.number_input("Example number", 1, min(len(pool), 75), 1)) - 1
        base = pool.iloc[n]
        tag = f"{kind[:8]}_{n}"
        st.markdown("**Edit key fields**")
        row = {c: float(base[c]) for c in RAW_COLS}
        row["Amount"] = st.number_input("Amount ($)", 0.0, 30000.0, float(round(base.Amount, 2)), step=10.0, key=f"amt_{tag}")
        for c in ["V14", "V4", "V12", "V10", "V11"]:
            lo, hi = float(DEMO[c].min()), float(DEMO[c].max())
            row[c] = st.slider(c, lo, hi, float(np.clip(base[c], lo, hi)), key=f"{c}_{tag}")
        st.caption("V1-V28 are anonymised PCA components (dataset privacy), which is why reasons show as V14, V4, etc.")
        mode = st.radio("Score with", ["Embedded model", "Deployed API"], horizontal=True)
        url = ""
        if mode == "Deployed API":
            url = st.text_input("API base URL", default_api_url(), placeholder="https://your-app.onrender.com")
            st.caption("Free hosting sleeps when idle: the first call can take about a minute.")
            go = st.button("Send to API", type="primary", disabled=not url)

    with right:
        result = None
        try:
            if mode == "Embedded model":
                result = score_one_local(row)
            elif go:
                with st.spinner("Calling API (may be waking up)..."):
                    result = score_one_api(url, row)
                    st.session_state["api_result"] = result
            else:
                result = st.session_state.get("api_result")
        except Exception as e:                                             # noqa: BLE001
            st.error(f"API call failed: {e}")
        if result is None:
            st.info("Enter your API URL and press **Send to API**." if mode == "Deployed API" else "")
            return
        decision_banner(result["decision"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Fraud probability", f"{result['fraud_probability']:.2%}")
        m2.metric("Risk score (0-100)", f"{result['risk_score']:.1f}")
        m3.metric("Latency", f"{result['latency_ms']:.0f} ms")
        st.progress(min(result["risk_score"] / 100, 1.0))
        st.caption(f"Score 50 = cost-optimal threshold ({S.threshold:.2f}). "
                   f"REVIEW at {S.review_score}+, BLOCK at {S.block_score}+.")
        if result["reasons"]:
            rs = pd.DataFrame(result["reasons"])
            rs["label"] = rs.feature + " = " + rs.value.round(2).astype(str)
            chart = alt.Chart(rs).mark_bar().encode(
                x=alt.X("shap:Q", title="Impact on risk (SHAP)"),
                y=alt.Y("label:N", sort=None, title=None),
                color=alt.condition(alt.datum.shap > 0, alt.value(RED), alt.value(BLUE)),
                tooltip=["feature", "value", "shap", "effect"]).properties(height=240, title="Why this score? (red raises risk, blue lowers it)")
            st.altair_chart(chart)
        else:
            st.caption("Reason codes are returned only for REVIEW/BLOCK decisions (APPROVE needs no explanation).")
        with st.expander("Raw API-style response"):
            st.json(result)


# ----------------------------------------------------------------------------- page 2
def page_stream():
    st.header("Live stream simulator")
    st.caption("Replays held-out test transactions in time order, scoring them in small micro-batches. "
               "The sample over-represents fraud (about 2.4% vs 0.13% in reality), so use page 3 for realistic cost estimates.")
    c1, c2 = st.columns(2)
    n = c1.slider("Transactions to replay", 300, len(DEMO), min(1500, len(DEMO)), step=100)
    speed = c2.select_slider("Speed", ["Fast", "Medium", "Slow"], "Fast")
    delay = {"Fast": 0.01, "Medium": 0.08, "Slow": 0.25}[speed]
    if not st.button("Start stream", type="primary"):
        st.info("Press **Start stream**.")
        return

    stream, batch = DEMO.iloc[:n], 25
    cb, rv, fr = COSTS["chargeback_fee"], COSTS["review_cost"], COSTS["fp_friction_cost"]
    kpi, kpi2, chart_ph, table_ph, bar = st.empty(), st.empty(), st.empty(), st.empty(), st.progress(0)
    tp = fp = fn = flagged = 0
    cost = base = 0.0
    hist, lat, recent = [], [], []
    for s in range(0, n, batch):
        chunk = stream.iloc[s:s + batch]
        t = time.perf_counter()
        _, p, sc = score_frame(chunk)
        lat.append((time.perf_counter() - t) * 1000 / len(chunk))
        flag, y, amt = sc >= S.review_score, chunk.Class.values == 1, chunk.Amount.values
        tp += int((flag & y).sum()); fp += int((flag & ~y).sum()); fn += int((~flag & y).sum()); flagged += int(flag.sum())
        cost += float((amt[~flag & y] + cb).sum() + flag.sum() * rv + (flag & ~y).sum() * fr)
        base += float((amt[y] + cb).sum())
        hist.append({"transactions": s + len(chunk), "With model": cost, "No model": base})
        for i in np.where(flag)[0]:
            recent.append({"time (s)": int(chunk.Time.iloc[i]), "amount ($)": round(float(amt[i]), 2),
                           "risk score": round(float(sc[i]), 1), "decision": decide(sc[i]),
                           "actual": "FRAUD" if y[i] else "false alarm"})
        with kpi.container():
            a = st.columns(5)
            a[0].metric("Processed", f"{s + len(chunk):,}"); a[1].metric("Flagged", flagged)
            a[2].metric("Fraud caught", tp); a[3].metric("Fraud missed", fn); a[4].metric("False alarms", fp)
        with kpi2.container():
            b = st.columns(3)
            b[0].metric("Cost with model", f"${cost:,.0f}"); b[1].metric("Cost with no model", f"${base:,.0f}")
            b[2].metric("Saved", f"{(1 - cost / base) * 100:.0f}%" if base else "-")
        h = pd.DataFrame(hist).melt("transactions", var_name="policy", value_name="cumulative cost ($)")
        chart_ph.altair_chart(alt.Chart(h).mark_line().encode(
            x="transactions:Q", y="cumulative cost ($):Q",
            color=alt.Color("policy:N", scale=alt.Scale(domain=["With model", "No model"], range=[GREEN, RED]))).properties(height=260))
        if recent:
            table_ph.dataframe(pd.DataFrame(recent[-8:][::-1]), hide_index=True)
        bar.progress(min((s + len(chunk)) / n, 1.0))
        time.sleep(delay)
    st.success(f"Done. Average scoring time: {np.mean(lat):.2f} ms per transaction (batched, incl. feature building).")


# ----------------------------------------------------------------------------- page 3
@st.cache_data(show_spinner=False)
def demo_probs() -> np.ndarray:
    return score_frame(DEMO)[1]


def cost_grid(p, y, amt, w, cb, rv, fr, grid):
    flag = p[:, None] >= grid[None, :]
    yb = y.astype(bool)[:, None]
    c = (yb & ~flag) * (amt[:, None] + cb) + flag * rv + (~yb & flag) * fr
    return (w[:, None] * c).sum(0)


def page_cost():
    st.header("Cost & threshold explorer")
    st.caption("The best decision threshold depends on what mistakes cost *your* business. Change the costs and watch "
               "the optimum move. Legit rows are re-weighted so the sample behaves like the real test period "
               "(fraud rate about 0.13%).")
    c1, c2, c3 = st.columns(3)
    cb = c1.slider("Chargeback fee per missed fraud ($)", 0, 100, int(COSTS["chargeback_fee"]))
    rv = c2.slider("Review cost per flagged txn ($)", 0, 50, int(COSTS["review_cost"]))
    fr = c3.slider("Extra customer-friction cost per false alarm ($)", 0, 200, int(COSTS["fp_friction_cost"]))
    st.caption("A missed fraud always also costs the stolen amount itself.")

    p, y, amt, w = demo_probs(), DEMO.Class.values, DEMO.Amount.values, DEMO.weight.values
    grid = np.round(np.linspace(0.01, 0.99, 99), 2)
    costs = cost_grid(p, y, amt, w, cb, rv, fr, grid)
    i = int(np.argmin(costs)); t_opt = float(grid[i])
    no_model = float((w * y * (amt + cb)).sum())
    at = lambda t: float(cost_grid(p, y, amt, w, cb, rv, fr, np.array([t]))[0])
    flag = p >= t_opt
    prec = float((w * (flag & (y == 1))).sum() / max((w * flag).sum(), 1e-9))
    rec = float(((flag) & (y == 1)).sum() / (y == 1).sum())

    m = st.columns(5)
    m[0].metric("Optimal threshold", f"{t_opt:.2f}")
    m[1].metric("Cost at optimum", f"${costs[i]:,.0f}", f"{(1 - costs[i] / no_model) * 100:.0f}% vs no model")
    m[2].metric("Precision / recall there", f"{prec:.2f} / {rec:.2f}")
    m[3].metric("Cost at default 0.50", f"${at(0.5):,.0f}")
    m[4].metric(f"Cost at deployed {S.threshold:.2f}", f"${at(S.threshold):,.0f}")
    df = pd.DataFrame({"threshold": grid, "total cost ($)": costs})
    line = alt.Chart(df).mark_line().encode(x="threshold:Q", y=alt.Y("total cost ($):Q", scale=alt.Scale(zero=False)))
    rules = alt.Chart(pd.DataFrame({"t": [t_opt, S.threshold], "what": ["optimal for these costs", "deployed model"]})).mark_rule(
        strokeDash=[5, 4]).encode(x="t:Q", color=alt.Color("what:N", scale=alt.Scale(range=[GREEN, GREY])))
    st.altair_chart((line + rules).properties(height=320, title="Total cost vs decision threshold (test period)"))
    st.caption("Estimates come from all 75 test frauds plus a re-weighted 3,000-row legit sample, so they are noisy. "
               "With the default costs the curve is nearly flat over a wide range: many thresholds cost almost the same. "
               "The takeaway is how the optimum moves when costs change.")
    st.info("Try this: set review + friction costs to 0 and the optimum drops (flag aggressively). "
            "Set friction to 150 and it rises (flag only near-certain fraud).")


# ----------------------------------------------------------------------------- page 4
@st.cache_data(show_spinner=False)
def natural_sample() -> pd.DataFrame:
    """Re-sample using the weights so the window has the real fraud rate."""
    return DEMO.sample(n=3000, weights="weight", replace=True, random_state=0).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def baseline_alert_rate() -> float:
    return float((score_frame(natural_sample())[2] >= S.review_score).mean())


def page_drift():
    st.header("Drift monitor")
    st.caption("Compares a window of incoming transactions with the training data. Simulate a new fraud pattern "
               "by shifting features, and watch the alert policy react.")
    c1, c2, c3 = st.columns(3)
    d14 = c1.slider("Shift V14", -4.0, 4.0, 0.0, 0.5)
    d4 = c2.slider("Shift V4", -4.0, 4.0, 0.0, 0.5)
    mult = c3.slider("Amount multiplier", 1.0, 5.0, 1.0, 0.5)
    cur = natural_sample().copy()
    cur["V14"] += d14; cur["V4"] += d4; cur["Amount"] *= mult
    X, p, sc = score_frame(cur)
    rep = drift_report(S.ref_X, X)
    s_psi = psi(S.ref_scores, p)
    major = int((rep.status == "MAJOR").sum())
    if s_psi > 0.25:
        st.error("### CRITICAL: score distribution shifted. Investigate a new fraud pattern, label recent cases, retrain.")
    elif s_psi > 0.10 or major:
        st.warning("### WARNING: input drift detected but scores are stable. Monitor closely and check upstream data.")
    else:
        st.success("### OK: no action needed.")
    m = st.columns(3)
    m[0].metric("Score PSI", f"{s_psi:.3f}", help="<0.10 stable, 0.10-0.25 moderate, >0.25 major")
    m[1].metric("Features with MAJOR drift", f"{major} / {len(FEATURES)}")
    m[2].metric("Alert rate", f"{(sc >= S.review_score).mean():.2%}", f"{((sc >= S.review_score).mean() - baseline_alert_rate()) * 100:+.2f} pts vs unshifted")
    top = rep.head(12).copy()
    top["level"] = np.where(top.psi > 0.25, "major (>0.25)", np.where(top.psi > 0.10, "moderate", "stable"))
    st.altair_chart(alt.Chart(top).mark_bar().encode(
        x=alt.X("psi:Q", title="PSI (population stability index)"), y=alt.Y("feature:N", sort="-x", title=None),
        color=alt.Color("level:N", scale=alt.Scale(domain=["stable", "moderate", "major (>0.25)"], range=[BLUE, "#ff7f0e", RED])),
        tooltip=["feature", "psi", "ks_stat"]).properties(height=340, title="Top drifting features vs training data"))
    st.caption("With no sliders moved you will already see WARNING: V1, V3 and others really did shift between day 1 "
               "and day 2 of this dataset, yet the model's scores stayed stable. That is why the policy treats "
               "feature-only drift as a warning and score drift as critical.")


# ----------------------------------------------------------------------------- layout
PAGES = {"1. Score a transaction": page_score, "2. Live stream simulator": page_stream,
         "3. Cost & threshold explorer": page_cost, "4. Drift monitor": page_drift}
st.sidebar.title("🛡️ Fraud Risk Scoring")
choice = st.sidebar.radio("Page", list(PAGES))
tm = META["test_metrics"]
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Model:** {META['model_name']}  \n**Threshold:** {META['threshold']:.2f}  \n"
                    f"**Test PR-AUC:** {tm['pr_auc']:.2f}  \n**Precision / recall:** {tm['precision']:.2f} / {tm['recall']:.2f}  \n"
                    f"**Cost saved vs no model:** {META['savings_pct']}%")
st.sidebar.caption("Trained on a chronological split of the ULB credit-card fraud data (284,807 txns, 0.17% fraud).")
PAGES[choice]()