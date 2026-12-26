"""Production scoring layer shared by the API and the stream simulator.

- loads model + metadata once
- converts probability -> 0-100 risk score -> APPROVE / REVIEW / BLOCK
- attaches SHAP reason codes to flagged transactions only (keeps latency low)
- keeps a rolling buffer and runs drift checks (PSI) against the training reference
"""
import json, time
from collections import deque
import numpy as np, pandas as pd, joblib

from .config import MODEL_DIR
from .features import build_features, FEATURES
from .cost import risk_score
from .explain import make_explainer, shap_values
from .drift import drift_report, psi


class FraudScorer:
    def __init__(self, buffer_size=5000):
        self.model = joblib.load(MODEL_DIR / "model.joblib")
        self.meta = json.load(open(MODEL_DIR / "meta.json"))
        self.threshold = self.meta["threshold"]
        self.review_score, self.block_score = self.meta["review_score"], self.meta["block_score"]
        self.explainer = make_explainer(self.model)
        self.ref_X = pd.read_parquet(MODEL_DIR / "reference_sample.parquet")
        self.ref_scores = pd.read_parquet(MODEL_DIR / "reference_scores.parquet")["p"].values
        self.buf_X, self.buf_p = deque(maxlen=buffer_size), deque(maxlen=buffer_size)
        self.n_scored = 0

    def _decision(self, s):
        return "BLOCK" if s >= self.block_score else "REVIEW" if s >= self.review_score else "APPROVE"

    def score(self, raw: pd.DataFrame, top_k=4):
        """raw: DataFrame with Time, V1..V28, Amount. Returns list of dicts."""
        t0 = time.perf_counter()
        X = build_features(raw)
        p = self.model.predict_proba(X)[:, 1]
        sc = risk_score(p, self.threshold)
        flagged = np.where(sc >= self.review_score)[0]
        reasons = {}
        if len(flagged):
            sv = shap_values(self.explainer, X.iloc[flagged])
            for r, i in enumerate(flagged):
                o = np.argsort(-np.abs(sv[r]))[:top_k]
                reasons[int(i)] = [{"feature": FEATURES[j], "value": round(float(X.iloc[i, j]), 3),
                                    "shap": round(float(sv[r][j]), 3),
                                    "effect": "raises_risk" if sv[r][j] > 0 else "lowers_risk"} for j in o]
        self.buf_X.extend(X.values.tolist()); self.buf_p.extend(p.tolist()); self.n_scored += len(raw)
        ms = (time.perf_counter() - t0) * 1000 / len(raw)
        return [{"fraud_probability": round(float(p[i]), 5), "risk_score": round(float(sc[i]), 1),
                 "decision": self._decision(sc[i]), "reasons": reasons.get(i, []),
                 "latency_ms": round(ms, 2)} for i in range(len(raw))]

    def drift_status(self, min_rows=500):
        """Tiered policy: feature drift alone = WARNING (watch); score drift = CRITICAL (investigate/retrain)."""
        n = len(self.buf_p)
        if n < min_rows:
            return {"status": "INSUFFICIENT_DATA", "rows_in_window": n, "needed": min_rows}
        cur = pd.DataFrame(list(self.buf_X), columns=FEATURES)
        rep = drift_report(self.ref_X, cur)
        s_psi = psi(self.ref_scores, np.array(self.buf_p))
        major = rep[rep.status == "MAJOR"].feature.tolist()
        if s_psi > 0.25:
            status, action = "CRITICAL", "Score distribution shifted: investigate new fraud pattern, label recent cases, retrain."
        elif s_psi > 0.10 or major:
            status, action = "WARNING", "Input drift detected but scores stable: monitor closely, check upstream data."
        else:
            status, action = "OK", "No action needed."
        return {"status": status, "recommended_action": action, "rows_in_window": n,
                "score_psi": round(s_psi, 4), "n_major_drift_features": len(major),
                "top_drifting_features": rep.head(5)[["feature", "psi", "status"]].round(3).to_dict("records")}
