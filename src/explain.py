"""SHAP explanations: global importance + per-transaction 'reason codes'."""
import numpy as np
import shap


def make_explainer(model):
    return shap.TreeExplainer(model)


def shap_values(explainer, X):
    sv = explainer.shap_values(X)
    if isinstance(sv, list):          # older shap / sklearn-style: [class0, class1]
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # (n, features, classes)
        sv = sv[:, :, 1]
    return sv


def reason_codes(explainer, X_row, top_k=5):
    """Top features pushing THIS transaction's score up (toward fraud) or down."""
    sv = shap_values(explainer, X_row)[0]
    order = np.argsort(-np.abs(sv))[:top_k]
    cols = list(X_row.columns)
    return [{"feature": cols[i], "value": round(float(X_row.iloc[0, i]), 4),
             "shap": round(float(sv[i]), 4),
             "direction": "increases_risk" if sv[i] > 0 else "decreases_risk"} for i in order]
