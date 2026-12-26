"""Feature engineering shared by training, API and simulation (single source of truth)."""
import numpy as np
import pandas as pd

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Amount_log"] + V_COLS
RAW_COLS = ["Time"] + V_COLS + ["Amount"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """V1..V28 are PCA components supplied by the dataset; we add log(Amount).

    NOTE: an hour-of-day feature was tried and DROPPED on purpose. The data spans only 48h, so the model
    can't learn a real daily cycle, it created spurious 'drift' (train/test cover different clock hours),
    and removing it left PR-AUC unchanged (0.797 -> 0.793).
    """
    out = pd.DataFrame(index=df.index)
    out["Amount_log"] = np.log1p(df["Amount"].clip(lower=0))   # tame the heavy-tailed amount
    for c in V_COLS:
        out[c] = df[c]
    return out[FEATURES]
