"""Data loading and chronological splitting."""
import pandas as pd
from .config import DATA_PATH, TRAIN_FRAC, VAL_FRAC


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Download the ULB Credit Card Fraud dataset "
            "(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into data/.")
    return pd.read_csv(DATA_PATH).sort_values("Time").reset_index(drop=True)


def time_split(df: pd.DataFrame):
    """Chronological split. Random splits leak future patterns and overstate fraud-model performance."""
    n = len(df)
    a, b = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()
