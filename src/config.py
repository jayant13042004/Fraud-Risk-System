"""Central configuration: paths, split ratios, and business-cost assumptions."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
for d in (MODEL_DIR, REPORT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.60, 0.20      # remaining 20% = test (chronological)

# ---- Business cost assumptions (USD). Change these and re-run: the optimal
# ---- threshold moves accordingly. That is the whole point of cost-based tuning.
CHARGEBACK_FEE = 15.0   # fee/penalty charged on every missed fraud (on top of the stolen amount)
REVIEW_COST = 5.0       # analyst time for any flagged transaction (fraud or not)
FP_FRICTION_COST = 5.0  # extra cost when a LEGIT customer is declined/challenged (churn, support call)

# ---- Decision policy on the 0-100 risk score (50 == cost-optimal threshold)
REVIEW_SCORE = 50
BLOCK_SCORE = 85
