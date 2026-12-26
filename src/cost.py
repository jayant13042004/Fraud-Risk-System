"""Business-cost model + threshold optimisation.

Cost of a decision at threshold t:
  missed fraud (FN)     -> stolen amount + chargeback fee
  any flagged txn       -> review cost
  false alarm (FP)      -> extra customer-friction cost
"""
import numpy as np
from .config import CHARGEBACK_FEE, REVIEW_COST, FP_FRICTION_COST


def total_cost(y, flag, amount, chargeback=CHARGEBACK_FEE, review=REVIEW_COST, friction=FP_FRICTION_COST):
    y, flag, amount = np.asarray(y).astype(bool), np.asarray(flag).astype(bool), np.asarray(amount)
    fn = y & ~flag
    fp = ~y & flag
    return {
        "fn_cost": float((amount[fn] + chargeback).sum()),
        "review_cost": float(flag.sum() * review),
        "fp_friction_cost": float(fp.sum() * friction),
        "total": float((amount[fn] + chargeback).sum() + flag.sum() * review + fp.sum() * friction),
    }


def no_model_cost(y, amount, chargeback=CHARGEBACK_FEE):
    """Baseline: approve everything -> every fraud goes through."""
    return total_cost(y, np.zeros(len(y), bool), amount, chargeback)["total"]


def cost_curve(y, p, amount, grid=None, **kw):
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    return grid, np.array([total_cost(y, p >= t, amount, **kw)["total"] for t in grid])


def optimal_threshold(y, p, amount, **kw):
    grid, costs = cost_curve(y, p, amount, **kw)
    i = int(np.argmin(costs))
    return float(grid[i]), float(costs[i])


def f1_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-9, None)
    return float(th[int(np.argmax(f1))])


def risk_score(p, threshold):
    """Map probability -> 0-100 so that score 50 == the cost-optimal threshold (easy for ops teams)."""
    p = np.asarray(p, dtype=float)
    return np.where(p <= threshold, 50 * p / threshold, 50 + 50 * (p - threshold) / (1 - threshold)).clip(0, 100)
