"""FastAPI prediction service.   Run:  uvicorn api.main:app --reload"""
from contextlib import asynccontextmanager
from typing import List, Optional
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, create_model

from src.features import V_COLS
from src.scoring import FraudScorer

# Build the request schema programmatically: Time, V1..V28, Amount (+ optional id)
_fields = {c: (float, ...) for c in ["Time"] + V_COLS + ["Amount"]}
_fields["transaction_id"] = (Optional[str], None)
Transaction = create_model("Transaction", **_fields)


class Prediction(BaseModel):
    transaction_id: Optional[str] = None
    fraud_probability: float
    risk_score: float          # 0-100, 50 == cost-optimal decision threshold
    decision: str              # APPROVE | REVIEW | BLOCK
    reasons: list = []         # SHAP reason codes (only for REVIEW/BLOCK)
    latency_ms: float


scorer: Optional[FraudScorer] = None


@asynccontextmanager
async def lifespan(_):
    global scorer
    scorer = FraudScorer()      # load model, SHAP explainer and drift reference once at startup
    yield


app = FastAPI(title="Fraud Risk Scoring API", version="1.0.0", lifespan=lifespan,
              description="Real-time transaction risk scoring with explainability and drift monitoring.")


def _to_frame(txns):
    return pd.DataFrame([t.model_dump(exclude={"transaction_id"}) for t in txns])


@app.get("/health")
def health():
    return {"status": "ok", "model": scorer.meta["model_name"], "transactions_scored": scorer.n_scored}


@app.get("/model-info")
def model_info():
    m = scorer.meta
    return {"model": m["model_name"], "trained_at": m["trained_at"], "decision_threshold": m["threshold"],
            "cost_assumptions_usd": m["cost_assumptions"], "test_metrics": m["test_metrics"],
            "test_cost_savings_vs_no_model_pct": m["savings_pct"]}


@app.post("/predict", response_model=Prediction)
def predict(txn: Transaction):
    out = scorer.score(_to_frame([txn]))[0]
    return {**out, "transaction_id": txn.transaction_id}


@app.post("/predict/batch", response_model=List[Prediction])
def predict_batch(txns: List[Transaction]):
    if not 0 < len(txns) <= 1000:
        raise HTTPException(422, "Send between 1 and 1000 transactions per batch.")
    return [{**o, "transaction_id": t.transaction_id} for o, t in zip(scorer.score(_to_frame(txns)), txns)]


@app.get("/drift")
def drift():
    """Compares the last <=5000 scored transactions against the training reference."""
    return scorer.drift_status()
