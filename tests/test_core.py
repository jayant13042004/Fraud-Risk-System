import numpy as np, pytest
from src.cost import total_cost, optimal_threshold, risk_score, no_model_cost
from src.drift import psi


def test_cost_math():
    y = np.array([1, 1, 0, 0]); flag = np.array([True, False, True, False]); amt = np.array([100., 200., 50., 10.])
    c = total_cost(y, flag, amt, chargeback=15, review=5, friction=5)
    assert c["fn_cost"] == 215            # missed the $200 fraud + $15 chargeback
    assert c["review_cost"] == 10         # 2 flagged
    assert c["fp_friction_cost"] == 5     # 1 false positive
    assert no_model_cost(y, amt) == (100 + 15) + (200 + 15)


def test_optimal_threshold_moves_with_costs():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.05).astype(int)
    p = np.clip(rng.normal(0.25 + 0.4 * y, 0.15), 0, 1); amt = np.full(5000, 100.)
    t_cheap, _ = optimal_threshold(y, p, amt, review=1, friction=0)       # cheap alarms -> low threshold
    t_costly, _ = optimal_threshold(y, p, amt, review=100, friction=100)  # costly alarms -> high threshold
    assert t_cheap < t_costly


def test_risk_score_is_50_at_threshold_and_monotonic():
    t = 0.2; p = np.linspace(0, 1, 101); s = risk_score(p, t)
    assert abs(float(risk_score(np.array([t]), t)[0]) - 50) < 1e-9
    assert np.all(np.diff(s) >= 0) and s.min() == 0 and s.max() == 100


def test_psi_detects_shift():
    rng = np.random.default_rng(1); a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.1
    assert psi(a, rng.normal(1.5, 1, 5000)) > 0.25


@pytest.fixture(scope="module")
def client():
    from pathlib import Path
    if not (Path(__file__).parent.parent / "models" / "model.joblib").exists():
        pytest.skip("train the model first: python -m src.train")
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def _txn(**kw):
    d = {"Time": 1000.0, "Amount": 25.0, **{f"V{i}": 0.0 for i in range(1, 29)}}; d.update(kw); return d


def test_api_health_and_predict(client):
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/predict", json=_txn(transaction_id="t1"))
    assert r.status_code == 200
    b = r.json(); assert 0 <= b["fraud_probability"] <= 1 and b["decision"] in {"APPROVE", "REVIEW", "BLOCK"}
    assert b["transaction_id"] == "t1"


def test_api_flags_fraud_like_txn_with_reasons(client):
    r = client.post("/predict", json=_txn(V14=-10.0, V4=6.0, V12=-9.0, V10=-8.0, Amount=500.0)).json()
    assert r["decision"] in {"REVIEW", "BLOCK"} and len(r["reasons"]) > 0


def test_api_validation_and_batch(client):
    assert client.post("/predict", json={"Time": 1}).status_code == 422
    assert len(client.post("/predict/batch", json=[_txn(), _txn()]).json()) == 2
