# Real-Time Fraud Detection & Risk Scoring System

**Live demo (dashboard):** https://fraud-risk-system-jayant.streamlit.app/
**Live API docs:** https://fraud-risk-system.onrender.com/docs  (free tier, first request may take about a minute)

An end-to-end ML system that scores card transactions in real time, **decides APPROVE / REVIEW / BLOCK by minimising business cost instead of maximising accuracy**, explains every flagged decision with SHAP, and monitors itself for data drift.

<!-- After deploying, add: **Live demo:** https://YOUR-APP.onrender.com/docs (free tier, the first request may take about a minute to wake up) -->

| | |
|---|---|
| **Data** | [ULB Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions, 492 frauds (**0.17%**, about 474:1 imbalance in training) |
| **Final model** | XGBoost with moderate class weighting; decision threshold tuned on a business cost function |
| **Held-out test** (last 20% of the timeline, 75 frauds) | PR-AUC **0.80** (95% CI 0.69-0.86), precision **0.81**, recall **0.76** |
| **Business impact (test)** | **62.5% lower fraud cost** than approving everything ($3,323 vs $8,854) |
| **Serving** | FastAPI, about 11 ms median latency including SHAP reasons (in-process, laptop CPU), 7 automated tests, Dockerfile |

```
raw txn --> FastAPI /predict --> features --> XGBoost --> probability --> 0-100 risk score --> APPROVE / REVIEW / BLOCK
                                     |                                         |
                                     +--> rolling buffer --> /drift (PSI)      +--> SHAP reason codes (flagged only)
```

## What this project demonstrates

| Requirement | Where / result |
|---|---|
| Highly imbalanced data | Chronological split, class weighting, PR-AUC instead of accuracy or ROC-AUC (`src/train.py`, sections 1-2) |
| Logistic Regression vs Random Forest vs XGBoost vs LightGBM | Comparison table below, with **bootstrap 95% confidence intervals** and single-row serving latency |
| Cost-sensitive learning | `scale_pos_weight` experiment (none / sqrt / full) plus a dollar-cost objective for the final decision |
| Threshold optimisation | `src/cost.py`: missed fraud = stolen amount + chargeback fee; false alarm = review time + customer friction. Threshold tuned on out-of-fold time-series CV; **sensitivity analysis** shows how it moves with costs |
| Precision-recall analysis | `reports/figures/01_pr_curves.png` |
| SHAP explainability | Global plots, a single-fraud waterfall, and live **reason codes in the API response** |
| Drift detection | PSI + KS test per feature, score-PSI, rolling-window performance, injected-drift demo, tiered alert policy |
| Prediction API | `api/main.py`: `/predict`, `/predict/batch`, `/model-info`, `/drift`, `/health` |
| Real-time simulation | `src/simulate_stream.py` replays the test period in time order through the API |

## Results

### 1. Model comparison

Train = first 60% of the timeline, validation = next 20%, **test = last 20%, never seen during training or tuning**. Each model's threshold was chosen on validation by minimising cost, then scored on test.

| Model | Test PR-AUC (95% CI) | Precision | Recall | Test cost | Saving vs no model | Latency per row |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.746 [0.63, 0.85] | 0.50 | 0.80 | $3,513 | 60.3% | 1.1 ms |
| Random Forest | 0.814 [0.71, 0.88] | 0.82 | 0.77 | $3,076 | 65.3% | 8.2 ms |
| **XGBoost (selected)** | 0.797 [0.69, 0.86] | 0.89 | 0.76 | $3,263 | 63.1% | 1.5 ms |
| LightGBM | 0.796 [0.69, 0.86] | 0.79 | 0.76 | $3,343 | 62.2% | 0.8 ms |

No-model baseline (approve everything): **$8,854**.

**Honest reading:** the confidence intervals overlap heavily. With about 75 test frauds, the three tree models are statistically tied, and Random Forest's slightly higher PR-AUC is not a significant win. XGBoost was selected for the best validation PR-AUC, low latency, small size, and native SHAP support. All four models cut costs by 60-65% versus doing nothing, so I report the tie instead of declaring a false winner.

![PR curves](reports/figures/01_pr_curves.png)

### 2. Cost-sensitive learning (XGBoost)

| Class weight | Test PR-AUC | Recall | Precision | Test cost |
|---|---|---|---|---|
| none (1) | 0.787 | 0.72 | 0.95 | $4,537 |
| sqrt(neg/pos), about 22 | 0.797 | 0.76 | 0.89 | $3,263 |
| full (474) | 0.791 | 0.76 | 0.90 | $3,253 |

Without weighting, the model misses more fraud and costs about 39% more. Moderate and full weighting perform about the same on cost, but full weighting distorts the probabilities (the best threshold jumps to 0.95), so I use the square-root weight, which keeps scores well-behaved.

### 3. Business-cost threshold optimisation

Cost model (all values configurable in `src/config.py`):

- **Missed fraud:** stolen amount + $15 chargeback fee
- **Any flagged transaction:** $5 review cost
- **False alarm:** extra $5 customer-friction cost

| Strategy | Threshold | Precision | Recall | False alarms | Missed | Test cost |
|---|---|---|---|---|---|---|
| Default 0.50 | 0.50 | 0.89 | 0.76 | 7 | 18 | $3,263 |
| Max-F1 (OOF) | 0.66 | 0.89 | 0.76 | 7 | 18 | $3,263 |
| Min-cost (validation only) | 0.57 | 0.89 | 0.76 | 7 | 18 | $3,263 |
| **Min-cost (time-CV OOF), deployed** | 0.25 | 0.81 | 0.76 | 13 | 18 | $3,323 |

![Cost curve](reports/figures/02_cost_curve.png)

**The honest finding:** under the default cost assumptions the cost curve is **flat across a wide range of thresholds**. The strategies differ by about 2% ($60, or 6 extra false alarms), and the deployed threshold was not better than the default on this test set. That is within noise for 75 frauds. The value of the cost framework is not the exact number 0.25. It is that **the right threshold depends on the business**, and it moves a lot when the costs change:

![Threshold sensitivity](reports/figures/03_threshold_sensitivity.png)

If false alarms are cheap, the optimal policy flags aggressively (low threshold); if they are expensive, it flags almost nothing (threshold near 1). A fixed 0.5 cannot be right for both kinds of business. The full grid is in `reports/threshold_sensitivity.csv`.

> **Method note:** the threshold was tuned on out-of-fold predictions from an expanding-window time-series CV over train + validation (**314 frauds**) instead of the 57-fraud validation set, because a single small validation set gives a jumpy optimum. This method was fixed before looking at test results, and I report its test outcome as-is.

### 4. Explainability (SHAP)

Top drivers by mean |SHAP|: **V4 (1.61), V14 (1.48), V12 (0.84), V10 (0.57), V11 (0.55)**, then V1, V8 and log-Amount.

![SHAP waterfall of a caught fraud](reports/figures/06_shap_waterfall_fraud.png)

Every REVIEW or BLOCK response from the API includes the top-4 reason codes. *Caveat: V1-V28 are anonymised PCA components, so the reasons are not human-readable on this dataset. With real named features (for example "amount 10x the usual", "new country") the same code produces analyst-readable reasons.*

### 5. Drift monitoring

- **Real input drift found:** between the training window and the test window, V1 (PSI 1.46), V3 (1.06), V28 (0.72), V11 (0.44) and others exceed the 0.25 "major" threshold. But the **score PSI is only 0.010**: the inputs moved, the model's behaviour did not.
- **Tiered alert policy:** feature-only drift = `WARNING` (watch); **score drift = `CRITICAL`** (investigate, label recent cases, retrain). The clean replay stays at `WARNING`, as it should.
- **Injected-drift demo** (a new fraud pattern appears halfway through the stream): `/drift` goes `WARNING` to `CRITICAL` within about 2,000 transactions, with score PSI rising from about 0.01 to 0.69.
- **Rolling performance** across four test windows: PR-AUC 0.89 / 0.78 / 0.89 / 0.56. The last window has only 11 frauds (recall 0.55), so it is a signal to monitor, not a conclusion.

![Top drifting features](reports/figures/07_drift_psi.png)

### 6. Real-time simulation

6,000 test transactions (all 75 frauds plus a time-ordered sample of legitimate ones) replayed through the API:

| Metric | Result |
|---|---|
| Fraud caught / missed / false alarms | 57 / 18 / 1 |
| Decisions | 5,942 APPROVE, 4 REVIEW, 54 BLOCK |
| Latency p50 / p95 / p99 | 11.1 / 15.0 / 19.5 ms |
| Throughput | about 80 txn/s, single-threaded, in-process |
| Business cost | $3,203 vs $8,854 with no model (63.8% saving) |

Because the stream is a sample with fraud over-represented (about 1.3% vs 0.13% in production), its false-alarm count and costs are not directly comparable to the full-test numbers above.

## Decisions and mistakes worth talking about

1. **Chronological split, not random.** Random splits leak future behaviour and inflate fraud metrics.
2. **Dropped the `Hour` feature.** The data spans only 48 hours, so no real daily cycle can be learned, and the feature produced fake "drift" because train and test cover different clock hours. Removing it left test PR-AUC essentially unchanged (LightGBM, 3-seed mean: 0.797 to 0.793).
3. **Caught a LightGBM failure.** Early stopping on average precision halted at iteration 1 (test PR-AUC 0.52), because that metric is noisy with few validation frauds. Stronger regularisation fixed it (to 0.79).
4. **Checked statistical significance** with bootstrap confidence intervals instead of picking a "winner" from a 0.01 PR-AUC gap.
5. **Reported a null result.** Cost-based threshold tuning did not beat the default on this test set, and I say so.

## Run it

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# get data/creditcard.csv from Kaggle (link above), then:
python -m src.train                          # about 3 minutes on a laptop, writes models/ and reports/
python -m pytest -q tests                    # 7 tests
uvicorn api.main:app --reload                # API + docs at http://localhost:8000/docs
python -m src.simulate_stream                # real-time replay
python -m src.simulate_stream --inject-drift # drift scenario
```

Docker:

```bash
docker build -t fraud-api .
docker run -p 8000:8000 fraud-api
```

Example request and response (values vary slightly between training runs):

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @sample_fraud_txn.json
```
```json
{
  "transaction_id": "demo_fraud_001",
  "fraud_probability": 0.9998,
  "risk_score": 100.0,
  "decision": "BLOCK",
  "reasons": [{"feature": "V14", "value": -7.036, "shap": 5.546, "effect": "raises_risk"}],
  "latency_ms": 24.05
}
```

`risk_score` maps the model probability to 0-100 so that **50 equals the cost-optimal threshold (0.25 in the current model)**. Score >= 50 is REVIEW, >= 85 is BLOCK.

## Deployment

The API ships as a Docker image. It can be deployed to any container host; on Render's free web service (512 MB RAM, spins down after 15 idle minutes) use the Docker runtime, set the health check path to `/health`, and the container reads the platform's `PORT` variable. Pin library versions to the ones used for training (the model file is version-sensitive), and retrain with `python -m src.train` if library versions change.

## Limitations and next steps

- **Small sample:** 48 hours and 492 frauds, so metrics have wide confidence intervals and many differences between models are not significant.
- **Anonymised features:** PCA components prevent domain feature engineering (transaction velocity, merchant, geography, device), which is where most real-world gains come from.
- **Assumed costs:** the cost parameters are assumptions, not company data.
- **Label delay:** real fraud labels arrive days later, which is why monitoring leans on label-free signals such as score PSI.
- **Next:** probability calibration, scheduled retraining with champion/challenger comparison, a feature store for velocity features, Prometheus metrics, and Kafka-based streaming.

## Project structure

```
api/main.py             FastAPI service              src/train.py             full training pipeline
src/scoring.py          scoring + drift buffer       src/cost.py              business cost + thresholds
src/explain.py          SHAP reason codes            src/drift.py             PSI / KS drift tests
src/simulate_stream.py  real-time replay             tests/test_core.py       unit and API tests
models/                 model, metadata, reference   reports/                 tables, figures, logs
```