"""Replay the held-out TEST period as a live transaction stream through the API.

  python -m src.simulate_stream                    # clean replay
  python -m src.simulate_stream --inject-drift     # new fraud pattern appears in 2nd half -> watch drift alert
"""
import argparse, json, time
import numpy as np, pandas as pd
from fastapi.testclient import TestClient

from .config import REPORT_DIR
from .data import load_data, time_split
from .features import RAW_COLS
from .cost import total_cost, no_model_cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000, help="transactions to replay (taken in time order from test)")
    ap.add_argument("--inject-drift", action="store_true")
    ap.add_argument("--check-every", type=int, default=1000)
    a = ap.parse_args()

    from api.main import app
    with TestClient(app) as client:            # triggers startup -> loads model
        info = client.get("/model-info").json()
        print(f"Model: {info['model']} | threshold={info['decision_threshold']:.2f} | "
              f"costs={info['cost_assumptions_usd']}\n")
        _, _, te = time_split(load_data())
        # keep ALL frauds from the window so the demo is meaningful, plus a time-ordered sample of legit txns
        fr = te[te.Class == 1]
        legit = te[te.Class == 0].sample(max(a.n - len(fr), 0), random_state=1)
        stream = pd.concat([fr, legit]).sort_values("Time").reset_index(drop=True)
        half = len(stream) // 2
        if a.inject_drift:
            print(f">>> Injecting a drifted fraud pattern from txn #{half} onward (V14-2, V4+1.5, Amount x3)\n")
            stream.loc[half:, "V14"] -= 2.0; stream.loc[half:, "V4"] += 1.5; stream.loc[half:, "Amount"] *= 3

        lat, recs = [], []
        t_start = time.perf_counter()
        for i, row in stream.iterrows():
            payload = {c: float(row[c]) for c in RAW_COLS}; payload["transaction_id"] = f"txn_{i}"
            t = time.perf_counter(); r = client.post("/predict", json=payload).json()
            lat.append((time.perf_counter() - t) * 1000)
            recs.append({"decision": r["decision"], "score": r["risk_score"], "y": int(row.Class), "amt": row.Amount})
            if (i + 1) % a.check_every == 0:
                w = pd.DataFrame(recs[-a.check_every:]); d = client.get("/drift").json()
                print(f"[{i+1:>5}] alert-rate={(w.decision != 'APPROVE').mean():.2%}  "
                      f"p95 latency={np.percentile(lat[-a.check_every:], 95):.1f}ms  "
                      f"drift={d['status']} (score PSI={d.get('score_psi','-')})")
        total = time.perf_counter() - t_start

        df = pd.DataFrame(recs); flag = (df.decision != "APPROVE").values
        cost = total_cost(df.y.values, flag, df.amt.values)["total"]; base = no_model_cost(df.y.values, df.amt.values)
        tp, fp = int((flag & (df.y == 1)).sum()), int((flag & (df.y == 0)).sum())
        fn = int((~flag & (df.y == 1)).sum())
        print("\n" + "=" * 60 + "\nSIMULATION SUMMARY\n" + "=" * 60)
        print(f"Transactions scored : {len(df):,}  ({len(df)/total:.0f} txn/s single-threaded, in-process)")
        print(f"Latency  p50/p95/p99: {np.percentile(lat,50):.1f} / {np.percentile(lat,95):.1f} / {np.percentile(lat,99):.1f} ms")
        print(f"Decisions           : {df.decision.value_counts().to_dict()}")
        print(f"Fraud caught / missed / false alarms: {tp} / {fn} / {fp}")
        print(f"Business cost       : ${cost:,.0f} vs ${base:,.0f} with no model  (saves {(1-cost/base)*100:.1f}%)")
        final = client.get("/drift").json(); print(f"Final drift status  : {final['status']}  -> {final.get('recommended_action','')}")
        out = REPORT_DIR / ("simulation_drift.json" if a.inject_drift else "simulation_clean.json")
        json.dump({"n": len(df), "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                   "p99_ms": float(np.percentile(lat, 99)), "tp": tp, "fn": fn, "fp": fp, "cost": cost,
                   "no_model_cost": base, "final_drift": final}, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
