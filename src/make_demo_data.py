"""Create data/demo_stream.csv - a small (~2 MB) committable sample of the TEST period for the Streamlit demo.

Keeps ALL test frauds + 3,000 random legit transactions, and adds a `weight` column
(1 for fraud, N_legit/3000 for legit) so the app can restore the real fraud rate when computing costs/drift.

    python -m src.make_demo_data
"""
from .config import ROOT
from .data import load_data, time_split
import pandas as pd

N_LEGIT = 3000

_, _, te = time_split(load_data())
fraud, legit_all = te[te.Class == 1], te[te.Class == 0]
legit = legit_all.sample(N_LEGIT, random_state=1)
demo = pd.concat([fraud.assign(weight=1.0), legit.assign(weight=len(legit_all) / N_LEGIT)])
demo = demo.sort_values("Time").reset_index(drop=True).round(6)
out = ROOT / "data" / "demo_stream.csv"
demo.to_csv(out, index=False)
print(f"Wrote {out} | rows={len(demo)} frauds={int(demo.Class.sum())} legit_weight={len(legit_all)/N_LEGIT:.2f} "
      f"size={out.stat().st_size/1e6:.1f} MB")