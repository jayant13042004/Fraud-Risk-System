"""End-to-end training + evaluation pipeline.

Run:  python -m src.train
Produces: models/*, reports/metrics.json, reports/figures/*.png
"""
import json, time, warnings
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from .config import *
from .data import load_data, time_split
from .features import build_features, FEATURES
from .cost import (total_cost, no_model_cost, cost_curve, optimal_threshold, f1_threshold, risk_score)
from .metrics import evaluate
from .drift import drift_report, psi
from .explain import make_explainer, shap_values

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": .3})



def bootstrap_pr_auc(y, p, n=300, seed=SEED):
    """95% CI for PR-AUC. With ~75 test frauds, model gaps of 0.01 are statistically meaningless."""
    from sklearn.metrics import average_precision_score
    rng = np.random.default_rng(seed); idx = np.arange(len(y)); out = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].sum() > 0: out.append(average_precision_score(y[b], p[b]))
    return np.percentile(out, [2.5, 97.5])


def single_row_latency_ms(model, X, reps=200):
    """Online scoring scores ONE transaction at a time, so measure that (not batch speed)."""
    row = X.iloc[[0]]; model.predict_proba(row); t = time.perf_counter()
    for _ in range(reps): model.predict_proba(row)
    return (time.perf_counter() - t) / reps * 1000


def oof_predictions(model, X, y, n_splits=5):
    """Expanding-window time-series CV out-of-fold scores. Gives ~5x more frauds than the 57-fraud
    validation set for choosing a business threshold -> far more stable."""
    from sklearn.base import clone
    from sklearn.model_selection import TimeSeriesSplit
    p = np.full(len(y), np.nan)
    for tr_i, te_i in TimeSeriesSplit(n_splits=n_splits).split(X):
        m = clone(model)
        if hasattr(model, "best_iteration_") and model.best_iteration_:      # LightGBM
            m.set_params(n_estimators=int(model.best_iteration_))
        elif hasattr(model, "best_iteration") and getattr(model, "best_iteration", None) is not None:  # XGBoost
            m.set_params(n_estimators=int(model.best_iteration) + 1, early_stopping_rounds=None)
        m.fit(X.iloc[tr_i], y[tr_i])
        p[te_i] = m.predict_proba(X.iloc[te_i])[:, 1]
    ok = ~np.isnan(p)
    return ok, p


def banner(s): print(f"\n{'='*70}\n{s}\n{'='*70}")


def main():
    t0 = time.time()
    df = load_data()
    tr, va, te = time_split(df)
    Xtr, Xva, Xte = (build_features(d) for d in (tr, va, te))
    ytr, yva, yte = tr.Class.values, va.Class.values, te.Class.values
    amt_va, amt_te = va.Amount.values, te.Amount.values

    banner("1. DATA")
    print(f"total={len(df):,}  fraud={df.Class.sum()} ({df.Class.mean():.3%})")
    for n, y in (("train", ytr), ("val", yva), ("test", yte)):
        print(f"{n:5s}: {len(y):>7,} rows | fraud={y.sum():>3} ({y.mean():.3%})")
    neg, pos = (ytr == 0).sum(), (ytr == 1).sum()
    spw_full, spw_sqrt = neg / pos, float(np.sqrt(neg / pos))
    print(f"imbalance ratio {spw_full:.0f}:1  -> scale_pos_weight full={spw_full:.0f}, sqrt={spw_sqrt:.1f}")

    # ------------------------------------------------------------------ models
    def xgb(spw, **kw):
        return XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=5, subsample=0.8,
                             colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="aucpr",
                             early_stopping_rounds=40, tree_method="hist", random_state=SEED,
                             n_jobs=1, **kw)

    models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000, C=0.1)),
        "RandomForest": RandomForestClassifier(
            n_estimators=120, max_depth=12, min_samples_leaf=3, max_samples=0.5,
            class_weight="balanced_subsample", n_jobs=1, random_state=SEED),
        "XGBoost": xgb(spw_sqrt),
        "LightGBM": LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=15, min_child_samples=50,
                                   reg_lambda=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                   scale_pos_weight=spw_sqrt, random_state=SEED, n_jobs=1, verbose=-1),
    }

    banner("2. MODEL COMPARISON  (threshold chosen on VALIDATION, scored on held-out TEST)")
    fitted, probs, rows = {}, {}, []
    for name, m in models.items():
        s = time.time()
        if name == "XGBoost":
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        elif name == "LightGBM":
            import lightgbm as lgb
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(40, verbose=False)])
        else:
            m.fit(Xtr, ytr)
        pva, pte = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
        thr, _ = optimal_threshold(yva, pva, amt_va)
        ev_te = evaluate(yte, pte, thr)
        ev_va = evaluate(yva, pva, thr)
        c = total_cost(yte, pte >= thr, amt_te)["total"]
        lo, hi = bootstrap_pr_auc(yte, pte)
        lat = single_row_latency_ms(m, Xte)
        fitted[name], probs[name] = m, {"val": pva, "test": pte}
        rows.append({"model": name, "val_pr_auc": ev_va["pr_auc"], "test_pr_auc": ev_te["pr_auc"],
                     "pr_auc_ci95": f"[{lo:.2f}, {hi:.2f}]", "latency_ms": lat,
                     "test_roc_auc": ev_te["roc_auc"], "cost_opt_thr": thr,
                     "test_precision": ev_te["precision"], "test_recall": ev_te["recall"],
                     "test_f1": ev_te["f1"], "test_cost_usd": c, "fit_sec": time.time() - s})
        print(f"{name:20s} PR-AUC(test)={ev_te['pr_auc']:.3f}  P={ev_te['precision']:.2f} "
              f"R={ev_te['recall']:.2f}  cost=${c:,.0f}  CI[{lo:.2f},{hi:.2f}] {lat:.1f}ms/row")
    comp = pd.DataFrame(rows).round(4)
    base_cost = no_model_cost(yte, amt_te)
    comp["savings_vs_no_model_pct"] = ((1 - comp.test_cost_usd / base_cost) * 100).round(1)
    comp.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    print(f"\nNo-model baseline cost on test: ${base_cost:,.0f}")

    # PR curves (test)
    fig, ax = plt.subplots(figsize=(7, 5))
    for n in fitted:
        pr, rc, _ = precision_recall_curve(yte, probs[n]["test"])
        ax.plot(rc, pr, label=f"{n} (PR-AUC={comp.set_index('model').loc[n,'test_pr_auc']:.3f})")
    ax.axhline(yte.mean(), ls="--", c="gray", label=f"Random ({yte.mean():.4f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test set)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "01_pr_curves.png"); plt.close(fig)

    # ------------------------------------------------- cost-sensitive learning
    banner("3. COST-SENSITIVE LEARNING (XGBoost class weighting)")
    cs_rows = []
    for label, spw in (("no weighting (1)", 1.0), (f"sqrt weighting ({spw_sqrt:.0f})", spw_sqrt),
                       (f"full weighting ({spw_full:.0f})", spw_full)):
        m = xgb(spw); m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        pva, pte = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
        thr, _ = optimal_threshold(yva, pva, amt_va)
        ev = evaluate(yte, pte, thr)
        cs_rows.append({"setting": label, "test_pr_auc": ev["pr_auc"], "thr": thr,
                        "recall": ev["recall"], "precision": ev["precision"],
                        "test_cost_usd": total_cost(yte, pte >= thr, amt_te)["total"]})
    cs = pd.DataFrame(cs_rows).round(4); cs.to_csv(REPORT_DIR / "cost_sensitive_xgb.csv", index=False)
    print(cs.to_string(index=False))

    # -------------------------------------------------------- pick best model
    # Selection: best validation PR-AUC. NOTE the bootstrap CIs overlap heavily -> differences are small;
    # the winner here is also fast and natively SHAP-compatible, which matters for serving.
    best = comp.sort_values("val_pr_auc", ascending=False).iloc[0]["model"]
    banner(f"4. THRESHOLD OPTIMISATION  (selected model: {best})")
    model = fitted[best]
    pva, pte = probs[best]["val"], probs[best]["test"]
    Xtv, ytv = pd.concat([Xtr, Xva]), np.concatenate([ytr, yva])
    amt_tv = np.concatenate([tr.Amount.values, amt_va])
    ok, p_oof = oof_predictions(model, Xtv, ytv)
    y_o, p_o, a_o = ytv[ok], p_oof[ok], amt_tv[ok]
    print(f"Threshold-tuning set: {ok.sum():,} out-of-fold rows with {int(y_o.sum())} frauds (vs {int(yva.sum())} in plain val)")
    thr_val, _ = optimal_threshold(yva, pva, amt_va)
    thr_f1 = f1_threshold(y_o, p_o)
    thr_cost, _ = optimal_threshold(y_o, p_o, a_o)
    strategies = {"default 0.50": 0.5, "max-F1 (OOF)": thr_f1, "min-cost (val only)": thr_val,
                  "min-cost (time-CV OOF)": thr_cost}
    srows = []
    for k, t in strategies.items():
        ev = evaluate(yte, pte, t); cst = total_cost(yte, pte >= t, amt_te)
        srows.append({"strategy": k, "threshold": round(t, 3), "precision": round(ev["precision"], 3),
                      "recall": round(ev["recall"], 3), "flagged": ev["tp"] + ev["fp"], "missed_fraud": ev["fn"],
                      "false_alarms": ev["fp"], "total_cost_usd": round(cst["total"], 0),
                      "savings_vs_no_model_pct": round((1 - cst["total"] / base_cost) * 100, 1)})
    strat = pd.DataFrame(srows); strat.to_csv(REPORT_DIR / "threshold_strategies.csv", index=False)
    print(strat.to_string(index=False))

    g, c_te = cost_curve(yte, pte, amt_te); g, c_va = cost_curve(y_o, p_o, a_o)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(g, c_va / c_va.max(), label="tuning cost (time-CV OOF, normalised)"); ax.plot(g, c_te / c_te.max(), label="test cost (normalised)")
    ax.axvline(thr_cost, c="green", ls="--", label=f"cost-optimal thr={thr_cost:.2f}")
    ax.axvline(0.5, c="gray", ls=":", label="default 0.5")
    ax.set(xlabel="Decision threshold", ylabel="Total business cost (relative)",
           title=f"Cost vs threshold - {best}"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG_DIR / "02_cost_curve.png"); plt.close(fig)

    # Sensitivity: how does the optimal threshold move if business costs change?
    sens = []
    for cb in (0, 15, 50):
        for fpc in (2, 10, 50, 200):    # total cost of a false alarm (review + friction)
            t, _ = optimal_threshold(y_o, p_o, a_o, chargeback=cb, review=fpc / 2, friction=fpc / 2)
            ev = evaluate(yte, pte, t)
            sens.append({"chargeback_fee": cb, "false_alarm_cost": fpc, "opt_threshold": t,
                         "test_recall": round(ev["recall"], 3), "test_precision": round(ev["precision"], 3)})
    sens = pd.DataFrame(sens); sens.to_csv(REPORT_DIR / "threshold_sensitivity.csv", index=False)
    piv = sens.pivot(index="chargeback_fee", columns="false_alarm_cost", values="opt_threshold")
    fig, ax = plt.subplots(figsize=(6, 3.5)); im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns); ax.set_yticks(range(piv.shape[0]), piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]): ax.text(j, i, f"{piv.values[i,j]:.2f}", ha="center", va="center", c="w")
    ax.grid(False); ax.set(xlabel="Cost of a false alarm (USD)", ylabel="Chargeback fee (USD)",
                           title="Optimal threshold vs business costs"); fig.colorbar(im)
    fig.tight_layout(); fig.savefig(FIG_DIR / "03_threshold_sensitivity.png"); plt.close(fig)

    # ------------------------------------------------------------------ SHAP
    banner("5. SHAP EXPLAINABILITY")
    expl = make_explainer(model)
    samp = Xte.sample(2000, random_state=SEED)
    sv = shap_values(expl, samp)
    plt.figure(); shap.summary_plot(sv, samp, show=False, max_display=15)
    plt.title("SHAP summary (test sample)"); plt.tight_layout()
    plt.savefig(FIG_DIR / "04_shap_summary.png", bbox_inches="tight"); plt.close()
    plt.figure(); shap.summary_plot(sv, samp, plot_type="bar", show=False, max_display=15)
    plt.tight_layout(); plt.savefig(FIG_DIR / "05_shap_importance.png", bbox_inches="tight"); plt.close()
    caught = np.where((yte == 1) & (pte >= thr_cost))[0]
    if len(caught):
        i = caught[int(np.argmax(pte[caught]))]
        ev = expl.expected_value
        base = float(np.atleast_1d(ev)[-1])
        one = shap.Explanation(values=shap_values(expl, Xte.iloc[[i]])[0], base_values=base,
                               data=Xte.iloc[i].values, feature_names=FEATURES)
        plt.figure(); shap.plots.waterfall(one, max_display=10, show=False)
        plt.tight_layout(); plt.savefig(FIG_DIR / "06_shap_waterfall_fraud.png", bbox_inches="tight"); plt.close()
    mean_abs = pd.Series(np.abs(sv).mean(0), index=FEATURES).sort_values(ascending=False)
    print("Top-8 features by mean |SHAP|:\n", mean_abs.head(8).round(3).to_string())

    # ----------------------------------------------------------------- DRIFT
    banner("6. DATA DRIFT  (train reference vs test window)")
    dr = drift_report(Xtr, Xte); dr.to_csv(REPORT_DIR / "drift_train_vs_test.csv", index=False)
    print(dr.head(8).round(3).to_string(index=False))
    score_psi = psi(probs[best]["val"], pte)
    print(f"Prediction-score PSI (val -> test): {score_psi:.3f}")
    top = dr.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top.feature, top.psi, color=["crimson" if v > .25 else "orange" if v > .1 else "steelblue" for v in top.psi])
    ax.axvline(.1, ls="--", c="orange"); ax.axvline(.25, ls="--", c="crimson")
    ax.set(xlabel="PSI", title="Top drifting features: train vs test"); fig.tight_layout()
    fig.savefig(FIG_DIR / "07_drift_psi.png"); plt.close(fig)

    # Injected drift demo: simulate a new fraud pattern (amount inflation + shifted V14/V4)
    Xdrift = Xte.copy()
    Xdrift["Amount_log"] += 1.0; Xdrift["V14"] -= 2.0; Xdrift["V4"] += 1.5
    dr2 = drift_report(Xtr, Xdrift)
    print("\nInjected drift -> features flagged MAJOR:", dr2[dr2.status == "MAJOR"].feature.tolist())
    p_drift = model.predict_proba(Xdrift)[:, 1]
    print(f"Score PSI under injected drift: {psi(pva, p_drift):.3f} | alert rate "
          f"{(pte >= thr_cost).mean():.2%} -> {(p_drift >= thr_cost).mean():.2%} (a sudden jump in flag-rate = drift symptom)")

    # Rolling performance on test (label-delay-aware: this is how you'd watch concept drift)
    te_ = te.reset_index(drop=True).copy(); te_["p"] = pte
    te_["win"] = pd.qcut(te_.Time, 4, labels=False)
    roll = []
    for w, g in te_.groupby("win"):
        if g.Class.sum() > 0:
            ev = evaluate(g.Class.values, g.p.values, thr_cost)
            roll.append({"window": int(w), "n": len(g), "frauds": int(g.Class.sum()),
                         "pr_auc": round(ev["pr_auc"], 3), "recall": round(ev["recall"], 3),
                         "precision": round(ev["precision"], 3)})
    roll = pd.DataFrame(roll); roll.to_csv(REPORT_DIR / "rolling_performance.csv", index=False)
    print("\nRolling performance across test windows:\n", roll.to_string(index=False))

    # -------------------------------------------------------------- save all
    banner("7. SAVING ARTIFACTS")
    ev_final = evaluate(yte, pte, thr_cost); cost_final = total_cost(yte, pte >= thr_cost, amt_te)
    meta = {"model_name": best, "features": FEATURES, "threshold": thr_cost, "threshold_f1": thr_f1,
            "review_score": REVIEW_SCORE, "block_score": BLOCK_SCORE,
            "cost_assumptions": {"chargeback_fee": CHARGEBACK_FEE, "review_cost": REVIEW_COST,
                                 "fp_friction_cost": FP_FRICTION_COST},
            "test_metrics": ev_final, "test_cost": cost_final, "no_model_cost": base_cost,
            "savings_pct": round((1 - cost_final["total"] / base_cost) * 100, 1),
            "score_psi_val_to_test": score_psi, "train_rows": len(tr), "trained_at": time.strftime("%Y-%m-%d %H:%M")}
    joblib.dump(model, MODEL_DIR / "model.joblib")
    json.dump(meta, open(MODEL_DIR / "meta.json", "w"), indent=2)
    Xtr.sample(5000, random_state=SEED).to_parquet(MODEL_DIR / "reference_sample.parquet")
    pd.Series(pva).sample(5000, random_state=SEED, replace=True).to_frame("p").to_parquet(MODEL_DIR / "reference_scores.parquet")
    json.dump({"comparison": comp.to_dict("records"), "cost_sensitive": cs.to_dict("records"),
               "thresholds": strat.to_dict("records"), "final": meta}, open(REPORT_DIR / "metrics.json", "w"), indent=2)
    print(f"model={best} thr={thr_cost:.2f} | test PR-AUC={ev_final['pr_auc']:.3f} "
          f"recall={ev_final['recall']:.2f} precision={ev_final['precision']:.2f}")
    print(f"cost with model ${cost_final['total']:,.0f} vs no model ${base_cost:,.0f}  "
          f"=> saves {meta['savings_pct']}%\nTotal time {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
