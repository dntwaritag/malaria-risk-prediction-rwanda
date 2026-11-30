"""Calibration, operating points, subgroup error slices and stress tests for the headline model.

Model: class-weighted L2 logistic regression on household features + cluster means (config C of
``src/repeated.py``). Everything is out-of-fold: each person is scored by a model that never saw their cluster
(StratifiedGroupKFold by cluster). Perturbations (stress tests) are applied to the held-out fold only, after the
pipeline has been fitted on clean training data, so they measure robustness at inference time.

Usage (resumable; each call stops after the time budget in seconds, default 150):
    python -m src.robustness run [budget_seconds]     # fill the cache of out-of-fold scores
    python -m src.robustness analyze                   # write reports/robustness.json and figures/fig6_*.png
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from src import data as D
from src.pipeline_builder import build_model_pipeline
from src.pooled import HOUSEHOLD, MEAN_COLS, add_cluster_means

CACHE = Path("reports/_robust_cache")
FOLDS = 5
CLEAN_SEEDS = [100, 101, 102, 103, 104]
STRESS_SEEDS = [100, 101, 102]
CONT = ["hv105", "hv271", "hv040"]
NET_COLS = ["hml1", "hml4", "hml10", "hml12", "cm_hml1"]
SCENARIOS = {  # name -> description
    "clean": "No perturbation",
    "miss10": "10% of held-out feature values set to missing",
    "miss30": "30% of held-out feature values set to missing",
    "miss50": "50% of held-out feature values set to missing",
    "noise05": "Gaussian noise (0.5 sd) on continuous features, held-out fold",
    "noise10": "Gaussian noise (1.0 sd) on continuous features, held-out fold",
    "no_context": "Cluster-mean context features removed at inference",
    "no_nets": "Net ownership and use features removed at inference",
}
PROVINCE = {1: "Kigali", 2: "South", 3: "West", 4: "North", 5: "East"}


def _setup():
    r = D.load_mis2023()
    d = r["data"]
    hh = [c for c in r["feature_columns"] if c in HOUSEHOLD]
    X = add_cluster_means(d[["cluster", "y", "weight"] + hh].copy(), "cluster")
    use = hh + [f"cm_{c}" for c in MEAN_COLS if c in X]
    return d, X, use


def _perturb(name, V, rng, sd):
    V = V.copy().astype(float)
    if name.startswith("miss"):
        p = int(name[4:]) / 100
        V = V.mask(rng.random(V.shape) < p)
    elif name.startswith("noise"):
        s = {"noise05": 0.5, "noise10": 1.0}[name]
        for c in CONT:
            if c in V:
                V[c] = V[c] + rng.normal(0, s * sd[c], len(V))
    elif name == "no_context":
        for c in V.columns:
            if c.startswith("cm_"):
                V[c] = np.nan
    elif name == "no_nets":
        for c in NET_COLS:
            if c in V:
                V[c] = np.nan
    return V


def oof_scores(X, use, seed, scenario="clean"):
    y, g = X.y.values, X.cluster.values
    sd = X[use].std()
    rng = np.random.default_rng(seed)
    oof = np.zeros(len(X))
    for tr, va in StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=seed).split(X, y, g):
        t = X.iloc[tr]
        pipe = build_model_pipeline("logistic", t[use], use)
        prep = pipe[:-1].fit(t[use], t.y.values)           # every statistic is learned on training clusters only
        pipe[-1].fit(prep.transform(t[use]), t.y.values)
        V = X.iloc[va][use]
        if scenario != "clean":
            V = _perturb(scenario, V, rng, sd)
        oof[va] = pipe[-1].predict_proba(prep.transform(V))[:, 1]
    return oof


def run(budget=150.0):
    warnings.filterwarnings("ignore")
    CACHE.mkdir(parents=True, exist_ok=True)
    d, X, use = _setup()
    t0, done = time.time(), 0
    jobs = [("clean", s) for s in CLEAN_SEEDS] + [(n, s) for n in SCENARIOS if n != "clean" for s in STRESS_SEEDS]
    for name, seed in jobs:
        f = CACHE / f"{name}_{seed}.npy"
        if f.exists():
            continue
        if time.time() - t0 > budget:
            print("budget reached; rerun to continue", flush=True)
            break
        np.save(f, oof_scores(X, use, seed, name)); done += 1
        print("saved", f.name, round(time.time() - t0, 1), flush=True)
    left = [j for j in jobs if not (CACHE / f"{j[0]}_{j[1]}.npy").exists()]
    print(f"new={done} remaining={len(left)}")


# ---------------------------------------------------------------- analysis
def _wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))


def _metrics(y, s, k=200):
    order = np.argsort(-s)
    top20 = s >= np.quantile(s, 0.8)
    return {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
            "lift_top20": y[top20].mean() / y.mean(), "recall_top20": y[top20].sum() / y.sum(),
            "p_at_200": y[order[:k]].mean()}


def analyze():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d, X, use = _setup()
    y, g = X.y.values, X.cluster.values
    prev = float(y.mean())
    S = {n: [np.load(CACHE / f"{n}_{s}.npy") for s in (CLEAN_SEEDS if n == "clean" else STRESS_SEEDS)] for n in SCENARIOS}
    s_mean = np.mean(S["clean"], axis=0)
    out = {"n": int(len(y)), "positives": int(y.sum()), "baseline_pr_auc": prev,
           "scores": "mean of 5 out-of-fold score vectors (seeds 100-104); each person is always scored by a model that did not see their cluster"}

    # per-repeat summary
    per = [_metrics(y, s) for s in S["clean"]]
    out["per_repeat"] = {k: {"mean": float(np.mean([p[k] for p in per])), "sd": float(np.std([p[k] for p in per], ddof=1))} for k in per[0]}

    # cluster bootstrap confidence intervals
    rng = np.random.default_rng(0)
    uc = np.unique(g)
    idx_by = {c: np.where(g == c)[0] for c in uc}
    B = []
    for _ in range(400):
        pick = rng.choice(uc, len(uc), replace=True)
        ii = np.concatenate([idx_by[c] for c in pick])
        if y[ii].sum() < 5:
            continue
        B.append(_metrics(y[ii], s_mean[ii]))
    point = _metrics(y, s_mean)
    out["cluster_bootstrap_ci95"] = {k: {"point": float(point[k]), "lo": float(np.percentile([b[k] for b in B], 2.5)),
                                         "hi": float(np.percentile([b[k] for b in B], 97.5))} for k in point}
    out["cluster_bootstrap_ci95"]["n_resamples"] = len(B)

    # cross-fitted Platt calibration (calibrator is fitted on other clusters only)
    z = np.log(np.clip(s_mean, 1e-6, 1 - 1e-6) / (1 - np.clip(s_mean, 1e-6, 1 - 1e-6)))
    cal = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=5).split(z, y, g):
        cal[va] = LogisticRegression(C=1e6, max_iter=1000).fit(z[tr, None], y[tr]).predict_proba(z[va, None])[:, 1]
    brier, brier_ref = float(np.mean((cal - y) ** 2)), float(np.mean((prev - y) ** 2))
    raw_brier = float(np.mean((s_mean - y) ** 2))
    q = np.quantile(cal, np.linspace(0, 1, 11)); q[-1] += 1e-12
    bins = []
    for lo, hi in zip(q[:-1], q[1:]):
        m = (cal >= lo) & (cal < hi)
        if m.sum() == 0:
            continue
        ci = _wilson(int(y[m].sum()), int(m.sum()))
        bins.append({"n": int(m.sum()), "mean_pred": float(cal[m].mean()), "obs_rate": float(y[m].mean()), "ci_lo": ci[0], "ci_hi": ci[1]})
    ece = float(sum(b["n"] * abs(b["mean_pred"] - b["obs_rate"]) for b in bins) / len(y))
    out["calibration"] = {"method": "Platt scaling on logit(score), cross-fitted over clusters", "brier_calibrated": brier,
                          "brier_constant_prevalence": brier_ref, "brier_skill": 1 - brier / brier_ref,
                          "brier_raw_scores": raw_brier, "ece": ece, "bins": bins,
                          "note": "Raw scores come from a class-weighted model and are NOT probabilities (raw Brier is far worse); calibrated values are for ranking-to-risk mapping on this survey only."}

    # operating points (top-share of people) and P@k
    ops = []
    order = np.argsort(-s_mean)
    for share in (0.05, 0.10, 0.20, 0.30, 0.50):
        k = int(round(share * len(y))); sel = order[:k]
        ops.append({"top_share": share, "n_flagged": k, "precision": float(y[sel].mean()), "recall": float(y[sel].sum() / y.sum()),
                    "lift": float(y[sel].mean() / prev), "ppv_ci": _wilson(int(y[sel].sum()), k)})
    out["operating_points"] = ops
    out["p_at_k"] = {str(k): float(y[order[:k]].mean()) for k in (50, 100, 200, 500, 1000)}
    cm = pd.DataFrame({"c": g, "y": y, "s": s_mean}).groupby("c").agg(n=("y", "size"), pos=("y", "sum"), s=("s", "mean"))
    top = cm.sort_values("s", ascending=False).head(int(round(0.2 * len(cm))))
    out["cluster_ranking"] = {"clusters": int(len(cm)), "top20pct_clusters": int(len(top)), "share_of_positives_in_top20pct_clusters": float(top.pos.sum() / cm.pos.sum())}

    # subgroup slices
    thr = np.quantile(s_mean, 0.8)
    meta = d[["hv024", "hv025", "hv105", "hv270"]].reset_index(drop=True)
    groups = {"province": meta.hv024.map(PROVINCE), "residence": meta.hv025.map({1: "Urban", 2: "Rural"}),
              "age": pd.cut(meta.hv105, [-1, 4, 14, 29, 49, 120], labels=["0-4", "5-14", "15-29", "30-49", "50+"]),
              "wealth_quintile": meta.hv270.map({1: "1 poorest", 2: "2", 3: "3", 4: "4", 5: "5 richest"})}
    sub = {}
    for gname, lab in groups.items():
        rows = []
        for v in pd.unique(lab.dropna()):
            m = (lab == v).values
            pos = int(y[m].sum())
            row = {"group": str(v), "n": int(m.sum()), "positives": pos, "prevalence": float(y[m].mean()),
                   "recall_at_top20_threshold": float(y[m & (s_mean >= thr)].sum() / pos) if pos else None,
                   "flagged_share": float((s_mean[m] >= thr).mean())}
            if pos >= 10:
                row["pr_auc"] = float(average_precision_score(y[m], s_mean[m])); row["roc_auc"] = float(roc_auc_score(y[m], s_mean[m]))
                row["pr_auc_lift_vs_group_prevalence"] = row["pr_auc"] / row["prevalence"]
            rows.append(row)
        sub[gname] = sorted(rows, key=lambda r: r["group"])
    out["subgroups"] = sub

    # stress tests
    stress = {}
    base = np.mean([average_precision_score(y, s) for s in S["clean"][:3]])
    for n, desc in SCENARIOS.items():
        v = [average_precision_score(y, s) for s in S[n]]
        r = [roc_auc_score(y, s) for s in S[n]]
        stress[n] = {"description": desc, "pr_auc_mean": float(np.mean(v)), "pr_auc_sd": float(np.std(v, ddof=1)),
                     "roc_auc_mean": float(np.mean(r)), "change_vs_clean_pr_auc": float(np.mean(v) - base), "seeds": STRESS_SEEDS if n != "clean" else CLEAN_SEEDS[:3]}
    out["stress_tests"] = {"clean_reference_pr_auc_seeds_100_102": float(base), "scenarios": stress,
                           "note": "Perturbations hit only the held-out fold; the model is trained on clean data. 'no_context' and 'no_nets' are inference-time ablations, not retrained models."}
    json.dump(out, open("reports/robustness.json", "w"), indent=2, default=float)

    # ---- figures (300 DPI, unique titles)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    Path("figures").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    mp = [b["mean_pred"] for b in bins]; ob = [b["obs_rate"] for b in bins]
    err = [[b["obs_rate"] - b["ci_lo"] for b in bins], [b["ci_hi"] - b["obs_rate"] for b in bins]]
    lim = max(max(mp), max(b["ci_hi"] for b in bins)) * 1.1
    ax.plot([0, lim], [0, lim], "--", color="#9AA7B8", label="Perfect calibration")
    ax.errorbar(mp, ob, yerr=err, fmt="o-", color="#0B2A5C", capsize=3, label="Observed (95% Wilson CI)")
    ax.set_xlabel("Calibrated predicted risk"); ax.set_ylabel("Observed positive rate")
    ax.set_title(f"Reliability diagram (Brier skill {out['calibration']['brier_skill']:.2f}, ECE {ece:.4f})", fontsize=11)
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/fig6_1_reliability_diagram.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    shares = np.linspace(0.01, 1, 100); gain = [y[order[: int(round(s_ * len(y)))]].sum() / y.sum() for s_ in shares]
    ax.plot(shares * 100, np.array(gain) * 100, color="#E9A53C", lw=2.2, label="Model ranking")
    ax.plot([0, 100], [0, 100], "--", color="#9AA7B8", label="Random")
    ax.set_xlabel("% of people flagged (highest score first)"); ax.set_ylabel("% of positives found")
    ax.set_title(f"Cumulative gain: top 20% finds {out['operating_points'][2]['recall']*100:.0f}% of positives", fontsize=11)
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/fig6_2_cumulative_gain.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, key, ttl in ((axes[0], "province", "Recall at the top-20% threshold by province"), (axes[1], "wealth_quintile", "Recall at the top-20% threshold by wealth quintile")):
        rows = sub[key]; ax.bar([r["group"] for r in rows], [(r["recall_at_top20_threshold"] or 0) * 100 for r in rows], color="#1E9A96")
        ax.axhline(out["operating_points"][2]["recall"] * 100, color="#E9A53C", ls="--", label="Overall")
        for i, r in enumerate(rows):
            ax.text(i, (r["recall_at_top20_threshold"] or 0) * 100 + 1.5, f"n+={r['positives']}", ha="center", fontsize=9)
        ax.set_ylabel("% of positives flagged"); ax.set_title(ttl, fontsize=11); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("figures/fig6_3_subgroup_recall.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    names = list(SCENARIOS); vals = [stress[n]["pr_auc_mean"] for n in names]; sds = [stress[n]["pr_auc_sd"] if n != "clean" else 0 for n in names]
    cols = ["#0B2A5C" if n == "clean" else "#1E9A96" for n in names]
    ax.bar(range(len(names)), vals, yerr=sds, color=cols, capsize=3)
    ax.axhline(prev, color="#C8102E", ls="--", label=f"Chance level {prev:.4f}")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(["Clean", "10% missing", "30% missing", "50% missing", "Noise 0.5 sd", "Noise 1.0 sd", "No context", "No nets"], rotation=25, ha="right")
    ax.set_ylabel("PR-AUC"); ax.set_title("Stress tests on the held-out fold (PR-AUC, mean over seeds)", fontsize=11); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig("figures/fig6_4_stress_tests.png", dpi=300); plt.close(fig)
    print(json.dumps({k: out[k] for k in ("per_repeat", "cluster_bootstrap_ci95", "p_at_k", "cluster_ranking")}, indent=1, default=float)[:2500])
    print(json.dumps({"calibration": {k: v for k, v in out["calibration"].items() if k not in ("bins", "note", "method")}, "stress": {n: round(v["pr_auc_mean"], 4) for n, v in stress.items()}}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze()
    else:
        run(float(sys.argv[2]) if len(sys.argv) > 2 else 150.0)
