"""Headline model (config C: household + cluster means, logistic) across independent sets of CV seeds.

The repeated-CV headline depends on which random cluster partitions are drawn. This script reruns the same
evaluation for seed sets 100-104, 200-204 and 300-304 and reports each set and the pooled mean over all 15 repeats.
Resumable: each seed set is cached, so every call can be short.   python -m src.multi_seed
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np

from src import data as D
from src.pooled import HOUSEHOLD
from src.repeated import repeated_cv

OUT = Path("reports/multi_seed_headline.json")
SETS = (100, 200, 300)


def main(budget=150.0):
    warnings.filterwarnings("ignore")
    r = D.load_mis2023(); d = r["data"]; hh = [c for c in r["feature_columns"] if c in HOUSEHOLD]
    res = json.loads(OUT.read_text()) if OUT.exists() else {"model": "logistic, household + cluster means (config C)", "sets": {}}
    t0 = time.time()
    for s0 in SETS:
        key = f"{s0}-{s0 + 4}"
        if key in res["sets"]:
            continue
        if time.time() - t0 > budget - 120:
            print("budget reached; rerun to continue"); break
        v = repeated_cv("logistic", d, feats=hh, cluster_means=True, seed0=s0)
        res["sets"][key] = {m: v[m] for m in ("pr_auc", "roc_auc", "lift_top20", "top20_recall")} | {"runs_pr_auc": [x["pr_auc"] for x in v["runs"]]}
        OUT.write_text(json.dumps(res, indent=2)); print(key, round(v["pr_auc"]["mean"], 4), round(v["pr_auc"]["sd"], 4), flush=True)
    if len(res["sets"]) == len(SETS):
        allr = np.concatenate([s["runs_pr_auc"] for s in res["sets"].values()])
        res["pooled_15_repeats"] = {"pr_auc_mean": float(allr.mean()), "pr_auc_sd": float(allr.std(ddof=1)), "baseline_pr_auc": float(d.y.mean()),
                                    "times_baseline": float(allr.mean() / d.y.mean()), "n_repeats": int(len(allr))}
        OUT.write_text(json.dumps(res, indent=2)); print(json.dumps(res["pooled_15_repeats"]))


if __name__ == "__main__":
    main()
