"""Collect the aggregate research results that the web app displays into one JSON file.

Reads only files that already live in the repository (reports/*.json, the model card and the fitted
model's coefficients). It does not compute new statistics, and it never touches DHS microdata or GPS
files. Run from the repository root after `python -m src.train_final`:

    python scripts/build_research_data.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # the pickled model imports src.*
REPORTS = ROOT / "reports"
OUT = ROOT / "app" / "research.json"


def load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text())


def public_summary(card: dict, audit: dict) -> dict:
    """Public numbers only: survey size and the pooled 15-repeat headline (the honest mean, not the best seed set)."""
    ms = load("multi_seed_headline.json")
    pooled = ms["pooled_15_repeats"]
    sets = list(ms["sets"].values())
    avg = lambda k: sum(s[k]["mean"] for s in sets) / len(sets)
    ca = load("cluster_analysis.json")
    n, pos = card["training_data"]["n"], card["training_data"]["positives"]
    return {"survey": {"period": "2023", "n": n, "positives": pos, "prevalence_pct": round(pos / n * 100, 2),
                       "clusters": ca["clusters"], "clusters_with_positive": ca["clusters_with_positive"]},
            "evaluation": {"pr_auc_mean": pooled["pr_auc_mean"], "pr_auc_sd": pooled["pr_auc_sd"],
                           "baseline_pr_auc": pooled["baseline_pr_auc"], "times_baseline": pooled["times_baseline"],
                           "n_repeats": pooled["n_repeats"], "roc_auc_mean": avg("roc_auc"), "lift_top20": avg("lift_top20")}}


def model_rows(block: dict) -> dict:
    """Keep the metrics the UI plots (mean and sd over the repeated grouped CV)."""
    keep = ("pr_auc", "roc_auc", "lift_top20", "top20_recall")
    out = {}
    for model, v in block.items():
        if isinstance(v, dict) and "pr_auc" in v:
            out[model] = {k: {"mean": v[k]["mean"], "sd": v[k]["sd"]} for k in keep}
            out[model]["epv"] = v.get("epv")
            out[model]["runs_pr_auc"] = [r["pr_auc"] for r in v.get("runs", [])]
    return out


def coefficients(card: dict) -> list[dict]:
    model_path = ROOT / "models" / "malaria_risk_model.joblib"
    if not model_path.exists():
        return []
    pipe = joblib.load(model_path)
    names = list(pipe[:-1].get_feature_names_out())
    coef = pipe[-1].coef_[0]
    rows = [{"feature": n, "coef": round(float(c), 4)} for n, c in zip(names, coef)]
    return sorted(rows, key=lambda r: -abs(r["coef"]))


def main() -> None:
    card = json.loads((ROOT / "models" / "model_card.json").read_text())
    rep = load("repeated_evaluation.json")
    clus = load("cluster_analysis.json")
    diag = load("diagnostic_stats.json")
    audit = load("audit_mis2023.json")
    shift = load("survey_round_shift.json")
    split = load("split_info.json")
    pooled = load("pooled_evaluation.json")
    transfer = load("transfer_2017_to_2023.json")

    data = {
        "source": "Computed from reports/*.json and models/model_card.json. No DHS microdata or coordinates.",
        "survey": {"name": "Rwanda DHS Malaria Indicator Survey 2023", "period": "July to December 2023",
                   "n": card["training_data"]["n"], "positives": card["training_data"]["positives"],
                   "clusters": clus["clusters"], "clusters_with_positive": clus["clusters_with_positive"],
                   "prevalence_pct": round(card["training_data"]["positives"] / card["training_data"]["n"] * 100, 2),
                   "rows_without_valid_test": audit["dropped_rows"]["rows_without_valid_test"],
                   "rows_total": audit["dropped_rows"]["rows_total"], "target": "hml35 (malaria rapid diagnostic test)"},
        "headline": card["evaluation"],
        "summary": public_summary(card, audit),
        "repeated_cv": {"protocol": f"{rep['repeats']} repeats x {rep['folds']}-fold StratifiedGroupKFold by cluster",
                        "baseline_pr_auc": rep["baseline_pr_auc"],
                        "configs": {k: model_rows(v) for k, v in rep["configs"].items()}},
        "holdout": {"split": split, "baseline_pr_auc": pooled["baseline_pr_auc"],
                    "note": "Single 70/30 grouped hold-out (41 test positives): high variance, shown separately."},
        "pooled_holdout": {k: {m: {x: v2.get(x) for x in ("pr_auc", "roc_auc", "lift_top20pct")} for m, v2 in v.items()
                               if isinstance(v2, dict)} for k, v in pooled["configs"].items()},
        "transfer_2017_to_2023": {"train": transfer["train_2017"], "test": transfer["test_2023"],
                                  "models": {m: {"pr_auc": v.get("unweighted", {}).get("pr_auc"),
                                                 "roc_auc": v.get("unweighted", {}).get("roc_auc")}
                                             for m, v in transfer["models"].items()}},
        "survey_round_shift": {"domain_auc": shift["domain_auc"], "n_2023": shift["n_2023"], "n_2017": shift["n_2017"]},
        "cluster_analysis": clus,
        "target_importance": diag["target_importance_top15"],
        "pca": diag["pca"],
        "target_train": diag["target_train"],
        "missingness": diag["missingness"],
        "coefficients": coefficients(card),
        "limitations": card["limitations"],
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
