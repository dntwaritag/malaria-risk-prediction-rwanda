"""Write app/score_reference.json: 101 quantiles of the final model's person-level relative score over the survey.

Used only to turn a relative score into a percentile ("higher than X% of surveyed people"). It stores 101 numbers,
no rows. Re-run after python -m src.train_final.   Usage: python scripts/make_score_reference.py
"""
import json, sys
from pathlib import Path
import joblib, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data as D
from src.pooled import add_cluster_means

card = json.load(open("models/model_card.json")); model = joblib.load("models/malaria_risk_model.joblib")
feats, use, src_cols = card["input_features"], card["model_inputs"], card["cluster_mean_source_columns"]
df = D.load_mis2023()["data"]
X = add_cluster_means(df[["cluster"] + feats].copy(), "cluster")
for c in src_cols:
    if f"cm_{c}" not in X: X[f"cm_{c}"] = np.nan
p = model.predict_proba(X[use])[:, 1]
q = [round(float(v), 5) for v in np.quantile(p, np.linspace(0, 1, 101))]
Path("app/score_reference.json").write_text(json.dumps({"n": int(len(p)), "quantiles": q,
    "note": "Quantiles of relative scores over the 2023 survey people (model scored on its own survey, so a rough reference)."}))
print(len(p), q[0], q[50], q[90], q[100])
