"""Create a CSV that the Risk Assessment page accepts, from the raw DHS MIS 2023 files.

The page needs a `cluster` column plus the DHS-coded household fields in the model card (the 30 expected columns).
`data/processed/X_test.csv` does NOT work: it is the already-transformed matrix (one-hot columns, climate covariates).

Usage:  python scripts/make_upload_csv.py [--clusters 40] [--max-rows 4500] [--seed 42] [--out data/processed/upload_ready.csv]
Output is DHS-derived microdata: keep it local, never commit it.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import data as D

ap = argparse.ArgumentParser()
ap.add_argument("--clusters", type=int, default=40); ap.add_argument("--max-rows", type=int, default=4500)
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--out", default="data/processed/upload_ready.csv")
a = ap.parse_args()
feats = json.load(open("models/model_card.json"))["input_features"]
df = D.load_mis2023()["data"]
rng = np.random.default_rng(a.seed)
cl = rng.permutation(df["cluster"].unique())[: a.clusters]
sub = df[df["cluster"].isin(cl)][["cluster"] + feats]
while len(sub) > a.max_rows and len(cl) > 1:      # keep whole clusters, drop the last until it fits
    cl = cl[:-1]; sub = df[df["cluster"].isin(cl)][["cluster"] + feats]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
sub.to_csv(a.out, index=False)
print(f"{len(sub)} rows, {sub['cluster'].nunique()} clusters, {len(feats)} features -> {a.out} ({Path(a.out).stat().st_size/1e6:.2f} MB)")
