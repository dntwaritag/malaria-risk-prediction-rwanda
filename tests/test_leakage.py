"""Automated leakage and split-integrity checks (synthetic data, no DHS microdata needed).

What these prove, in the order an examiner would ask:
1. Cross-validation folds never share a survey cluster (group-disjoint), for several random partitions.
2. The reported hold-out split has zero cluster overlap (read from reports/split_info.json when present).
3. Every learned statistic lives in a pipeline step: ``transform`` never changes the fitted state and does not depend on
   which other rows are in the batch, so nothing is learned from validation or test rows.
4. Fitting statistics are data dependent (so isolating them matters) and the training-only pipeline output is stable.
5. Cluster-mean context features use no label information.
6. A label-permutation test gives chance-level ranking on held-out clusters, while the true labels do not.
7. No excluded target-leaking column is in the feature set.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src import data as D
from src.pipeline_builder import build_model_pipeline
from src.pooled import HOUSEHOLD, MEAN_COLS, add_cluster_means
from tests.conftest import HH, synthetic


def _signal(n=4000, seed=1):
    d = synthetic(n, seed)
    z = -(d.hv040 - 1600) / 250 * 0.9 + (d.hv271 / 90000) * -0.4
    d["y"] = (np.random.default_rng(seed).random(n) < 1 / (1 + np.exp(-(z - 2.2)))).astype(int)
    return d


def test_cv_folds_are_group_disjoint():
    d = synthetic(900, 0)
    for seed in (100, 101, 102):
        seen = []
        for tr, va in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(d, d.y, d.cluster):
            assert set(d.cluster.iloc[tr]).isdisjoint(set(d.cluster.iloc[va]))
            seen.append(set(d.cluster.iloc[va]))
        for i in range(5):                       # each cluster is validated exactly once
            for j in range(i + 1, 5):
                assert seen[i].isdisjoint(seen[j])


def test_reported_holdout_split_has_zero_cluster_overlap():
    p = Path("reports/split_info.json")
    if not p.exists():
        return
    s = json.loads(p.read_text())
    assert s["overlap"] == 0
    assert s["train_rows"] > 0 and s["test_rows"] > 0


def test_transform_does_not_change_fitted_state_or_depend_on_batch():
    d = synthetic(900, 0)
    tr, te = d[d.cluster <= 20], d[d.cluster > 20]
    pipe = build_model_pipeline("logistic", tr[HH], HH)
    prep = pipe[:-1].fit(tr[HH], tr.y.values)
    before = pickle.dumps(prep)
    full = prep.transform(te[HH])
    assert pickle.dumps(prep) == before            # transform is read-only: no statistic is refit on test rows
    half = len(te) // 2
    parts = np.vstack([prep.transform(te[HH].iloc[:half]), prep.transform(te[HH].iloc[half:])])
    assert np.allclose(full, parts, equal_nan=True)  # row output does not depend on other test rows


def test_statistics_are_data_dependent_so_training_only_fit_matters():
    d = synthetic(900, 0)
    tr, te = d[d.cluster <= 20], d[d.cluster > 20].copy()
    te["hv040"] = te["hv040"] + 5000                # shift the held-out distribution
    train_only = build_model_pipeline("logistic", tr[HH], HH)[:-1].fit(tr[HH], tr.y.values)
    both = pd.concat([tr, te])
    leaky = build_model_pipeline("logistic", both[HH], HH)[:-1].fit(both[HH], both.y.values)
    a, b = train_only.transform(tr[HH]), leaky.transform(tr[HH])
    assert a.shape == b.shape and not np.allclose(a, b)   # fitting on test rows would change training features
    assert np.allclose(a, build_model_pipeline("logistic", tr[HH], HH)[:-1].fit_transform(tr[HH], tr.y.values))  # deterministic


def test_cluster_means_use_no_label_information():
    d = synthetic(900, 0)
    a = add_cluster_means(d[["cluster", "y"] + HH], "cluster")
    shuffled = d.copy(); shuffled["y"] = np.random.default_rng(5).permutation(d.y.values)
    b = add_cluster_means(shuffled[["cluster", "y"] + HH], "cluster")
    cols = [f"cm_{c}" for c in MEAN_COLS]
    assert np.allclose(a[cols].values, b[cols].values)


def test_label_permutation_gives_chance_ranking_on_held_out_clusters():
    d = _signal()
    use = HH
    tr, te = d[d.cluster <= 20], d[d.cluster > 20]
    assert set(tr.cluster).isdisjoint(set(te.cluster))

    def auc(y_train):
        pipe = build_model_pipeline("logistic", tr[use], use)
        pipe.fit(tr[use], y_train)
        return roc_auc_score(te.y, pipe.predict_proba(te[use])[:, 1])

    real = auc(tr.y.values)
    perms = [auc(np.random.default_rng(s).permutation(tr.y.values)) for s in range(5)]
    assert real > 0.6                                   # true signal is learnable
    assert abs(np.mean(perms) - 0.5) < 0.1              # shuffled labels: chance, so features carry no label


def test_excluded_target_leaking_columns_are_not_features():
    banned = {"hml32", "hml33", "hml34", "hml35", "hml36", "hml37", "hml38", "hv005", "y"}
    assert banned.isdisjoint(set(HOUSEHOLD))
    assert "hml32" in json.dumps(D.EXCLUDED_WITH_REASON)   # the exclusion and its reason are documented in code
