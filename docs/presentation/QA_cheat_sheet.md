# Q&A cheat sheet (30 to 45 second answers, exact numbers)

## Split, leakage and data integrity
**How do you know there is no leakage?**
Splits are by survey cluster: 119 training clusters, 51 test clusters, overlap 0 (`reports/split_info.json`). Every learned statistic (winsorizing bounds, imputation, encoding, collinearity drops) is a pipeline step fitted on training clusters only. Seven automated tests in `tests/test_leakage.py` check it: folds share no cluster; `transform` never changes fitted state; a label-permutation test gives chance ranking; cluster means use no labels; no excluded column (`hml32` to `hml38`, `hv005`) is a feature.

**Why cluster-grouped?** People in one cluster share village, altitude and exposure. A random split would put neighbours in train and test and inflate scores. Three clusters hold 35.8% of the 179 positives.

**Which columns did you remove and why?** The second test (`hml32` microscopy), anemia, modelled malaria columns and the survey weight `hv005`: they encode the outcome or are not household features.

**Do the cluster-mean features leak?** No. They average five household variables (age, wealth score, household size, rooms, nets) over a cluster. A cluster is always entirely in train or entirely in test, and the test asserts they use no labels.

**How did you handle missing data?** Little's MCAR test rejects MCAR (chi-square 5997.2, df 29, p < 0.001). Net variables are structurally missing for households with no net (Cramer's V = 1.00 with `hml12`), so they get a "no net" level plus an indicator. Medians and modes are fitted on training rows only.

**Was anything tuned on the test set?** No. The 70/30 hold-out (41 test positives) is used for reporting only. The headline is repeated 5x5 cluster-grouped CV. I did choose configuration C from A to H on the same CV, so there is some selection optimism. I say so.

## Modeling, threshold and failure reasoning
**What is your result?** Mean PR-AUC 0.061 +/- 0.023 over 15 repeats (3 seed sets), about 6.3x the 0.0096 baseline. My first seed set gave 0.080, but that was the most favourable of three (0.080, 0.055, 0.048). Cluster-bootstrap 95% CI for PR-AUC: 0.010 to 0.209. ROC-AUC 0.760 (CI 0.645 to 0.834). Top-20% lift 2.8 (CI 1.7 to 3.5).

**Why logistic regression?** 0.080 against 0.025 for XGBoost under the same CV, it is explainable, and about 143 training positives (events per variable 1.8) favour a simple model.

**What threshold do you use?** None. The product ranks. Planners pick a budget: top 10% finds 43% of positives (lift 4.3), top 20% finds 56% (lift 2.8), top 30% finds 68%. P@100 = 0.19, P@200 = 0.125, against 0.0096 base rate.

**Are scores probabilities? Is it calibrated?** Raw scores are not (class-weighted; raw Brier 0.146). Cross-fitted Platt scaling gives ECE 0.0008, but Brier skill is only 0.008. Scores rank well but do not predict one person's risk.

**Where does it fail?** Global top-20% cut recall: Kigali 76%, North 67%, South 53%, East 28%, West 7% (14 positives); rural 63% vs urban 27%; poorest quintile 69% vs richest 21%. Province dummies and altitude carry the largest coefficients, so part of the signal is geographic.

**Is it robust?** No, not to missing data. 10% random missing values drop PR-AUC from 0.080 to 0.024; half-sd noise on altitude, age and wealth gives 0.026. Hypothesis: missingness is informative in training. The API now warns when more than 10% of required values are missing.

**Does it generalise to other years?** Not shown. Train 2017, test 2023: PR-AUC 0.015 to 0.021; the rounds are perfectly separable (domain AUC 1.00). Round indicators and shift weights did not help. Needs DHS 2019-20 with harmonized codes.

**Hold-out contradicts CV?** On the 41-positive hold-out, logistic PR-AUC is 0.020 vs 0.0074 baseline, and Random Forest is 0.033. Intervals overlap, so I do not rank models on it.

## Cloud and reproducibility
**Is it live? How fast and how much?** FastAPI in a Docker image on AWS Lambda behind API Gateway (eu-west-1). Local scoring: p50 36 ms, p95 39 ms for one record. Cold start is a few seconds on AWS. About USD 0.002 per 1,000 requests at 1024 MB. Throttle 10 requests per second.

**Secrets?** None in the repo or image. AWS access uses the caller's own CLI credentials; `.env` is git-ignored.

**How do I reproduce?** `pip install -r requirements-app.txt pytest httpx statsmodels; python -m pytest -q` (19 tests, no DHS data needed). With DHS files, README section 11 lists every command; seeds are fixed.

## One-liners
- Positives: 179 of 18,672 (0.96%), in 58 of 170 clusters.
- Split seed 42; CV seeds 100-104, 200-204, 300-304; bootstrap seed 0.
- Weakness to own first: only 179 positives and one survey round.
