import { useState } from "react";
import { Notice, Panel } from "../components/ui";

const STEPS = [
  ["Data acquisition and integration", "DHS Rwanda MIS 2023 household and person records are merged to one row per tested person, with DHS covariates and external climate layers (CHIRPS rainfall, ERA5-Land, MODIS vegetation) acquired for the experiments. Individual records and GPS coordinates are never published."],
  ["DHS survey data auditing", "A data audit reports shapes, missingness, column types and exclusions. 19,038 rows were available; the audit documents which fields are excluded and why."],
  ["Invalid target-code handling", "The target is the malaria RDT result (hml35). Rows without a valid test result (366 of 19,038) are dropped rather than coded as negative, leaving 18,672 tested people."],
  ["Structural missingness", "Two malaria-related fields are missing together for about 44% of rows because of survey skip patterns. Missing-indicator columns preserve that signal and the remaining values are imputed inside the pipeline."],
  ["Skew-aware transformations", "Numeric columns are grouped by skewness measured on training data (threshold 0.5). Skewed columns receive a log1p transform with clipping; others are standardised."],
  ["Outlier treatment", "Winsorising (IQR-based or z-score-based, depending on the column group) caps extremes using bounds learned from training data only."],
  ["Feature encoding", "Nominal DHS codes are cast to categories, rare levels are grouped, and categories are one-hot encoded. Ordinal fields keep their order."],
  ["Mutual-information-aware collinearity screening", "Pairs with |r| of 0.85 or more are screened; the feature with greater mutual information with the target is kept. A variance-inflation check backs this up."],
  ["Cluster-grouped splitting", "Train and test sets never share a survey cluster (overlap: 0). People in one cluster resemble each other, so mixing them would leak information and inflate scores."],
  ["Model training and calibration experiments", "L2-regularised, class-weighted logistic regression (C = 0.1) was compared with Random Forest, LightGBM and XGBoost, plus Platt-calibration experiments. Calibration does not change the ranking, and scores stay relative."],
  ["Repeated grouped cross-validation", "5 repeats of 5-fold StratifiedGroupKFold by cluster (seeds 100 to 104) give 25 evaluations, because a single split with 41 test positives is too noisy to trust."],
  ["Final deployment architecture", "The trained pipeline, model card and aggregated out-of-fold cluster scores are served by FastAPI in a container on AWS Lambda behind API Gateway. The image contains no raw or processed survey data and no coordinates."],
];

export default function Method() {
  const [open, setOpen] = useState<number | null>(0);
  return (
    <>
      <Notice title="Why leakage prevention matters">Every statistic the pipeline learns (imputation values, outlier bounds, scaling, collinearity drops) is fitted on training folds only, and folds are split by survey cluster. Without both, validation scores would be optimistic and the model would look better than it is.</Notice>
      <Panel title="The pipeline, step by step" sub="Select a step. All details describe what this project actually does.">
        <div className="grid g2" style={{ alignItems: "start" }}>
          <div>
            {STEPS.map(([t, d], i) => (
              <div className="acc" key={t}>
                <button aria-expanded={open === i} onClick={() => setOpen(open === i ? null : i)}><span className="num">{i + 1}</span>{t}</button>
                {open === i && <div className="body"><p>{d}</p></div>}
              </div>
            ))}
          </div>
          <div className="panel" style={{ background: "var(--panel2)" }}>
            <h3>What sets this apart</h3>
            <ul className="muted" style={{ paddingLeft: 18, lineHeight: 1.7 }}>
              <li>Cluster-grouped evaluation with no cluster in both train and test.</li>
              <li>Repeated cross-validation and reporting of run-to-run spread.</li>
              <li>Honest baselines: PR-AUC is compared with the no-skill level, not just reported.</li>
              <li>Negative and null results are kept (improvement experiments did not reliably help).</li>
              <li>Scores are labelled relative everywhere, and the API says so in every response.</li>
            </ul>
          </div>
        </div>
      </Panel>
      <Panel title="Input features" sub="DHS recode variable names used by the model. Full definitions are in the DHS Recode Manual.">
        <p className="muted">Household and person fields such as age (hv105), wealth (hv271), household size (hv009), rooms (hv216), net ownership (hml1), residence type (hv025), province (hv024), water source (hv201) and housing materials (hv213 to hv215). Five cluster-mean features (cm_hv105, cm_hv271, cm_hv009, cm_hv216, cm_hml1) give each person the average of their cluster.</p>
      </Panel>
    </>
  );
}
