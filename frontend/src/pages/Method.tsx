import { useState } from "react";
import { Notice, Panel } from "../components/ui";

const STEPS = [
  ["Data acquisition and integration", "DHS Rwanda MIS 2023 records merged to one row per tested person, plus DHS covariates and climate layers tested in experiments. No individual records or GPS coordinates are shipped."],
  ["DHS survey data auditing", "Audit of shapes, missingness, types and exclusions (19,038 rows available)."],
  ["Invalid target-code handling", "Target: malaria rapid test (hml35). 366 of 19,038 rows without a valid test are dropped, leaving 18,672."],
  ["Structural missingness", "Two fields are missing together for about 44% of rows (survey skips). Indicator columns keep that signal; the rest is imputed in the pipeline."],
  ["Skew-aware transformations", "Skewed numeric columns (threshold 0.5, on training data) get log1p with clipping; others are standardised."],
  ["Outlier treatment", "Winsorising caps extremes using bounds learned on training data only."],
  ["Feature encoding", "Nominal codes become categories (rare levels grouped, one-hot); ordinal fields keep order."],
  ["Mutual-information-aware collinearity screening", "Pairs with |r| >= 0.85 are screened, keeping the one with more mutual information; a VIF check backs this up."],
  ["Cluster-grouped splitting", "Train and test never share a cluster (overlap 0); mixing them would leak and inflate scores."],
  ["Model training and calibration experiments", "Class-weighted L2 logistic regression (C = 0.1) vs Random Forest, LightGBM, XGBoost, with Platt calibration tests. Scores stay relative."],
  ["Repeated grouped cross-validation", "5 x 5-fold StratifiedGroupKFold by cluster (seeds 100 to 104) gives 25 evaluations; one split with 41 test positives is too noisy."],
  ["Final deployment architecture", "FastAPI in a container on AWS Lambda behind API Gateway serves the pipeline, model card and aggregated cluster scores. No survey data or coordinates in the image."],
];

export default function Method() {
  const [open, setOpen] = useState<number | null>(0);
  return (
    <>
      <Notice title="Why leakage prevention matters">Every learned statistic is fitted on training folds only, and folds split by cluster. Otherwise scores would be optimistic.</Notice>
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
