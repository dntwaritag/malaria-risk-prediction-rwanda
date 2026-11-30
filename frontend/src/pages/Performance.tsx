import { useMemo, useState } from "react";
import { fmt, useResearch } from "../api";
import { Chart, axisStyle } from "../components/Chart";
import { Empty, Loading, Notice, Panel, Tabs } from "../components/ui";

const CFG: Record<string, string> = {
  A_all_features: "A · all features (53)", B_household: "B · household features", C_household_cluster_means: "C · household + cluster means (deployed)",
  D_pool2017_unweighted: "D · pooled 2017+2023", E_pool2017_round_indicator: "E · pooled + round flag", F_pool2017_round_indicator_shift_weights: "F · pooled + flag + weights",
  G_compact_cluster_means: "G · compact + cluster means", H_compact_no_context: "H · compact, no context",
};
const MODELS = ["logistic", "lightgbm", "xgboost"];
const MODEL_COLOR: Record<string, string> = { logistic: "#0d9488", lightgbm: "#f59e0b", xgboost: "#6366f1" };
const MODEL_NAME: Record<string, string> = { logistic: "Logistic regression", lightgbm: "LightGBM", xgboost: "XGBoost" };

export default function Performance() {
  const { data: r, error, loading } = useResearch();
  const [metric, setMetric] = useState<"pr_auc" | "roc_auc" | "lift_top20">("pr_auc");
  const [view, setView] = useState<"cv" | "holdout">("cv");
  const cfgs = useMemo(() => Object.keys(r?.repeated_cv.configs ?? {}), [r]);
  if (loading) return <Loading what="evaluation results" />;
  if (!r) return <Empty title="Evaluation results unavailable">{error}</Empty>;
  const cv = r.repeated_cv;
  const label = { pr_auc: "PR-AUC", roc_auc: "ROC-AUC", lift_top20: "Top-20% lift" }[metric];
  const dep = cv.configs.C_household_cluster_means.logistic;
  const coefs = r.coefficients.slice(0, 16).reverse();
  const mi = [...r.target_importance].slice(0, 10).reverse();
  const cl = r.cluster_analysis.cluster_level_model;

  return (
    <>
      <Notice tone="warn" title="How to read this page">Metrics rank <b>people</b>; they are not accuracy. With only {r.survey.positives} positives, every estimate is uncertain. Repeated cluster-grouped cross-validation and the single hold-out are shown separately and should not be mixed.</Notice>
      <Tabs value={view} onChange={setView} items={[{ id: "cv", label: "Repeated cross-validation (primary)" }, { id: "holdout", label: "Single hold-out and transfer" }]} />
      {view === "cv" ? (
        <>
          <Panel title="Model and feature-set comparison" sub={`${cv.protocol}. Bars are means over 25 runs; the run-by-run spread of the deployed model is shown below.`}
            actions={<Tabs value={metric} onChange={setMetric} items={[{ id: "pr_auc", label: "PR-AUC" }, { id: "roc_auc", label: "ROC-AUC" }, { id: "lift_top20", label: "Lift" }]} />}>
            <Chart height={380} label={`${label} by feature set and model with run-level spread`} option={{
              legend: { top: 0, textStyle: { color: getComputedStyle(document.documentElement).getPropertyValue("--muted") } },
              grid: { left: 52, right: 16, top: 40, bottom: 90 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
              xAxis: { type: "category", data: cfgs.map((c) => c.split("_")[0]), ...axisStyle() },
              yAxis: { type: "value", name: label, ...axisStyle() },
              series: [
                ...MODELS.map((m) => ({ name: MODEL_NAME[m], type: "bar", itemStyle: { color: MODEL_COLOR[m] },
                  data: cfgs.map((c) => cv.configs[c][m] ? +cv.configs[c][m][metric].mean.toFixed(4) : null) })),
                ...(metric === "pr_auc" ? [{ name: "No-skill baseline", type: "line", data: cfgs.map(() => cv.baseline_pr_auc), symbol: "none", lineStyle: { type: "dashed", color: "#dc2626" }, itemStyle: { color: "#dc2626" } }] : []),
              ],
            }} />
            <p className="muted">Feature sets: {cfgs.map((c) => CFG[c] ?? c).join(" · ")}.</p>
          </Panel>
          <div className="grid g2">
            <Panel title="Uncertainty of the deployed configuration" sub="Logistic regression, household + cluster means: PR-AUC in each of the 25 runs.">
              <Chart height={260} label="PR-AUC of each cross-validation run for the deployed model" option={{
                grid: { left: 52, right: 16, top: 16, bottom: 30 }, tooltip: { trigger: "axis" },
                xAxis: { type: "category", data: dep.runs_pr_auc.map((_, i) => `${i + 1}`), name: "Run", nameLocation: "middle", nameGap: 22, ...axisStyle() },
                yAxis: { type: "value", name: "PR-AUC", min: 0, ...axisStyle() },
                series: [{ type: "scatter", data: dep.runs_pr_auc, itemStyle: { color: "#0d9488" }, symbolSize: 9,
                  markLine: { symbol: "none", data: [{ yAxis: dep.pr_auc.mean, name: "mean", lineStyle: { color: "#22d3ee" } }, { yAxis: cv.baseline_pr_auc, name: "baseline", lineStyle: { color: "#dc2626", type: "dashed" } }], label: { formatter: "{b}" } } }],
              }} />
              <p className="muted">Mean {fmt(dep.pr_auc.mean)} ± {fmt(dep.pr_auc.sd)} (sd); ROC-AUC {fmt(dep.roc_auc.mean)} ± {fmt(dep.roc_auc.sd)}; top-20% recall {fmt(dep.top20_recall.mean)}; events per variable {dep.epv?.toFixed(2)}.</p>
            </Panel>
            <Panel title="Events per variable (EPV)" sub="Positives available per model input. Rule of thumb is 10 or more.">
              <div className="tablewrap"><table><thead><tr><th>Feature set</th>{MODELS.map((m) => <th key={m}>{MODEL_NAME[m]}</th>)}</tr></thead>
                <tbody>{cfgs.map((c) => <tr key={c}><td>{CFG[c] ?? c}</td>{MODELS.map((m) => <td key={m}>{cv.configs[c][m]?.epv?.toFixed(2) ?? "–"}</td>)}</tr>)}</tbody></table></div>
              <p className="muted" style={{ marginTop: 8 }}>EPV is far below 10 everywhere, a plausible reason a strongly regularised linear model outperforms flexible learners here. Treat all results as exploratory.</p>
            </Panel>
          </div>
        </>
      ) : (
        <div className="grid g2">
          <Panel title="Single 70/30 grouped hold-out" sub={r.holdout.note}>
            <div className="detail"><dl>
              <dt>Train</dt><dd>{r.holdout.split.train_rows.toLocaleString()} rows · {r.holdout.split.train_pos} positives · {r.holdout.split.train_clusters} clusters</dd>
              <dt>Test</dt><dd>{r.holdout.split.test_rows.toLocaleString()} rows · {r.holdout.split.test_pos} positives · {r.holdout.split.test_clusters} clusters</dd>
              <dt>Cluster overlap</dt><dd>{r.holdout.split.overlap} (none)</dd><dt>Test baseline PR-AUC</dt><dd>{r.holdout.baseline_pr_auc.toFixed(4)}</dd></dl></div>
            <div className="tablewrap" style={{ marginTop: 10 }}><table><thead><tr><th>Config</th><th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Lift</th></tr></thead>
              <tbody>{Object.entries(r.pooled_holdout).flatMap(([c, ms]) => Object.entries(ms).filter(([, v]) => v.pr_auc != null).map(([m, v]) => (
                <tr key={c + m}><td>{c.replace(/_/g, " ")}</td><td>{m}</td><td>{fmt(v.pr_auc)}</td><td>{fmt(v.roc_auc)}</td><td>{v.lift_top20pct?.toFixed(2)}</td></tr>)))}</tbody></table></div>
          </Panel>
          <Panel title="Survey-round transfer and domain shift" sub="Train on MIS 2017, test on MIS 2023.">
            <div className="tablewrap"><table><thead><tr><th>Model</th><th>PR-AUC</th><th>ROC-AUC</th></tr></thead>
              <tbody>{Object.entries(r.transfer_2017_to_2023.models).map(([m, v]) => <tr key={m}><td>{m}</td><td>{fmt(v.pr_auc)}</td><td>{fmt(v.roc_auc)}</td></tr>)}</tbody></table></div>
            <p className="muted" style={{ marginTop: 8 }}>2017 had {r.transfer_2017_to_2023.train.positives.toLocaleString()} positives of {r.transfer_2017_to_2023.train.n.toLocaleString()}; 2023 had {r.transfer_2017_to_2023.test.positives}. A classifier can tell the two survey rounds apart almost perfectly (domain AUC {r.survey_round_shift.domain_auc.toFixed(2)}), so the rounds differ systematically and transfer across years is weak.</p>
          </Panel>
        </div>
      )}
      <Panel title="Cluster-level evidence" sub="Can the model rank whole clusters by their observed burden? Models fitted to cluster-level outcomes.">
        <div className="tablewrap"><table><thead><tr><th>Model</th><th>AUC (mean ± sd)</th><th>Avg. precision</th><th>Baseline</th><th>Spearman vs prevalence</th></tr></thead>
          <tbody>{Object.entries(cl).map(([m, v]) => <tr key={m}><td>{m.replace("_", " ")}</td><td>{fmt(v.auc_mean, 2)} ± {fmt(v.auc_sd, 2)}</td><td>{fmt(v.ap_mean, 2)}</td><td>{fmt(v.baseline_ap, 2)}</td><td>{fmt(v.spearman_with_prevalence, 2)}</td></tr>)}</tbody></table></div>
        <p className="muted" style={{ marginTop: 8 }}>Cluster-level AUCs are close to 0.5 (chance), so cluster tiers should be treated as a rough screening aid. The person-level ranking metrics above are stronger than the cluster-level ones.</p>
      </Panel>
      <div className="grid g2">
        <Panel title="Model associations (logistic coefficients)" sub="Largest coefficients on the model's preprocessed scale. Association, not causation; DHS codes are in the methodology.">
          <Chart height={420} label="Largest logistic regression coefficients" option={{
            grid: { left: 130, right: 20, top: 8, bottom: 28 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
            xAxis: { type: "value", ...axisStyle() }, yAxis: { type: "category", data: coefs.map((c) => c.feature) },
            series: [{ type: "bar", data: coefs.map((c) => ({ value: c.coef, itemStyle: { color: c.coef >= 0 ? "#dc2626" : "#0d9488" } })) }],
          }} />
          <p className="muted">Red raises the relative score, teal lowers it. Magnitudes are shrunk by L2 regularisation and are not odds ratios.</p>
        </Panel>
        <Panel title="Mutual information with the target" sub="Top 10 of the 15 strongest features in the diagnostic screen. Values are tiny: no single feature is strongly informative.">
          <Chart height={420} label="Mutual information of top features with the malaria test result" option={{
            grid: { left: 190, right: 20, top: 8, bottom: 28 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
            xAxis: { type: "value", name: "Mutual information", nameLocation: "middle", nameGap: 22, ...axisStyle() }, yAxis: { type: "category", data: mi.map((m) => m.feature) },
            series: [{ type: "bar", data: mi.map((m) => m.mi), itemStyle: { color: "#22d3ee" } }],
          }} />
        </Panel>
      </div>
      <Panel title="Out-of-fold diagnostics" sub="Computed from out-of-fold scores (5 repeats of 5-fold cluster-grouped CV, config C). No curve is drawn from training data.">
        <div className="grid g2">
          {[["fig6_1_reliability_diagram.png","Reliability diagram: cross-fitted Platt scaling, ECE 0.0008, Brier skill only 0.008."],["fig6_2_cumulative_gain.png","Cumulative gain: the top 20% of people hold 56% of positives (lift 2.8)."],["fig6_3_subgroup_recall.png","Recall by province and wealth quintile: weakest in the West (7%) and the richest quintile (21%)."],["fig6_4_stress_tests.png","Stress tests: 10% missing values cut PR-AUC from 0.080 to about 0.024."]].map(([f, c]) => (
            <figure key={f} style={{ margin: 0 }}>
              <img src={`/static/figures/${f}`} alt={c} loading="lazy" style={{ width: "100%", height: "auto", background: "#fff", borderRadius: 8 }} />
              <figcaption className="muted" style={{ marginTop: 6 }}>{c}</figcaption>
            </figure>
          ))}
        </div>
        <Notice tone="info" title="What is not shown">A full ROC curve and SHAP values are not computed. The coefficient chart above is the explanation for this linear model. Headline PR-AUC averages 0.061 over 15 repeats (0.080 was the best seed set).</Notice>
      </Panel>
    </>
  );
}
