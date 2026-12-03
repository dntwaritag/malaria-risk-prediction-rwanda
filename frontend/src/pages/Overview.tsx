import { useMemo } from "react";
import { TIERS, fmt, useClusters, useModel, useSummary } from "../api";
import { Chart, TIER_COLOR, axisStyle } from "../components/Chart";
import { Empty, Kpi, Loading, Notice, Panel } from "../components/ui";

export default function Overview() {
  const research = useSummary();
  const model = useModel();
  const clusters = useClusters();
  const counts = useMemo(() => TIERS.map((t) => ({ name: t, value: clusters.data?.clusters.filter((c) => c.tier === t).length ?? 0, itemStyle: { color: TIER_COLOR[t] } })), [clusters.data]);
  if (research.loading) return <Loading what="results" />;
  const r = research.data;
  if (!r) return <Empty title="Results unavailable">{research.error}</Empty>;
  const e = r.evaluation;
  return (
    <>
      <Notice tone="warn" title="Relative model scores, not probabilities">
        Scores only rank clusters; 0.8 is <b>not</b> an 80% chance. One survey round ({r.survey.period}), not real-time surveillance.
      </Notice>
      <div className="grid g4">
        <Kpi label="Survey population" value={r.survey.n.toLocaleString()} sub="valid test results" info="People with a valid rapid test (DHS MIS 2023). 366 rows without one were excluded." />
        <Kpi label="Positive tests" value={r.survey.positives} sub={`${r.survey.prevalence_pct}% survey prevalence`} info="Positive tests. Only 179, which limits how precisely the model can be evaluated." tone="warn" />
        <Kpi label="Survey clusters" value={r.survey.clusters} sub={`${r.survey.clusters_with_positive} with ≥1 positive`} info="Survey sampling units (villages or neighbourhoods). Coordinates are restricted, so none are shown." />
        <Kpi label="Survey prevalence" value={`${r.survey.prevalence_pct}%`} sub="RDT-positive share" info="Positive share in this sample, not all of Rwanda." />
        <Kpi label="ROC-AUC" value={fmt(e.roc_auc_mean)} sub="ranking ability" info="Chance a random positive is scored above a random negative (0.5 = chance). Not accuracy." />
        <Kpi label="PR-AUC" value={fmt(e.pr_auc_mean)} sub={`± ${fmt(e.pr_auc_sd)} over ${e.n_repeats} repeats`} info="Precision-recall area. Better than ROC-AUC for rare positives; chance equals prevalence." tone="warn" />
        <Kpi label="Baseline PR-AUC" value={e.baseline_pr_auc.toFixed(4)} sub={`≈${e.times_baseline.toFixed(1)}× baseline`} info="No-skill score equals prevalence. The ratio is gain over chance only." />
        <Kpi label="Top-20% lift" value={`${e.lift_top20.toFixed(2)}×`} sub="vs. random selection" info="Targeting the top 20% finds this many times more positives than random picking." />
      </div>
      <div className="grid g2">
        <Panel title="Clusters by risk tier" sub="Tiers are by rank: 20% / 30% / 30% / 20%.">
          {clusters.data ? (
            <Chart height={280} label="Number of clusters in each risk tier" option={{
              tooltip: { trigger: "item", formatter: "{b}: {c} clusters" },
              series: [{ type: "bar", data: counts, barWidth: "55%", label: { show: true, position: "top", color: "inherit" } }],
              xAxis: { type: "category", data: TIERS, ...axisStyle() }, yAxis: { type: "value", name: "Clusters", ...axisStyle() }, grid: { left: 48, right: 16, top: 28, bottom: 28 },
            }} />
          ) : <Empty title="Cluster scores unavailable">{clusters.error}</Empty>}
        </Panel>
        <Panel title="How to read these results">
          <ol className="muted" style={{ paddingLeft: 18, lineHeight: 1.7 }}>
            <li><b>Rank, don't read the number.</b> Higher means higher relative risk than other clusters in this survey.</li>
            <li><b>Individual metrics vs. cluster ranking.</b> The KPIs above measure ranking of <i>people</i>. Cluster tiers average those scores; cluster-level support is weaker.</li>
            <li><b>Uncertainty is large.</b> Only {r.survey.positives} positive tests, so results vary a lot between repeated runs.</li>
            <li><b>One survey round.</b> Generalisation to other years, seasons or districts is untested.</li>
          </ol>
          {model.data && <p className="muted" style={{ marginTop: 10 }}>Model: {model.data.model} · version {model.data.version}</p>}
        </Panel>
      </div>
    </>
  );
}
