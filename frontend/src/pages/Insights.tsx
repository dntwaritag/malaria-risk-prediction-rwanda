import { useState } from "react";
import { useResearch } from "../api";
import { AdminImg, useAdminFigure } from "../components/AdminImg";
import { Chart, axisStyle } from "../components/Chart";
import { Empty, Panel } from "../components/ui";

const FIGS = [
  { f: "fig1_1_missingness_heatmap.png", t: "Missingness heatmap", c: "Missing values: two fields are missing together for 44% of rows, so the pipeline adds indicator columns." },
  { f: "fig1_2_target_distribution.png", t: "Target class distribution", c: "About 1 in 100 is positive, so accuracy is meaningless; PR-AUC and lift are used." },
  { f: "fig2_1_outlier_boxplots.png", t: "Outlier boxplots", c: "Extreme values in numeric features, which are winsorised using bounds learned from training data only." },
  { f: "fig3_1_correlation_matrix.png", t: "Correlation matrix", c: "Pairs with |r| >= 0.85 are screened, keeping the more informative one." },
  { f: "fig3_2_collinear_scatterplots.png", t: "Collinear feature scatterplots", c: "Examples of the near-duplicate features that the collinearity screen removes." },
  { f: "fig3_3_target_importance.png", t: "Mutual information and target importance", c: "Mutual information with the test result. All small: no strong single predictor." },
  { f: "fig4_1_transformation_grid.png", t: "Transformation comparison", c: "Effect of skew-aware transformations (e.g. log1p) on a heavy-tailed feature." },
  { f: "fig5_1_pca_scree_plot.png", t: "PCA scree plot", c: "Variance explained by principal components of the numeric features." },
];

export default function Insights() {
  const { data: r } = useResearch();
  const [open, setOpen] = useState<(typeof FIGS)[number] | null>(null);
  const miss = r ? Object.entries(r.missingness) : [];
  return (
    <>
      <div className="grid g2">
        <Panel title="PCA scree plot (interactive)" sub="From the diagnostic report: variance explained by the first components of 30 numeric features.">
          {r ? (
            <Chart height={280} label="Variance explained by principal component" option={{
              grid: { left: 52, right: 16, top: 16, bottom: 36 }, tooltip: { trigger: "axis" },
              xAxis: { type: "category", data: r.pca.first_variance_ratios.map((_, i) => `PC${i + 1}`), ...axisStyle() },
              yAxis: { type: "value", name: "Variance explained", ...axisStyle(), axisLabel: { ...axisStyle().axisLabel, formatter: (v: number) => `${Math.round(v * 100)}%` } },
              series: [{ type: "bar", data: r.pca.first_variance_ratios.map((v) => +v.toFixed(4)), itemStyle: { color: "#14b8a6" } }],
            }} />
          ) : <Empty title="Unavailable" />}
          {r && <p className="muted">{r.pca.k90} components explain 90% and {r.pca.k95} explain 95% of the variance.</p>}
        </Panel>
        <Panel title="Structural missingness" sub="Columns with substantial missing values in the training split.">
          {miss.length ? <div className="tablewrap"><table><thead><tr><th>Feature</th><th>Missing</th><th>Share</th></tr></thead>
            <tbody>{miss.map(([k, v]) => <tr key={k}><td>{k}</td><td>{v.count.toLocaleString()}</td><td>{v.pct}%</td></tr>)}</tbody></table></div> : <Empty title="No data" />}
          <p className="muted" style={{ marginTop: 8 }}>Missingness is not random (Little's MCAR rejected), so indicators are kept.</p>
        </Panel>
      </div>
      <Panel title="Scientific figure gallery" sub="Project figures. Select one to enlarge or download. No individual data.">
        <div className="grid g3">
          {FIGS.map((g) => (
            <figure className="fig" key={g.f}>
              <AdminImg name={g.f} alt={g.t} loading="lazy" width="640" height="420" tabIndex={0} onClick={() => setOpen(g)} onKeyDown={(e) => { if (e.key === "Enter") setOpen(g); }} />
              <figcaption><b>{g.t}.</b> {g.c}</figcaption>
            </figure>
          ))}
        </div>
      </Panel>
      {open && <Lightbox g={open} onClose={() => setOpen(null)} />}
    </>
  );
}

function Lightbox({ g, onClose }: { g: (typeof FIGS)[number]; onClose: () => void }) {
  const src = useAdminFigure(g.f);
  return (
    <div className="lightbox" role="dialog" aria-modal="true" aria-label={g.t} onClick={onClose} onKeyDown={(e) => { if (e.key === "Escape") onClose(); }}>
      <div className="bar" onClick={(e) => e.stopPropagation()}>
        {src && <a className="btn small" href={src} download={g.f}>Download</a>}
        <button className="small" autoFocus onClick={onClose}>Close ✕</button>
      </div>
      {src && <img src={src} alt={g.t} onClick={(e) => e.stopPropagation()} />}
    </div>
  );
}
