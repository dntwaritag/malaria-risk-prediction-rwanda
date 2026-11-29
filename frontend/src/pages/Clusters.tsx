import { useEffect, useMemo, useRef, useState } from "react";
import { TIERS, downloadCsv, fmt, useClusters, type Cluster, type Tier } from "../api";
import { Chart, TIER_COLOR, axisStyle } from "../components/Chart";
import { Empty, Loading, Notice, Panel, TierBadge, useFullscreen } from "../components/ui";

type SortKey = "rank" | "cluster" | "risk_score" | "tier";
const PAGE = 15;

export default function Clusters() {
  const { data, error, loading } = useClusters();
  const [tier, setTier] = useState<Tier | "All">("All");
  const [q, setQ] = useState("");
  const [topN, setTopN] = useState(30);
  const [sort, setSort] = useState<{ k: SortKey; asc: boolean }>({ k: "rank", asc: true });
  const [page, setPage] = useState(0);
  const [sel, setSel] = useState<Cluster | null>(null);
  const fs = useFullscreen();
  const chartBox = useRef<HTMLDivElement>(null);
  useEffect(() => setPage(0), [tier, q, sort]);

  const all = data?.clusters ?? [];
  const filtered = useMemo(() => all.filter((c) => (tier === "All" || c.tier === tier) && String(c.cluster).includes(q.trim())), [all, tier, q]);
  const sorted = useMemo(() => [...filtered].sort((a, b) => {
    const A = a[sort.k], B = b[sort.k];
    const d = typeof A === "number" && typeof B === "number" ? A - B : String(A).localeCompare(String(B), undefined, { numeric: true });
    return sort.asc ? d : -d;
  }), [filtered, sort]);
  const top = useMemo(() => [...filtered].sort((a, b) => a.rank - b.rank).slice(0, topN), [filtered, topN]);
  const hist = useMemo(() => {
    const bins = Array(10).fill(0) as number[];
    all.forEach((c) => { bins[Math.min(9, Math.floor(c.risk_score * 10))]++; });
    return bins;
  }, [all]);

  if (loading) return <Loading what="cluster scores" />;
  if (error || !data) return <Empty title="Cluster scores unavailable">{error}. The service needs app/cluster_scores.json (run python -m src.train_final).</Empty>;
  const pages = Math.max(1, Math.ceil(sorted.length / PAGE));
  const th = (k: SortKey, label: string) => (
    <th aria-sort={sort.k === k ? (sort.asc ? "ascending" : "descending") : "none"}>
      <button onClick={() => setSort({ k, asc: sort.k === k ? !sort.asc : true })}>{label}{sort.k === k ? (sort.asc ? " ▲" : " ▼") : ""}</button>
    </th>
  );
  const pick = (id: string | number) => { const c = all.find((x) => String(x.cluster) === String(id)); if (c) setSel(c); };

  return (
    <>
      <Notice title="Anonymised clusters, relative scores">{data.note} Cluster identifiers are survey sampling units. No coordinates are available, so no map is shown, and no district-level predictions exist.</Notice>
      <div className="tools">
        <label>Tier <select value={tier} onChange={(e) => setTier(e.target.value as Tier | "All")}><option>All</option>{TIERS.map((t) => <option key={t}>{t}</option>)}</select></label>
        <label>Show top <select value={topN} onChange={(e) => setTopN(Number(e.target.value))}>{[10, 20, 30, 50, 100].map((n) => <option key={n}>{n}</option>)}</select></label>
        <input type="search" placeholder="Search cluster ID" aria-label="Search cluster identifier" value={q} onChange={(e) => setQ(e.target.value)} />
        <span className="muted">{filtered.length} of {all.length} clusters</span>
      </div>
      <div className="grid g2">
        <div ref={chartBox} style={{ background: "var(--panel)" }}>
          <Panel title="Ranked clusters" sub="Click a bar to open its detail. The score axis is fixed at 0 to 1 so filtering never rescales it."
            actions={<button className="small" onClick={() => fs(chartBox.current)}>Full screen</button>}>
            {top.length === 0 ? <Empty title="No clusters match" /> : (
              <Chart height={Math.max(300, top.length * 14 + 60)} label="Bar chart of top-ranked clusters by relative risk score"
                onPointClick={(p) => pick(p.name)}
                option={{
                  grid: { left: 64, right: 24, top: 8, bottom: 40 },
                  tooltip: { trigger: "axis", axisPointer: { type: "shadow" }, formatter: (p: unknown) => { const x = (p as { name: string; value: number }[])[0]; const c = all.find((a) => String(a.cluster) === x.name)!; return `Cluster ${x.name}<br/>Rank ${c.rank} · ${c.tier}<br/>Relative score ${fmt(c.risk_score)}`; } },
                  xAxis: { type: "value", min: 0, max: 1, name: "Relative score", nameLocation: "middle", nameGap: 26, ...axisStyle() },
                  yAxis: { type: "category", inverse: true, data: top.map((c) => String(c.cluster)), axisLabel: { color: getComputedStyle(document.documentElement).getPropertyValue("--muted") } },
                  series: [{ type: "bar", data: top.map((c) => ({ value: c.risk_score, itemStyle: { color: TIER_COLOR[c.tier], opacity: sel && String(sel.cluster) !== String(c.cluster) ? 0.45 : 1 } })) }],
                }} />
            )}
          </Panel>
        </div>
        <div className="grid">
          <Panel title="Score distribution" sub="All 170 clusters, equal-width bins (not filtered).">
            <Chart height={200} label="Histogram of cluster relative risk scores" option={{
              grid: { left: 44, right: 12, top: 12, bottom: 30 },
              xAxis: { type: "category", data: hist.map((_, i) => `${(i / 10).toFixed(1)}–${((i + 1) / 10).toFixed(1)}`), ...axisStyle() }, yAxis: { type: "value", name: "Clusters", ...axisStyle() },
              series: [{ type: "bar", data: hist, itemStyle: { color: "#0d9488" } }], tooltip: { trigger: "axis" },
            }} />
          </Panel>
          <Panel title={sel ? `Cluster ${sel.cluster}` : "Cluster detail"} actions={sel && <button className="small" onClick={() => setSel(null)}>Clear</button>}>
            {sel ? (
              <div className="detail"><dl>
                <dt>Rank</dt><dd>{sel.rank} of {all.length}</dd><dt>Tier</dt><dd><TierBadge tier={sel.tier} /></dd>
                <dt>Relative score</dt><dd>{fmt(sel.risk_score, 4)}</dd><dt>Percentile</dt><dd>top {Math.ceil((sel.rank / all.length) * 100)}%</dd>
              </dl><p className="muted">Out-of-fold average of person-level relative scores. It is a ranking aid, not the cluster's infection rate.</p></div>
            ) : <p className="muted">Select a bar or a table row to see its details.</p>}
          </Panel>
        </div>
      </div>
      <Panel title="Cluster ranking table" sub="Sortable, searchable and synchronised with the chart."
        actions={<button className="small" onClick={() => downloadCsv("cluster_scores.csv", [["cluster", "rank", "tier", "relative_score"], ...sorted.map((c) => [c.cluster, c.rank, c.tier, c.risk_score])])}>Export CSV</button>}>
        <div className="tablewrap"><table>
          <thead><tr>{th("rank", "Rank")}{th("cluster", "Cluster")}{th("tier", "Tier")}{th("risk_score", "Relative score")}</tr></thead>
          <tbody>{sorted.slice(page * PAGE, page * PAGE + PAGE).map((c) => (
            <tr key={String(c.cluster)} className={sel && String(sel.cluster) === String(c.cluster) ? "sel" : ""} onClick={() => setSel(c)} tabIndex={0}
              onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setSel(c); } }}>
              <td>{c.rank}</td><td>{c.cluster}</td><td><TierBadge tier={c.tier} /></td><td>{fmt(c.risk_score, 4)}</td></tr>))}
          </tbody></table></div>
        <div className="pager"><button className="small" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button><span>Page {page + 1} of {pages}</span><button className="small" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next</button></div>
      </Panel>
    </>
  );
}
