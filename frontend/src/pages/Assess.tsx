import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { downloadCsv, fmt, scoreCsv, useModel, type ScoreResp } from "../api";
import { Chart, axisStyle } from "../components/Chart";
import { Empty, Notice, Panel, Tabs } from "../components/ui";
import { QuickEntry } from "../components/QuickEntry";

const MAX_MB = 5;

function parseHead(text: string, n = 5) {
  const lines = text.split(/\r?\n/).filter(Boolean);
  const split = (l: string) => l.split(",").map((c) => c.replace(/^"|"$/g, "").trim());
  return { header: lines[0] ? split(lines[0]) : [], rows: lines.slice(1, n + 1).map(split), total: Math.max(0, lines.length - 1) };
}

export default function Assess() {
  const model = useModel();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<ReturnType<typeof parseHead> | null>(null);
  const [over, setOver] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [res, setRes] = useState<ScoreResp | null>(null);
  const [q, setQ] = useState("");
  const [desc, setDesc] = useState(true);
  const [mode, setMode] = useState<"quick" | "file">("quick");
  const [entered, setEntered] = useState<number | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const features = model.data?.input_features ?? [];

  const reset = () => { setEntered(null); setFile(null); setPreview(null); setRes(null); setErr(null); setQ(""); if (input.current) input.current.value = ""; };
  const choose = useCallback(async (f: File | undefined) => {
    setRes(null); setErr(null);
    if (!f) return;
    if (!f.name.toLowerCase().endsWith(".csv")) { setErr("Please choose a .csv file."); return; }
    if (f.size > MAX_MB * 1024 * 1024) { setErr(`That file is ${(f.size / 1048576).toFixed(1)} MB. The limit is ${MAX_MB} MB.`); return; }
    setFile(f); setPreview(parseHead(await f.text()));
  }, []);

  const check = useMemo(() => {
    if (!preview || !features.length) return null;
    const cols = new Set(preview.header);
    return { missing: features.filter((c) => !cols.has(c)), unknown: preview.header.filter((c) => c !== "cluster" && !features.includes(c)), hasCluster: cols.has("cluster") };
  }, [preview, features]);

  useEffect(() => { /* warn-free placeholder to keep drag state tidy when the pointer leaves the window */ const f = () => setOver(false); addEventListener("dragend", f); return () => removeEventListener("dragend", f); }, []);

  const run = async () => {
    if (!file) return;
    setBusy(true); setErr(null);
    try { setRes(await scoreCsv(file)); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const runQuick = async (csv: string, n: number) => {
    setBusy(true); setErr(null); setEntered(n);
    try { setRes(await scoreCsv(new File([csv], "quick_entry.csv", { type: "text/csv" }))); } catch (e) { setErr((e as Error).message); } finally { setBusy(false); }
  };
  const band = (p?: number | null) => (p == null ? "" : p >= 80 ? "Higher" : p >= 50 ? "Above median" : p >= 20 ? "Below median" : "Lower");
  const rows = useMemo(() => (res?.clusters ?? []).filter((c) => c.cluster.toLowerCase().includes(q.toLowerCase())).sort((a, b) => (desc ? b.mean_risk - a.mean_risk : a.mean_risk - b.mean_risk)), [res, q, desc]);

  if (model.error) return <Empty title="Model not loaded">{model.error}. Scoring needs the model files from python -m src.train_final.</Empty>;
  return (
    <>
      <Notice tone="warn" title="Relative scores only">Results rank people and clusters against each other. They are <b>not</b> probabilities of infection. Rows you enter or upload are scored in memory and not stored.</Notice>
      <Tabs value={mode} onChange={(m) => { setMode(m); reset(); }} items={[{ id: "quick", label: "Quick entry (a few people)" }, { id: "file", label: "Upload CSV" }]} />
      {mode === "quick" && (
        <Panel title="Enter a few people" sub="Fill what you know and leave the rest blank. Blank fields are filled with typical values.">
          <QuickEntry busy={busy} onScore={runQuick} total={features.length} />
          {err && <p role="alert" style={{ color: "var(--red)", marginTop: 10 }}>{err}</p>}
        </Panel>
      )}
      {mode === "file" && <div className="grid g2">
        <Panel title="1. Prepare your data" sub={`CSV with a "cluster" column plus DHS-coded household fields. Up to ${MAX_MB} MB.`}
          actions={<a className="btn small" href="/api/template.csv" download="malaria_template.csv">Download template</a>}>
          <p className="muted">Cluster-context features are averaged over rows sharing a <code>cluster</code> value,. A lone household has little context, so use Quick entry only as a rough guide.</p>
          <p className="muted" style={{ margin: "10px 0 6px" }}>Expected columns ({features.length}):</p>
          <div className="chips">{features.map((f) => <span key={f} className="chip">{f}</span>)}</div>
        </Panel>
        <Panel title="2. Upload">
          <div className={`dz ${over ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); void choose(e.dataTransfer.files[0]); }}>
            <p><strong>Drag and drop a CSV here</strong></p>
            <button className="btn primary" onClick={() => input.current?.click()}>Choose file</button>
            <input ref={input} type="file" accept=".csv,text/csv" hidden onChange={(e) => void choose(e.target.files?.[0])} aria-label="Choose a CSV file" />
            {file && <p className="muted" style={{ marginTop: 10 }}>{file.name} · {(file.size / 1024).toFixed(0)} KB</p>}
          </div>
          {err && <p role="alert" style={{ color: "var(--red)", marginTop: 10 }}>{err}</p>}
        </Panel>
      </div>}

      {mode === "file" && preview && check && (
        <Panel title="3. Check and score" sub={`${preview.total.toLocaleString()} records detected`}
          actions={<><button className="btn primary" onClick={run} disabled={busy || preview.total === 0}>{busy ? "Scoring…" : "Score file"}</button><button className="small" onClick={reset}>Reset</button></>}>
          {!check.hasCluster && <Notice tone="warn" title="No cluster column">All rows count as one cluster, so context features and the ranking are not meaningful.</Notice>}
          <div className="grid g2" style={{ margin: "10px 0" }}>
            <div><strong>Missing features ({check.missing.length})</strong><p className="muted">Missing columns are treated as empty values and imputed by the model.</p><div className="chips">{check.missing.length ? check.missing.map((c) => <span key={c} className="chip warn">{c}</span>) : <span className="muted">None</span>}</div></div>
            <div><strong>Unrecognised columns ({check.unknown.length})</strong><p className="muted">These are ignored.</p><div className="chips">{check.unknown.length ? check.unknown.map((c) => <span key={c} className="chip bad">{c}</span>) : <span className="muted">None</span>}</div></div>
          </div>
          <div className="tablewrap"><table><thead><tr>{preview.header.slice(0, 8).map((h) => <th key={h}>{h}</th>)}</tr></thead>
            <tbody>{preview.rows.map((r, i) => <tr key={i}>{r.slice(0, 8).map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody></table></div>
          <p className="muted">Preview of the first {preview.rows.length} rows, first 8 columns.</p>
        </Panel>
      )}

      {res && (
        <Panel title="Results" sub={`${res.n.toLocaleString()} records scored · ${res.clusters.length} cluster(s) ranked · relative scores`}
          actions={<>
            <button className="small" onClick={() => downloadCsv("cluster_scores_uploaded.csv", [["rank", "cluster", "records", "mean_relative_score"], ...res.clusters.map((c) => [c.rank, c.cluster, c.n, c.mean_risk])])}>Download aggregate CSV</button>
            <button className="small" onClick={reset}>Upload another file</button></>}>
          {res.quality_warning && entered === null && <Notice tone="warn" title="Incomplete input">{res.quality_warning}</Notice>}
          {entered !== null && <Notice title="Rough indication only">{entered} of {features.length} fields entered. The rest are filled with typical values, so read the percentile as a coarse relative position among surveyed people, not a risk of infection.</Notice>}
          {res.n <= 20 && (
            <div className="tablewrap" style={{ margin: "10px 0" }}><table><thead><tr><th>Person</th><th>Group</th><th>Relative score</th><th>Percentile</th><th>Position</th></tr></thead>
              <tbody>{res.results.map((r) => <tr key={r.index} style={{ cursor: "default" }}><td>{r.index + 1}</td><td>{r.cluster}</td><td>{fmt(r.risk_score, 3)}</td><td>{r.percentile == null ? "–" : `${r.percentile}th`}</td><td>{band(r.percentile)}</td></tr>)}</tbody></table></div>
          )}
          {res.ignored_fields.length > 0 && <p className="muted">Ignored columns: {res.ignored_fields.join(", ")}</p>}
          <Chart height={Math.max(220, Math.min(res.clusters.length, 25) * 18 + 60)} label="Mean relative score by uploaded cluster" option={{
            grid: { left: 70, right: 20, top: 8, bottom: 44 }, tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
            xAxis: { type: "value", min: 0, max: 1, name: "Mean relative score", nameLocation: "middle", nameGap: 28, ...axisStyle() },
            yAxis: { type: "category", inverse: true, data: res.clusters.slice(0, 25).map((c) => c.cluster) },
            series: [{ type: "bar", data: res.clusters.slice(0, 25).map((c) => c.mean_risk), itemStyle: { color: "#14b8a6" } }],
          }} />
          <div className="tools" style={{ marginTop: 12 }}><input type="search" placeholder="Search cluster" aria-label="Search uploaded clusters" value={q} onChange={(e) => setQ(e.target.value)} /></div>
          <div className="tablewrap"><table><thead><tr><th>Rank</th><th>Cluster</th><th>Records</th><th><button onClick={() => setDesc(!desc)}>Mean relative score {desc ? "▼" : "▲"}</button></th></tr></thead>
            <tbody>{rows.slice(0, 200).map((c) => <tr key={c.cluster}><td>{c.rank}</td><td>{c.cluster}</td><td>{c.n}</td><td>{fmt(c.mean_risk, 4)}</td></tr>)}</tbody></table></div>
        </Panel>
      )}
    </>
  );
}
