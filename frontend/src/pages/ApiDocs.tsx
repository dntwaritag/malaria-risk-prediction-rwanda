import { Panel } from "../components/ui";

const EP = [
  ["GET", "/health", "Service status and whether the model is loaded."],
  ["GET", "/api/model", "Model card: inputs, evaluation summary and limitations."],
  ["GET", "/api/clusters?tier=Highest", "Anonymised cluster ranks, relative scores and tiers. No coordinates."],
  ["GET", "/api/summary", "Survey size and headline evaluation numbers shown on the Overview."],
  ["GET", "/api/template.csv", "Header row of the expected upload columns."],
  ["POST", "/api/score", "Score JSON records (up to 5,000). Optional 'cluster' key groups records."],
  ["POST", "/api/score/csv", "Score an uploaded CSV file (multipart field 'file')."],
];

export default function ApiDocs() {
  return (
    <>
      <Panel title="Endpoints" actions={<a className="btn small" href="/docs" target="_blank" rel="noreferrer">Open Swagger UI ↗</a>}>
        <div className="tablewrap"><table><thead><tr><th>Method</th><th>Path</th><th>Description</th></tr></thead>
          <tbody>{EP.map(([m, p, d]) => <tr key={p} style={{ cursor: "default" }}><td><code>{m}</code></td><td><code>{p}</code></td><td style={{ whiteSpace: "normal" }}>{d}</td></tr>)}</tbody></table></div>
      </Panel>
      <div className="grid g2">
        <Panel title="Read cluster scores"><pre>{`curl "$BASE/api/clusters?tier=Highest"`}</pre></Panel>
        <Panel title="Score a CSV"><pre>{`curl -F "file=@households.csv" "$BASE/api/score/csv"`}</pre></Panel>
      </div>
      <Panel title="Response conventions"><p className="muted">Scores are always relative (<code>scores_are_relative: true</code>). Uploads are scored in memory and not stored. Limits: 5,000 records and a few MB per request. Errors return JSON with a <code>detail</code> message (422 invalid input, 413 file too large, 503 model not loaded).</p></Panel>
    </>
  );
}
