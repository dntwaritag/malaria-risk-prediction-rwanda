import { useState } from "react";

type Field = { code: string; label: string; kind: "num" | "sel"; opts?: [string, string][]; min?: number; max?: number; ph?: string };
export const QUICK_FIELDS: Field[] = [
  { code: "hv105", label: "Age (years)", kind: "num", min: 0, max: 99, ph: "e.g. 7" },
  { code: "hv104", label: "Sex", kind: "sel", opts: [["1", "Male"], ["2", "Female"]] },
  { code: "hv270", label: "Wealth quintile", kind: "sel", opts: [["1", "1 poorest"], ["2", "2"], ["3", "3"], ["4", "4"], ["5", "5 richest"]] },
  { code: "hv009", label: "Household size", kind: "num", min: 1, max: 30, ph: "e.g. 5" },
  { code: "hv025", label: "Residence", kind: "sel", opts: [["1", "Urban"], ["2", "Rural"]] },
  { code: "hv024", label: "Province", kind: "sel", opts: [["1", "Kigali"], ["2", "South"], ["3", "West"], ["4", "North"], ["5", "East"]] },
  { code: "hv040", label: "Altitude (m)", kind: "num", min: 900, max: 4500, ph: "e.g. 1500" },
  { code: "hml1", label: "Nets in household", kind: "num", min: 0, max: 20, ph: "e.g. 2" },
];
type Row = Record<string, string>;
const blank = (group = "A"): Row => ({ cluster: group });
export const quickCsv = (rows: Row[]) => {
  const cols = ["cluster", ...QUICK_FIELDS.map((f) => f.code)];
  return [cols.join(","), ...rows.map((r) => cols.map((c) => (r[c] ?? "").replace(/[^\w .-]/g, "")).join(","))].join("\n");
};

/** A small table for typing a few people by hand. Blank fields are left empty and imputed by the model. */
export function QuickEntry({ busy, onScore, total }: { busy: boolean; onScore: (csv: string, entered: number) => void; total: number }) {
  const [rows, setRows] = useState<Row[]>([blank()]);
  const set = (i: number, k: string, v: string) => setRows(rows.map((r, j) => (j === i ? { ...r, [k]: v } : r)));
  const entered = new Set(rows.flatMap((r) => QUICK_FIELDS.filter((f) => r[f.code]).map((f) => f.code))).size;
  const ready = rows.some((r) => QUICK_FIELDS.some((f) => r[f.code]));
  return (
    <div>
      <div className="tablewrap"><table>
        <thead><tr><th>Group</th>{QUICK_FIELDS.map((f) => <th key={f.code}>{f.label}</th>)}<th /></tr></thead>
        <tbody>{rows.map((r, i) => (
          <tr key={i} style={{ cursor: "default" }}>
            <td><input type="text" aria-label={`Group, person ${i + 1}`} value={r.cluster} maxLength={12} style={{ width: 64 }} onChange={(e) => set(i, "cluster", e.target.value)} /></td>
            {QUICK_FIELDS.map((f) => <td key={f.code}>{f.kind === "num"
              ? <input type="text" inputMode="numeric" aria-label={`${f.label}, person ${i + 1}`} placeholder={f.ph} value={r[f.code] ?? ""} style={{ width: 96 }}
                  onChange={(e) => { const v = e.target.value.replace(/[^\d]/g, ""); set(i, f.code, v === "" ? "" : String(Math.min(f.max ?? 9999, Number(v)))); }} />
              : <select aria-label={`${f.label}, person ${i + 1}`} value={r[f.code] ?? ""} onChange={(e) => set(i, f.code, e.target.value)}><option value="">–</option>{f.opts!.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>}</td>)}
            <td><button className="small" disabled={rows.length === 1} aria-label={`Remove person ${i + 1}`} onClick={() => setRows(rows.filter((_, j) => j !== i))}>×</button></td>
          </tr>))}</tbody></table></div>
      <div className="tools" style={{ marginTop: 12 }}>
        <button className="small" disabled={rows.length >= 10} onClick={() => setRows([...rows, blank(rows[rows.length - 1]?.cluster || "A")])}>Add person</button>
        <button className="small" onClick={() => setRows([blank()])}>Clear</button>
        <button className="btn primary" disabled={busy || !ready} onClick={() => onScore(quickCsv(rows), entered)}>{busy ? "Scoring…" : "Score"}</button>
        <span className="muted">{entered} of {total} fields entered · up to 10 people</span>
      </div>
    </div>
  );
}
