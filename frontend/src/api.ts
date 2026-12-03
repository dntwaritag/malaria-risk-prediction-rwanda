import { useEffect, useState } from "react";

export type Tier = "Highest" | "High" | "Medium" | "Lower";
export const TIERS: Tier[] = ["Highest", "High", "Medium", "Lower"];
export interface Cluster { cluster: number | string; risk_score: number; rank: number; tier: Tier }
export interface ClustersResp { note: string; generated: string; clusters: Cluster[] }
export interface ModelCard {
  name: string; version: string; model: string; task: string;
  training_data: { source: string; n: number; positives: number };
  input_features: string[]; cluster_mean_features: string[]; model_inputs: string[];
  evaluation: { protocol: string; pr_auc_mean: number; pr_auc_sd: number; roc_auc_mean: number; lift_top20: number; baseline_pr_auc: number; events_per_variable: number };
  limitations: string[];
}
export interface Metric { mean: number; sd: number }
export interface ModelRow { pr_auc: Metric; roc_auc: Metric; lift_top20: Metric; top20_recall: Metric; epv: number | null; runs_pr_auc: number[] }
export interface Research {
  survey: { name: string; period: string; n: number; positives: number; clusters: number; clusters_with_positive: number; prevalence_pct: number; rows_without_valid_test: number; rows_total: number; target: string };
  headline: ModelCard["evaluation"];
  repeated_cv: { protocol: string; baseline_pr_auc: number; configs: Record<string, Record<string, ModelRow>> };
  holdout: { split: Record<string, number>; baseline_pr_auc: number; note: string };
  pooled_holdout: Record<string, Record<string, { pr_auc: number; roc_auc: number; lift_top20pct: number }>>;
  transfer_2017_to_2023: { train: { n: number; positives: number }; test: { n: number; positives: number }; models: Record<string, { pr_auc: number; roc_auc: number }> };
  survey_round_shift: { domain_auc: number; n_2023: number; n_2017: number };
  cluster_analysis: {
    clusters: number; clusters_with_positive: number; positives: number; top1_share: number; top3_share: number;
    by_province: { hv024: number; size: number; sum: number; mean: number }[];
    by_age_group: { g: string; size: number; sum: number; mean: number }[];
    cluster_level_model: Record<string, { auc_mean: number; auc_sd: number; ap_mean: number; baseline_ap: number; spearman_with_prevalence: number }>;
  };
  target_importance: { feature: string; mi: number; abs_r: number }[];
  pca: { n_features: number; k90: number; k95: number; first_eigenvalues: number[]; first_variance_ratios: number[] };
  target_train: { n: number; positives: number; prevalence_pct: number; imbalance_ratio: number };
  missingness: Record<string, { count: number; pct: number }>;
  coefficients: { feature: string; coef: number }[];
  limitations: string[];
}
export interface Summary {
  survey: { period: string; n: number; positives: number; prevalence_pct: number; clusters: number; clusters_with_positive: number };
  evaluation: { pr_auc_mean: number; pr_auc_sd: number; baseline_pr_auc: number; times_baseline: number; n_repeats: number; roc_auc_mean: number; lift_top20: number };
}
export interface ScoreResp {
  n: number; scores_are_relative: boolean;
  results: { index: number; cluster: string; risk_score: number; percentile?: number | null }[];
  clusters: { cluster: string; mean_risk: number; n: number; rank: number }[];
  ignored_fields: string[]; missing_features: string[]; missing_share?: number; quality_warning?: string | null;
}

let adminToken = "";
try { adminToken = sessionStorage.getItem("ml-admin") ?? ""; } catch { /* storage unavailable */ }
export const getAdminToken = () => adminToken;
export function setAdminToken(t: string) {
  adminToken = t;
  try { t ? sessionStorage.setItem("ml-admin", t) : sessionStorage.removeItem("ml-admin"); } catch { /* storage unavailable */ }
}
const adminHeaders = (): HeadersInit => (adminToken ? { "X-Admin-Token": adminToken } : {});

export async function adminFetch(url: string): Promise<Response> {
  return fetch(url, { headers: adminHeaders() });
}

async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url, { headers: url.startsWith("/api/research") || url.startsWith("/api/admin") ? adminHeaders() : {} });
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail ?? detail; } catch { /* keep status text */ }
    throw new Error(`${r.status}: ${detail}`);
  }
  return r.json() as Promise<T>;
}

export interface Loaded<T> { data: T | null; error: string | null; loading: boolean }
export function useApi<T>(url: string): Loaded<T> {
  const [s, setS] = useState<Loaded<T>>({ data: null, error: null, loading: true });
  useEffect(() => {
    let live = true;
    getJson<T>(url).then(
      (data) => live && setS({ data, error: null, loading: false }),
      (e: Error) => live && setS({ data: null, error: e.message, loading: false }),
    );
    return () => { live = false; };
  }, [url]);
  return s;
}

export const useClusters = () => useApi<ClustersResp>("/api/clusters");
export const useModel = () => useApi<ModelCard>("/api/model");
export const useResearch = () => useApi<Research>("/api/research");
export const useHealth = () => useApi<{ status: string; model_loaded: boolean }>("/health");

export async function scoreCsv(file: File): Promise<ScoreResp> {
  const body = new FormData();
  body.append("file", file);
  const r = await fetch("/api/score/csv", { method: "POST", body });
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail ?? detail; } catch { /* ignore */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return r.json();
}

export function downloadCsv(name: string, rows: (string | number)[][]) {
  const text = rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  URL.revokeObjectURL(url);
}

export const fmt = (n: number, d = 3) => n.toFixed(d);
export const pct = (n: number, d = 1) => `${(n * 100).toFixed(d)}%`;
export const REPO = "https://github.com/dntwaritag/malaria-risk-prediction-rwanda";
export const useSummary = () => useApi<Summary>("/api/summary");
