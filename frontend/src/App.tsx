import { Suspense, lazy, useCallback, useEffect, useMemo, useState } from "react";
import { useHealth } from "./api";
import { Loading } from "./components/ui";

const Landing = lazy(() => import("./pages/Landing"));
const Overview = lazy(() => import("./pages/Overview"));
const Clusters = lazy(() => import("./pages/Clusters"));
const Assess = lazy(() => import("./pages/Assess"));
const Performance = lazy(() => import("./pages/Performance"));
const Insights = lazy(() => import("./pages/Insights"));
const Method = lazy(() => import("./pages/Method"));
const Library = lazy(() => import("./pages/Library"));
const ApiDocs = lazy(() => import("./pages/ApiDocs"));

export const ROUTES = [
  { id: "overview", label: "Overview", icon: "◧", view: Overview, hint: "KPIs and how to read the results" },
  { id: "clusters", label: "Risk Intelligence", icon: "◉", view: Clusters, hint: "Cluster ranking explorer, tiers, search, export" },
  { id: "assess", label: "Risk Assessment", icon: "⇪", view: Assess, hint: "Upload a CSV and rank clusters" },
  { id: "performance", label: "Model Performance", icon: "∿", view: Performance, hint: "Repeated CV, baselines, uncertainty, coefficients" },
  { id: "insights", label: "Data Insights", icon: "▦", view: Insights, hint: "Figures, PCA, mutual information, missingness" },
  { id: "method", label: "Methodology", icon: "⌘", view: Method, hint: "The 12-step pipeline and leakage prevention" },
  { id: "library", label: "Research Library", icon: "▤", view: Library, hint: "Proposal, reports, presentation, model card" },
  { id: "api", label: "API Documentation", icon: "‹›", view: ApiDocs, hint: "Endpoints and examples" },
] as const;

const BANNER: Record<string, { img: string; alt: string }> = {
  overview: { img: "distribution", alt: "Health worker handing bed nets to a family" },
  clusters: { img: "child", alt: "Child on a hillside road in rural Rwanda" },
  assess: { img: "mother-baby", alt: "Mother and baby sleeping under a net" },
  performance: { img: "lab", alt: "Entomology laboratory building" },
  insights: { img: "net-night", alt: "Woman hanging a bed net" },
  method: { img: "clinic", alt: "Health worker consulting a patient at a clinic desk" },
  library: { img: "drone", alt: "Spraying drone over vegetation" },
};

function Banner({ id, label, hint }: { id: string; label: string; hint: string }) {
  const b = BANNER[id];
  if (!b) return null;
  return (
    <div className="banner">
      <img src={`${import.meta.env.BASE_URL}photos/${b.img}.jpg`} alt={b.alt} width="160" height="100" decoding="async" />
      <div><strong>{label}</strong><span className="muted">{hint}</span></div>
    </div>
  );
}

function useHash() {
  const [h, setH] = useState(location.hash);
  useEffect(() => { const f = () => setH(location.hash); addEventListener("hashchange", f); return () => removeEventListener("hashchange", f); }, []);
  return h;
}

function usePref<T extends string>(key: string, initial: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => { try { return (localStorage.getItem(key) as T) || initial; } catch { return initial; } });
  const set = (n: T) => { setV(n); try { localStorage.setItem(key, n); } catch { /* storage unavailable */ } };
  return [v, set];
}

export function Logo({ size = 32 }: { size?: number }) {
  return (
    <svg className="logo" width={size} height={size} viewBox="0 0 64 64" aria-hidden="true">
      <rect width="64" height="64" rx="14" fill="#10243A" /><circle cx="32" cy="32" r="14" fill="none" stroke="#22D3EE" strokeWidth="4" />
      <circle cx="32" cy="32" r="5" fill="#0D9488" /><path d="M32 8v10M32 46v10M8 32h10M46 32h10" stroke="#22D3EE" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

function Palette({ onClose }: { onClose: () => void }) {
  const [q, setQ] = useState("");
  const items = useMemo(() => [{ id: "", label: "Home (landing page)", hint: "Overview of the project" }, ...ROUTES]
    .filter((r) => (r.label + " " + r.hint).toLowerCase().includes(q.toLowerCase())), [q]);
  const go = (id: string) => { location.hash = id ? `#/app/${id}` : "#/"; onClose(); };
  return (
    <div className="palette" onClick={onClose} role="dialog" aria-modal="true" aria-label="Search the platform">
      <div onClick={(e) => e.stopPropagation()}>
        <input autoFocus placeholder="Jump to a page…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Search pages"
          onKeyDown={(e) => { if (e.key === "Escape") onClose(); if (e.key === "Enter" && items[0]) go(items[0].id); }} />
        <ul>{items.map((r) => <li key={r.id || "home"}><button onClick={() => go(r.id)}><span>{r.label}</span><span className="muted">{r.hint}</span></button></li>)}</ul>
      </div>
    </div>
  );
}

export function App() {
  const hash = useHash();
  const [theme, setTheme] = usePref<"light" | "dark">("ml-theme", matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const [motion, setMotion] = usePref<"on" | "off">("ml-motion", "on");
  const [collapsed, setCollapsed] = usePref<"yes" | "no">("ml-collapsed", "no");
  const [open, setOpen] = useState(false);
  const [palette, setPalette] = useState(false);
  const health = useHealth();

  useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  useEffect(() => { document.documentElement.dataset.motion = motion; }, [motion]);
  useEffect(() => {
    const f = (e: KeyboardEvent) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setPalette((p) => !p); } };
    addEventListener("keydown", f); return () => removeEventListener("keydown", f);
  }, []);

  const m = hash.match(/^#\/app\/(\w+)/);
  const route = ROUTES.find((r) => r.id === m?.[1]);
  const closeMenu = useCallback(() => setOpen(false), []);
  useEffect(() => { closeMenu(); window.scrollTo(0, 0); document.title = `${route ? route.label + " · " : ""}MalariaLens AI`; }, [hash, route, closeMenu]);

  const controls = (
    <>
      <button className="small" onClick={() => setPalette(true)} aria-label="Search pages (Ctrl+K)">⌘K Search</button>
      <button className="small" onClick={() => setTheme(theme === "dark" ? "light" : "dark")} aria-pressed={theme === "dark"}>{theme === "dark" ? "☀ Light" : "☾ Dark"}</button>
      <button className="small" onClick={() => setMotion(motion === "on" ? "off" : "on")} aria-pressed={motion === "off"} title="Reduce motion">{motion === "on" ? "Motion on" : "Motion off"}</button>
    </>
  );

  if (!route) {
    return (
      <div className="landing">
        <a className="skip" href="#main">Skip to content</a>
        <Suspense fallback={<Loading what="page" />}><Landing controls={controls} health={health.data} /></Suspense>
        {palette && <Palette onClose={() => setPalette(false)} />}
      </div>
    );
  }
  const View = route.view;
  return (
    <div className={`shell ${collapsed === "yes" ? "collapsed" : ""} ${open ? "open" : ""}`}>
      <a className="skip" href="#main">Skip to content</a>
      <aside className="side" aria-label="Primary">
        <a className="brand" href="#/"><Logo /><span className="t">MalariaLens AI<small>Rwanda · DHS MIS 2023</small></span></a>
        <nav aria-label="Pages" style={{ display: "grid", gap: 2 }}>
          {ROUTES.map((r) => (
            <a key={r.id} className="nav" href={`#/app/${r.id}`} aria-current={r.id === route.id ? "page" : undefined} title={r.label}>
              <span className="ico" aria-hidden>{r.icon}</span><span className="label">{r.label}</span>
            </a>
          ))}
        </nav>
        <div className="spacer" />
        <button className="small" onClick={() => setCollapsed(collapsed === "yes" ? "no" : "yes")} aria-label="Collapse or expand the sidebar">{collapsed === "yes" ? "»" : "« Collapse"}</button>
      </aside>
      <div className="main">
        <header className="top">
          <button className="small menu-btn" onClick={() => setOpen(!open)} aria-label="Open navigation" aria-expanded={open}>☰</button>
          <h1>{route.label}</h1>
          <span className="status" title="Model service status">
            <span className={`dot ${health.data?.model_loaded ? "ok" : health.error ? "bad" : ""}`} />
            {health.data ? (health.data.model_loaded ? "Model loaded" : "Model not loaded") : health.error ? "Service offline" : "Checking…"}
          </span>
          {controls}
        </header>
        <main id="main" className="content" tabIndex={-1}>
          <Banner id={route.id} label={route.label} hint={route.hint} />
          <Suspense fallback={<Loading what={route.label} />}><View /></Suspense>
          <p className="muted">Research and decision support only, not a diagnosis. Scores are relative rankings from the 2023 survey, not infection probabilities and not real-time surveillance.</p>
        </main>
      </div>
      {palette && <Palette onClose={() => setPalette(false)} />}
    </div>
  );
}
