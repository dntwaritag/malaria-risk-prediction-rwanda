import { useEffect, useRef, useState, type ReactNode } from "react";
import { REPO, TIERS, useClusters, useResearch, type Cluster } from "../api";
import { Logo } from "../App";
import { TIER_COLOR } from "../components/Chart";
import { Empty, Notice } from "../components/ui";

const P = (n: string) => `${import.meta.env.BASE_URL}photos/${n}.jpg`;

function Photo({ n, alt, cap, ratio, className = "" }: { n: string; alt: string; cap?: string; ratio?: string; className?: string }) {
  return (
    <figure className={`photo ${className}`}>
      <img src={P(n)} alt={alt} loading="lazy" decoding="async" style={ratio ? { aspectRatio: ratio } : undefined} />
      {cap && <figcaption>{cap}</figcaption>}
    </figure>
  );
}

function reduced() { return matchMedia("(prefers-reduced-motion: reduce)").matches || document.documentElement.dataset.motion === "off"; }

function Counter({ to, decimals = 0, suffix = "" }: { to: number; decimals?: number; suffix?: string }) {
  const [v, setV] = useState(0);
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    if (reduced()) { setV(to); return; }
    let raf = 0;
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return;
      io.disconnect();
      const t0 = performance.now();
      const tick = (t: number) => { const p = Math.min(1, (t - t0) / 1200); setV(to * (1 - Math.pow(1 - p, 3))); if (p < 1) raf = requestAnimationFrame(tick); };
      raf = requestAnimationFrame(tick);
    });
    if (ref.current) io.observe(ref.current);
    return () => { io.disconnect(); cancelAnimationFrame(raf); };
  }, [to]);
  return <span ref={ref}>{v.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals })}{suffix}</span>;
}

/** Hero artwork: one dot per survey cluster (170), coloured by the model's tier. Positions are a neutral grid, NOT geography. */
function ClusterMatrix({ rows }: { rows: Cluster[] }) {
  const cols = 17, size = 22;
  return (
    <figure style={{ margin: 0 }}>
      <svg viewBox={`0 0 ${cols * size + 8} ${Math.ceil(rows.length / cols) * size + 8}`} role="img" aria-label="170 anonymised clusters by risk tier. Positions are not geographic.">
        {rows.map((r, i) => (
          <circle key={String(r.cluster)} cx={(i % cols) * size + size / 2 + 4} cy={Math.floor(i / cols) * size + size / 2 + 4} r={8 - (i % 3 === 0 ? 0.5 : 0)} fill={TIER_COLOR[r.tier]} opacity={0.92}>
            <title>{`Cluster ${r.cluster}: rank ${r.rank}, ${r.tier} tier`}</title>
          </circle>
        ))}
      </svg>
      <figcaption className="muted" style={{ marginTop: 8 }}>
        {TIERS.map((t) => <span key={t} style={{ marginRight: 14 }}><span style={{ color: TIER_COLOR[t] }}>●</span> {t}</span>)}
        <br />One dot per survey cluster, ordered by rank. Illustrative layout: positions carry no geographic meaning.
      </figcaption>
    </figure>
  );
}

const STAGES = [
  { t: "Survey data", d: "Rwanda DHS Malaria Indicator Survey 2023", more: "18,672 people with a valid rapid test (hml35) in 170 clusters, July to December 2023. Inputs: housing, assets, water, nets." },
  { t: "Preprocessing", d: "Leakage-free cleaning", more: "Indicators for structural missingness, transforms for skew, winsorised outliers, encoded categories, collinearity screen. Everything learned is fitted on training data only." },
  { t: "Machine learning", d: "Regularised logistic regression", more: "Class-weighted L2 logistic regression on household features plus five cluster means. Best PR-AUC against Random Forest, LightGBM and XGBoost under cluster-grouped CV." },
  { t: "Risk ranking", d: "Relative scores, not probabilities", more: "Clusters are ranked by average relative score into four tiers (top 20%, to 50%, to 80%, rest). A score of 0.8 is not an 80% chance." },
  { t: "Decision support", d: "Inform, never decide", more: "A planning aid alongside local knowledge. One survey round and only 179 positives mean wide uncertainty." },
];

function Section({ id, title, lead, children }: { id: string; title: string; lead?: string; children: ReactNode }) {
  return <section className="sec" id={id}><div className="sec-head"><h2>{title}</h2>{lead && <p className="muted" style={{ fontSize: "1.02rem" }}>{lead}</p>}</div>{children}</section>;
}

export default function Landing({ controls }: { controls: ReactNode; health?: unknown }) {
  const clusters = useClusters();
  const research = useResearch();
  const [stage, setStage] = useState(0);
  const r = research.data;
  const go = (id: string) => () => { location.hash = `#/app/${id}`; };
  return (
    <>
      <header className="nav-top">
        <a className="brand" href="#/"><Logo /><span className="t">MalariaLens AI</span></a>
        <nav aria-label="Sections">
          <a className="hide-sm" href="#impact" onClick={(e) => { e.preventDefault(); document.getElementById("impact")?.scrollIntoView(); }}>Impact</a>
          <a className="hide-sm" href="#how" onClick={(e) => { e.preventDefault(); document.getElementById("how")?.scrollIntoView(); }}>How it works</a>
          <a className="hide-sm" href="#credibility" onClick={(e) => { e.preventDefault(); document.getElementById("credibility")?.scrollIntoView(); }}>Research</a>
          {controls}
        </nav>
      </header>
      <main id="main">
        <div className="hero">
          <div className="hero-in">
            <div>
              <span className="eyebrow">AI for targeted malaria prevention</span>
              <h1>Making Malaria Prevention More Intelligent.</h1>
              <p className="lead">Household survey data and machine learning to rank where malaria prevention is needed first in Rwanda.</p>
              <div className="cta">
                <a className="btn primary" href="#/app/clusters">Explore Risk Intelligence →</a>
                <a className="btn ghost" href="#/app/library">Discover Our Research</a>
              </div>
              <p className="muted">Based on the 2023 survey. Decision support, not diagnosis.</p>
            </div>
            <figure className="photo hero-photo">
              <img src={P("child")} alt="A young child in a yellow-green striped shirt holds a wooden stick and looks at the camera on a hillside road in rural Rwanda, with villagers gathered behind." decoding="async" fetchPriority="high" />
              <figcaption>Rural Rwanda. Household-level survey data helps planners decide where prevention is needed first.</figcaption>
            </figure>
          </div>
        </div>

        <Section id="impact" title="The research in numbers" lead="Three kinds of number, kept apart. None claims lives saved.">
          {!r ? <Empty title="Results unavailable">{research.error ?? "Loading…"} The numbers below come from the verified evaluation reports served by the API.</Empty> : (
            <>
              <div className="counter-group"><h4>Survey sample (what was measured)</h4>
                <div className="grid g4">
                  <div className="kpi"><div className="kpi-label">People tested</div><div className="kpi-value"><Counter to={r.survey.n} /></div><div className="kpi-sub">valid RDT results, DHS MIS 2023</div></div>
                  <div className="kpi"><div className="kpi-label">Survey clusters</div><div className="kpi-value"><Counter to={r.survey.clusters} /></div><div className="kpi-sub">{r.survey.clusters_with_positive} had at least one positive</div></div>
                  <div className="kpi"><div className="kpi-label">Positive tests</div><div className="kpi-value"><Counter to={r.survey.positives} /></div><div className="kpi-sub">{r.survey.prevalence_pct}% of those tested</div></div>
                </div></div>
              <div className="counter-group"><h4>Model evaluation (how well it ranks, repeated grouped CV)</h4>
                <div className="grid g4">
                  <div className="kpi"><div className="kpi-label">ROC-AUC</div><div className="kpi-value"><Counter to={r.headline.roc_auc_mean} decimals={3} /></div><div className="kpi-sub">ranking ability, not accuracy</div></div>
                  <div className="kpi"><div className="kpi-label">Mean PR-AUC</div><div className="kpi-value"><Counter to={r.headline.pr_auc_mean} decimals={3} /></div><div className="kpi-sub">± {r.headline.pr_auc_sd.toFixed(3)} across repeats</div></div>
                  <div className="kpi"><div className="kpi-label">Versus chance</div><div className="kpi-value">≈<Counter to={r.headline.pr_auc_mean / r.headline.baseline_pr_auc} decimals={0} />×</div><div className="kpi-sub">PR-AUC relative to baseline {r.headline.baseline_pr_auc.toFixed(4)}</div></div>
                  <div className="kpi"><div className="kpi-label">Top-20% lift</div><div className="kpi-value"><Counter to={r.headline.lift_top20} decimals={1} />×</div><div className="kpi-sub">positives found in the top-scored fifth</div></div>
                </div></div>
              <Notice tone="warn" title="Read with care">Only {r.survey.positives} positive tests means wide uncertainty, and the headline is the best of several tested configurations (the others reach about 0.02 to 0.07 PR-AUC). Potential impact is a hypothesis for planners to test, not a result.</Notice>
            </>
          )}
        </Section>

        <Section id="how" title="How it works" lead="Select a stage to see what was actually done in this project.">
          <div className="flow" role="group" aria-label="Pipeline stages">
            {STAGES.map((s, i) => (
              <button key={s.t} aria-expanded={stage === i} onClick={() => setStage(i)}><span className="n">0{i + 1}</span><strong>{s.t}</strong><span className="muted">{s.d}</span></button>
            ))}
          </div>
          <div className="panel flow-detail" aria-live="polite"><h3>{STAGES[stage].t}</h3><p className="muted" style={{ fontSize: ".98rem" }}>{STAGES[stage].more}</p>
            <button className="btn ghost" style={{ marginTop: 8 }} onClick={go("method")}>See the full methodology →</button></div>
        </Section>

        <Section id="human" title="Why it matters" lead="Prevention resources are limited. Ranking where risk concentrates helps decide where to start.">
          <div className="grid g3">
            <article className="card-photo"><Photo n="distribution" ratio="3 / 2" alt="A community health worker in a blue vest hands a bundle of bed nets to a smiling family outside a brick home." /><div><h3>Prevention first</h3><p className="muted">Nets and outreach work best where they are needed most.</p></div></article>
            <article className="card-photo"><Photo n="clinic" ratio="3 / 2" alt="A health worker in a white coat talks with a patient at a clinic desk, with a national malaria case-management guideline on the desk." /><div><h3>Evidence for planners</h3><p className="muted">Survey rankings can complement routine case data.</p></div></article>
            <article className="card-photo"><Photo n="lab" ratio="3 / 2" alt="A laboratory technician in a white coat stands outside the entomology laboratory building." /><div><h3>Honest uncertainty</h3><p className="muted">Every score is relative and uncertain.</p></div></article>
          </div>
        </Section>

        <Section id="ranking" title="From households to a ranking" lead="Each cluster gets an average relative score and one of four tiers. Layout carries no geographic meaning.">
          <div className="split">
            <div className="panel">
              {clusters.data ? <ClusterMatrix rows={clusters.data.clusters} /> : clusters.error
                ? <Empty title="Cluster data unavailable">No cluster scores returned. Start the API with the model files.</Empty>
                : <Empty title="Loading clusters…" />}
            </div>
            <div className="stack">
              <Photo n="mother-baby" ratio="728 / 420" alt="A mother and her baby sleeping together under a white mosquito net." cap="Sleeping under a treated net is one of the most effective protections." />
              <p className="muted">Nets are one of the household signals the model reads. See Insights.</p>
              <div className="cta"><a className="btn ghost" href="#/app/clusters">Open the cluster ranking →</a></div>
            </div>
          </div>
        </Section>

        <Section id="field" title="Prevention in the field" lead="Targeting only helps if something is delivered. Responses a ranking can inform:">
          <div className="strip">
            <Photo n="net-night" ratio="4 / 3" alt="A woman hangs a bed net by a window in a dark room, with light falling through the netting." cap="Hanging a net" />
            <Photo n="drone" ratio="4 / 3" alt="A spraying drone hovering over green vegetation." cap="Larviciding by drone" />
            <Photo n="lab" ratio="4 / 3" alt="Entomology laboratory building." cap="Entomology and surveillance" />
          </div>
          <p className="muted photo-note">Photos are illustrative, from public sources. They show no survey participants and imply no endorsement.</p>
        </Section>

        <Section id="credibility" title="Research credibility" lead="Academic project by Denys Ntwaritaganzwa (MS Engineering AI, CMU Africa).">
          <div className="grid g3">
            <div className="panel"><h3>Data source</h3><p className="muted">Data: Rwanda DHS MIS 2023 (ICF). Records and GPS coordinates are restricted and not shipped.</p></div>
            <div className="panel"><h3>Method</h3><p className="muted">Leakage-free pipeline, cluster-grouped splits, repeated CV. Reproducible from the open repository.</p></div>
            <div className="panel"><h3>Sustainable Development Goal 3</h3><p className="muted">Supports SDG 3.3 (ending the malaria epidemic) as decision support only.</p></div>
          </div>
          <Notice title="No endorsement implied">Independent academic project, not endorsed by CMU, WHO, RBC, the DHS Program or any institution.</Notice>
          <div className="cta"><a className="btn primary" href="#/app/overview">Open the dashboard</a><a className="btn ghost" href={REPO} target="_blank" rel="noreferrer">GitHub repository ↗</a></div>
        </Section>
      </main>
      <footer className="foot">MalariaLens AI is a proposed name for this prototype. Data: DHS Rwanda MIS 2023. Relative scores, not probabilities. Not diagnostic.</footer>
    </>
  );
}
