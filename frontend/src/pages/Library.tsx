import { REPO } from "../api";
import { Notice, Panel } from "../components/ui";

const blob = (p: string) => `${REPO}/blob/main/${p}`;
const DOCS = [
  { t: "Research proposal", d: "Project motivation, objectives and plan.", href: blob("docs/proposal/Proposal_original.pdf"), tag: "PDF" },
  { t: "Technical report (Phase 2)", d: "Preprocessing, modelling and evaluation write-up.", href: blob("docs/report/Assignment3_Phase2.pdf"), tag: "PDF" },
  { t: "Preprocessing strategy report", d: "Data audit and preprocessing decisions.", href: blob("docs/strategy/Preprocessing_Strategy_Report.pdf"), tag: "PDF" },
  { t: "Progress presentation", d: "Animated slide deck summarising results to date.", href: blob("docs/presentation/Malaria_Risk_Progress_Animated.pdf"), tag: "PDF" },
  { t: "Model card", d: "Model, inputs, evaluation and limitations (live from the API).", href: "/api/model", tag: "JSON" },
  { t: "Evaluation reports", d: "Machine-readable evaluation outputs.", href: `${REPO}/tree/main/reports`, tag: "JSON" },
  { t: "Source code", d: "Pipeline, API, tests and deployment templates.", href: REPO, tag: "GitHub" },
  { t: "Interactive API reference", d: "OpenAPI documentation for every endpoint.", href: "/docs", tag: "Swagger" },
];

export default function Library() {
  return (
    <>
      <Notice title="Public-release check">Links go to the public repository. Check your DHS data-use terms before sharing cluster scores widely.</Notice>
      <div className="grid g3">
        {DOCS.map((d) => (
          <a key={d.t} className="panel" href={d.href} target="_blank" rel="noreferrer" style={{ textDecoration: "none", color: "inherit" }}>
            <span className="badge t-Medium">{d.tag}</span><h3 style={{ marginTop: 10 }}>{d.t} ↗</h3><p className="muted">{d.d}</p>
          </a>
        ))}
      </div>
      <Panel title="Beyond the model" sub="Context on how malaria is being tackled in Rwanda.">
        <div className="split">
          <figure className="photo"><img src={`${import.meta.env.BASE_URL}photos/drone-full.jpg`} alt="Infographic with a spraying drone: Rwanda is employing drones against malaria mosquitoes." loading="lazy" /><figcaption>Illustrative infographic (source credit shown on the image). Not produced by this project.</figcaption></figure>
          <p className="muted">Rwanda combines nets, indoor spraying, community case management and some larviciding. This platform only ranks survey clusters; it does not evaluate those interventions.</p>
        </div>
      </Panel>
      <Panel title="Key data source">
        <p className="muted">Rwanda DHS Malaria Indicator Survey 2023 (NISR, Ministry of Health, ICF). Full citation in the report bibliography.</p>
      </Panel>
    </>
  );
}
