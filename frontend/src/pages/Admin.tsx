import { Suspense, lazy, useEffect, useState } from "react";
import { adminFetch, getAdminToken, setAdminToken } from "../api";
import { Loading, Notice, Panel, Tabs } from "../components/ui";

const Performance = lazy(() => import("./Performance"));
const Insights = lazy(() => import("./Insights"));
const Method = lazy(() => import("./Method"));
const Library = lazy(() => import("./Library"));

const TABS = [
  { id: "performance", label: "Model Performance" },
  { id: "insights", label: "Data Insights" },
  { id: "method", label: "Methodology" },
  { id: "library", label: "Research Library" },
] as const;
type Tab = (typeof TABS)[number]["id"];
const VIEW = { performance: Performance, insights: Insights, method: Method, library: Library };

export default function Admin() {
  const [state, setState] = useState<"checking" | "locked" | "open" | "disabled">(getAdminToken() ? "checking" : "locked");
  const [input, setInput] = useState("");
  const [msg, setMsg] = useState("");
  const [tab, setTab] = useState<Tab>("performance");

  const check = async (t: string) => {
    setAdminToken(t);
    const r = await adminFetch("/api/admin/check").catch(() => null);
    if (r?.ok) { setState("open"); setMsg(""); return; }
    setAdminToken("");
    if (r?.status === 404) { setState("disabled"); return; }
    setState("locked");
    setMsg(r ? "That token was not accepted." : "Could not reach the service.");
  };
  useEffect(() => { const t = getAdminToken(); if (t) void check(t); }, []);

  if (state === "checking") return <Loading what="admin area" />;
  if (state === "disabled") return <Notice tone="warn" title="Admin area is switched off">No admin token is set on this deployment, so the research pages are not available here.</Notice>;
  if (state === "locked") {
    return (
      <Panel title="Admin sign-in" sub="Research results, figures and reports for the project team.">
        <form onSubmit={(e) => { e.preventDefault(); void check(input.trim()); }} style={{ display: "grid", gap: 10, maxWidth: 380 }}>
          <label htmlFor="adm">Admin token</label>
          <input id="adm" type="password" autoComplete="off" value={input} onChange={(e) => setInput(e.target.value)} />
          <button className="btn primary" type="submit" disabled={!input.trim()}>Open admin area</button>
          {msg && <p role="alert" className="muted">{msg}</p>}
        </form>
      </Panel>
    );
  }
  const View = VIEW[tab];
  return (
    <>
      <Notice title="Admin area">Research detail for the project team. Not part of the public tool. The token is kept for this browser tab only.
        {" "}<button className="small" onClick={() => { setAdminToken(""); setInput(""); setState("locked"); }}>Sign out</button></Notice>
      <Tabs value={tab} onChange={setTab} items={TABS.map((t) => ({ id: t.id, label: t.label }))} />
      <Suspense fallback={<Loading what="page" />}><View /></Suspense>
    </>
  );
}
