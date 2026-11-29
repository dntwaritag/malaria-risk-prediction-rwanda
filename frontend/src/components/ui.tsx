import { useState, type ReactNode } from "react";

export function Info({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <span className="hint">
      <button type="button" aria-label="What does this mean?" aria-expanded={open} onClick={() => setOpen(!open)}
        onBlur={() => setOpen(false)} onMouseEnter={() => setOpen(true)} onMouseLeave={() => setOpen(false)}>i</button>
      {open && <span role="tooltip" className="tip">{text}</span>}
    </span>
  );
}

export function Kpi({ label, value, sub, info, tone }: { label: string; value: ReactNode; sub?: string; info: string; tone?: "warn" | "ok" }) {
  return (
    <div className={`kpi ${tone ?? ""}`}>
      <div className="kpi-label">{label}<Info text={info} /></div>
      <div className="kpi-value">{value}</div>
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  );
}

export function Panel({ title, sub, actions, children, id }: { title: string; sub?: string; actions?: ReactNode; children: ReactNode; id?: string }) {
  return (
    <section className="panel" id={id}>
      <header className="panel-head">
        <div><h3>{title}</h3>{sub && <p className="muted">{sub}</p>}</div>
        {actions && <div className="actions">{actions}</div>}
      </header>
      {children}
    </section>
  );
}

export function Notice({ tone = "info", title, children }: { tone?: "info" | "warn"; title: string; children: ReactNode }) {
  return <div className={`notice ${tone}`} role="note"><strong>{title}</strong><div>{children}</div></div>;
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="empty"><strong>{title}</strong><div className="muted">{children}</div></div>;
}

export function Loading({ what }: { what: string }) { return <div className="empty" aria-busy="true"><span className="spinner" aria-hidden />Loading {what}…</div>; }

export function TierBadge({ tier }: { tier: string }) {
  const sym = { Highest: "▲▲", High: "▲", Medium: "●", Lower: "▽" }[tier] ?? "";
  return <span className={`badge t-${tier}`}><span aria-hidden>{sym}</span> {tier}</span>;
}

export function Tabs<T extends string>({ value, onChange, items }: { value: T; onChange: (v: T) => void; items: { id: T; label: string }[] }) {
  return (
    <div className="tabs" role="tablist">
      {items.map((i) => (
        <button key={i.id} role="tab" aria-selected={value === i.id} className={value === i.id ? "on" : ""} onClick={() => onChange(i.id)}>{i.label}</button>
      ))}
    </div>
  );
}

export function useFullscreen() {
  const toggle = (el: HTMLElement | null) => {
    if (!el) return;
    if (document.fullscreenElement) void document.exitFullscreen(); else void el.requestFullscreen?.();
  };
  return toggle;
}
