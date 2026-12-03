import { useEffect, useState } from "react";
import { adminFetch } from "../api";

/** Loads an admin-only figure with the token header and shows it from a blob URL. */
export function useAdminFigure(name: string): string | null {
  const [src, setSrc] = useState<string | null>(null);
  useEffect(() => {
    let url: string | null = null, live = true;
    adminFetch(`/api/admin/figures/${name}`).then((r) => (r.ok ? r.blob() : Promise.reject(new Error(String(r.status)))))
      .then((b) => { if (live) { url = URL.createObjectURL(b); setSrc(url); } }, () => live && setSrc(null));
    return () => { live = false; if (url) URL.revokeObjectURL(url); };
  }, [name]);
  return src;
}

export function AdminImg({ name, ...rest }: { name: string } & Omit<React.ImgHTMLAttributes<HTMLImageElement>, "src">) {
  const src = useAdminFigure(name);
  return src ? <img src={src} {...rest} /> : <div className="muted" style={{ minHeight: 80 }}>Loading figure…</div>;
}
