// English and Indonesian. The choice is kept per browser; on a first visit it follows codepedia's
// choice (same origin), then the browser's language. Changing it re-renders the whole app.
import { useSyncExternalStore } from "react";

export type Locale = "en" | "id";

function initial(): Locale {
  try {
    const saved = localStorage.getItem("ml-atlas:locale") ?? localStorage.getItem("codepedia:locale");
    if (saved === "en" || saved === "id") return saved;
  } catch { /* private mode */ }
  return navigator.language?.toLowerCase().startsWith("id") ? "id" : "en";
}

let current: Locale = initial();
document.documentElement.lang = current;
const listeners = new Set<() => void>();

export const getLocale = () => current;
export function setLocale(l: Locale) {
  if (l === current) return;
  current = l;
  document.documentElement.lang = l;
  try { localStorage.setItem("ml-atlas:locale", l); } catch { /* ignore */ }
  listeners.forEach((f) => f());
}
export const useLocale = () => useSyncExternalStore((f) => { listeners.add(f); return () => listeners.delete(f); }, () => current);

/** The text for the current language: tr("Next", "Berikutnya"). */
export const tr = (en: string, id: string) => (current === "id" ? id : en);
/** "1 exercise" / "2 exercises"; Indonesian has no plural ending. */
export const plural = (n: number, en: string, enMany: string, id: string) => (current === "id" ? `${n} ${id}` : `${n} ${n === 1 ? en : enMany}`);
