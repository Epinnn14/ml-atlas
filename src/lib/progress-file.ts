// Saving and loading progress as a file. ml-atlas, codepedia and data-atlas share an origin (epinnn14.github.io),
// so one file holds all three sites. The format is the same as codepedia's src/progress.ts; keep the two in step.
export const PREFIXES = ["codepedia:", "ml-atlas:", "data-atlas:"];

export interface ProgressFile {
  app: "codepedia+ml-atlas";
  version: 2;
  savedAt: string;
  /** full localStorage keys, prefix included */
  data: Record<string, string>;
}

export function collectProgress(storage: Storage = localStorage): ProgressFile {
  const data: Record<string, string> = {};
  for (let i = 0; i < storage.length; i++) {
    const k = storage.key(i);
    if (k && PREFIXES.some((p) => k.startsWith(p))) data[k] = storage.getItem(k) ?? "";
  }
  return { app: "codepedia+ml-atlas", version: 2, savedAt: new Date().toISOString(), data };
}

/** Throws with a short message when the text is not a progress file. Returns how many values were restored. */
export function restoreProgress(text: string, storage: Storage = localStorage): number {
  let file: { app?: unknown; version?: unknown; data?: unknown };
  try { file = JSON.parse(text); } catch { throw new Error("not a JSON file"); }
  const data = file?.data;
  if (typeof data !== "object" || data === null) throw new Error("not a progress file");
  let entries: [string, unknown][];
  if (file.app === "codepedia" && file.version === 1) entries = Object.entries(data).map(([k, v]) => [PREFIXES[0] + k, v]);
  else if (file.app === "codepedia+ml-atlas" && file.version === 2) entries = Object.entries(data).filter(([k]) => PREFIXES.some((p) => k.startsWith(p)));
  else throw new Error("not a progress file");
  const ok = entries.filter((e): e is [string, string] => typeof e[1] === "string");
  for (const [k, v] of ok) storage.setItem(k, v);
  return ok.length;
}

export function downloadProgress() {
  const blob = new Blob([JSON.stringify(collectProgress(), null, 1)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `epinnn14-progress-${new Date().toISOString().slice(0, 10)}.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
