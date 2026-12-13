// On every page: report a problem with this page, and keep progress in a file.
import { useRef, useState } from "react";
import { downloadProgress, restoreProgress } from "../lib/progress-file.ts";

export const REPO = "https://github.com/Epinnn14/ml-atlas";

/** A prefilled GitHub issue naming the current page; nothing else about the learner is sent. */
export function reportLink(hash: string) {
  const page = hash || "#/";
  const body = [`Page: ${location.origin}${location.pathname}${page}`, "", "What is wrong or unclear:", "", "", "What I expected:", ""].join("\n");
  return `${REPO}/issues/new?${new URLSearchParams({ title: `Problem on ${page}`, body, labels: "feedback" })}`;
}

export default function Footer() {
  const file = useRef<HTMLInputElement>(null);
  const [note, setNote] = useState("");
  const load = async (f: File | undefined) => {
    if (!f) return;
    try {
      const n = restoreProgress(await f.text());
      setNote(`Loaded ${n} saved values. Reloading…`);
      setTimeout(() => location.reload(), 900);
    } catch (e) {
      setNote(`That file could not be loaded: ${(e as Error).message}.`);
    }
    if (file.current) file.current.value = "";
  };
  return (
    <footer className="site-foot small muted">
      <p className="foot-row">
        <a href={reportLink(location.hash)} target="_blank" rel="noopener">Report a problem with this page</a>
        <span>
          Your progress, here and in codepedia:{" "}
          <button type="button" className="linklike" onClick={downloadProgress}>save to a file</button>
          {" · "}
          <button type="button" className="linklike" onClick={() => file.current?.click()}>load a file</button>
          <input ref={file} type="file" accept="application/json,.json" hidden onChange={(e) => void load(e.target.files?.[0])} />
        </span>
      </p>
      {note && <p role="status">{note}</p>}
      <p>
        Progress and your code are saved in this browser only. Python runs locally with Pyodide; nothing you type leaves your computer.{" "}
        <a href={REPO} target="_blank" rel="noopener">Source on GitHub</a>
      </p>
    </footer>
  );
}
