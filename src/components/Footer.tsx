// On every page: report a problem with this page, and keep progress in a file.
import { useRef, useState } from "react";
import { tr } from "../lib/i18n.ts";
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
      setNote(tr(`Loaded ${n} saved values. Reloading…`, `${n} data tersimpan dimuat. Memuat ulang…`));
      setTimeout(() => location.reload(), 900);
    } catch (e) {
      setNote(tr(`That file could not be loaded: ${(e as Error).message}.`, `File itu tidak bisa dimuat: ${(e as Error).message}.`));
    }
    if (file.current) file.current.value = "";
  };
  return (
    <footer className="site-foot small muted">
      <p className="foot-row">
        <a href={reportLink(location.hash)} target="_blank" rel="noopener">{tr("Report a problem with this page", "Laporkan masalah di halaman ini")}</a>
        <span>
          {tr("Your progress, here and in codepedia:", "Progresmu, di sini dan di codepedia:")}{" "}
          <button type="button" className="linklike" onClick={downloadProgress}>{tr("save to a file", "simpan ke file")}</button>
          {" · "}
          <button type="button" className="linklike" onClick={() => file.current?.click()}>{tr("load a file", "muat file")}</button>
          <input ref={file} type="file" accept="application/json,.json" hidden onChange={(e) => void load(e.target.files?.[0])} />
        </span>
      </p>
      {note && <p role="status">{note}</p>}
      <p>
        {tr("Progress and your code are saved in this browser only. Python runs locally with Pyodide; nothing you type leaves your computer.", "Progres dan kodemu hanya disimpan di browser ini. Python berjalan di komputermu dengan Pyodide; tidak ada ketikanmu yang keluar dari komputermu.")}{" "}
        <a href={REPO} target="_blank" rel="noopener">{tr("Source on GitHub", "Kode sumber di GitHub")}</a>
      </p>
    </footer>
  );
}
