// Every named formula from the lessons on one page, grouped by part, searchable.
import { useMemo, useState } from "react";
import { tr } from "../lib/i18n.ts";
import { formulas, lessonById, TRACKS } from "../content.ts";
import { tex } from "../lib/markdown.ts";

export default function Formulas() {
  const [q, setQ] = useState("");
  const FORMULAS = useMemo(formulas, []);
  const shown = useMemo(() => {
    const w = q.toLowerCase().trim();
    return w ? FORMULAS.filter((f) => (f.label + " " + lessonById.get(f.lesson)!.title).toLowerCase().includes(w)) : FORMULAS;
  }, [q, FORMULAS]);
  return (
    <main id="main" tabIndex={-1} className="page">
      <header className="page-head">
        <h1>{tr("Formula sheet", "Lembar rumus")}</h1>
        <p className="lede">{tr(`All ${FORMULAS.length} formulas from the lessons. Each links back to where it is derived and used.`, `Semua ${FORMULAS.length} rumus dari pelajaran. Masing-masing bertaut ke tempat rumus itu diturunkan dan dipakai.`)}</p>
        <input type="search" className="filter" placeholder={tr("Filter, for example: loss, gradient, attention", "Saring, misalnya: loss, gradient, attention")} aria-label={tr("Filter formulas", "Saring rumus")}
               value={q} onChange={(e) => setQ(e.target.value)} />
      </header>
      {shown.length === 0 && <p className="muted">{tr(`No formula matches “${q}”. Try a shorter word.`, `Tidak ada rumus yang cocok dengan “${q}”. Coba kata yang lebih pendek.`)}</p>}
      {TRACKS.map((t) => {
        const fs = shown.filter((f) => lessonById.get(f.lesson)!.track === t.id);
        if (!fs.length) return null;
        return (
          <section key={t.id} className="f-group">
            <h2>{t.title}</h2>
            <dl className="f-list">
              {fs.map((f) => (
                <div key={f.lesson + f.label} className="f-item">
                  <dt>{f.label}<a href={`#/lesson/${f.lesson}`}>{lessonById.get(f.lesson)!.title}</a></dt>
                  <dd dangerouslySetInnerHTML={{ __html: tex(f.tex, true) }} />
                </div>
              ))}
            </dl>
          </section>
        );
      })}
    </main>
  );
}
