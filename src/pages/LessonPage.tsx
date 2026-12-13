import { useEffect, useState } from "react";
import { plural, tr } from "../lib/i18n.ts";
import type { Lesson } from "../lib/lesson.ts";
import { isTranslated, type LessonMeta, lessonsOf, loadLesson, neighbours, TRACKS } from "../content.ts";
import { useProgress, visit } from "../lib/progress.ts";
import { lessonState } from "./Home.tsx";
import Markdown from "../components/Markdown.tsx";
import Exercise from "../components/Exercise.tsx";
import Quiz from "../components/Quiz.tsx";
import Level from "../components/Level.tsx";
import Viz from "../components/Viz.tsx";
import { levelKey, lessonsOfStage, stageOf, stageOpen } from "../lib/levels.ts";
import { Locked } from "./LevelExam.tsx";
import PythonLinks from "../components/PythonLinks.tsx";

const jump = (id: string) => document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });

export default function LessonRoute({ meta }: { meta: LessonMeta }) {
  const p = useProgress();
  const [lesson, setLesson] = useState<Lesson | null>(null);
  const [failed, setFailed] = useState(false);
  const stage = stageOf(meta);
  const open = stageOpen(p.levels, stage.n);
  useEffect(() => { if (open) loadLesson(meta.id).then(setLesson, () => setFailed(true)); }, [meta.id, open]);
  useEffect(() => { document.title = `${meta.title} · ML Atlas`; return () => { document.title = "ML Atlas"; }; }, [meta.title]);
  if (!open) return <Locked stage={stage} />;
  if (!lesson) return (
    <main id="main" className="page narrow">
      <h1>{meta.title}</h1>
      <p className="muted" role="status">{failed ? tr("This lesson could not be loaded. Check your connection and reload the page.", "Pelajaran ini tidak bisa dimuat. Periksa koneksimu dan muat ulang halaman.") : tr("Loading the lesson…", "Memuat pelajaran…")}</p>
    </main>
  );
  return <LessonPage lesson={lesson} meta={meta} />;
}

function LessonPage({ lesson, meta }: { lesson: Lesson; meta: LessonMeta }) {
  const p = useProgress();
  const track = TRACKS.find((t) => t.id === lesson.track)!;
  const [prev, next] = neighbours(lesson.id);
  useEffect(() => { visit(lesson.id); }, [lesson.id]);

  const stage = stageOf(lesson);
  const lastOfStage = lessonsOfStage(stage).at(-1)?.id === lesson.id;
  let exN = 0;
  const exercises = lesson.blocks.filter((b) => b.type === "exercise");
  return (
    <div className="lesson-layout">
      <nav className="side" aria-label={`${tr("Lessons", "Pelajaran")}: ${track.title}`}>
        <a className="side-track" href={`#/`}>{track.title}</a>
        <ol>
          {lessonsOf(track.id).map((l) => (
            <li key={l.id}>
              <a href={`#/lesson/${l.id}`} aria-current={l.id === lesson.id ? "page" : undefined} className={lessonState(l, p)}>
                {l.title}
              </a>
            </li>
          ))}
        </ol>
      </nav>

      <main id="main" tabIndex={-1} className="lesson">
        <header className="lesson-head">
          <p className="crumbs"><a href="#/">{tr("Curriculum", "Kurikulum")}</a> / {track.title}</p>
          <h1>{lesson.title}</h1>
          <p className="lede">{lesson.summary}</p>
          <p className="meta"><Level level={lesson.level} /> <span>{lesson.minutes} {tr("min", "mnt")}</span> <span>{plural(exercises.length, "exercise", "exercises", "latihan")}</span></p>
          {!isTranslated(meta) && <p className="small muted">Pelajaran ini belum diterjemahkan, jadi tampil dalam bahasa Inggris.</p>}
          <PythonLinks lesson={lesson.id} />
        </header>
        {lesson.blocks.map((b, i) =>
          b.type === "md" ? <Markdown key={i} text={b.text} />
          : b.type === "exercise" ? <Exercise key={b.id} ex={b} lesson={lesson.id} n={++exN} />
          : b.type === "viz" ? <Viz key={`viz-${i}`} name={b.name} params={b.params} />
          : <Quiz key={b.id} quiz={b} />)}
        <section className={`level-card${p.levels[levelKey(stage.n)] ? " passed" : ""}`} aria-label={tr(`Level ${stage.n} exam`, `Ujian Level ${stage.n}`)}>
          <p><strong>{tr(`Level ${stage.n} exam`, `Ujian Level ${stage.n}`)}: {stage.title}</strong></p>
          <p className="small muted">
            {tr(`Ten questions from this level's quizzes and two of its exercises; 100% ${stage.n < 3 ? `opens Level ${stage.n + 1}` : "completes the course"}.`,
                `Sepuluh soal dari kuis level ini dan dua latihannya; nilai 100% ${stage.n < 3 ? `membuka Level ${stage.n + 1}` : "menyelesaikan kursus"}.`)}
            {lastOfStage && !p.levels[levelKey(stage.n)] ? " " + tr("You have reached the end of this level: this is a good moment.", "Kamu sudah sampai di akhir level ini: inilah saat yang tepat.") : ""}
          </p>
          <a className={`btn${p.levels[levelKey(stage.n)] ? "" : " primary"}`} href={`#/level/${stage.n}`}>{p.levels[levelKey(stage.n)] ? tr("✓ Passed, take it again", "✓ Lulus, kerjakan lagi") : tr(`Take the Level ${stage.n} exam`, `Kerjakan ujian Level ${stage.n}`)}</a>
        </section>
        <nav className="pager" aria-label={tr("Next and previous lesson", "Pelajaran sebelumnya dan berikutnya")}>
          {prev ? <a href={`#/lesson/${prev.id}`} className="prev"><span>{tr("Previous", "Sebelumnya")}</span>{prev.title}</a> : <span />}
          {next ? <a href={`#/lesson/${next.id}`} className="next"><span>{tr("Next", "Berikutnya")}</span>{next.title}</a> : <span />}
        </nav>
      </main>

      <aside className="toc" aria-label={tr("On this page", "Di halaman ini")}>
        <p className="toc-h">{tr("On this page", "Di halaman ini")}</p>
        <ul>
          {lesson.headings.map((h) => <li key={h.id}><button onClick={() => jump(h.id)}>{h.text}</button></li>)}
        </ul>
        {exercises.length > 0 && <>
          <p className="toc-h">{tr("Exercises", "Latihan")}</p>
          <ul>
            {exercises.map((e, i) => (
              <li key={e.id}>
                <button onClick={() => jump(`ex-${e.id}`)} className={p.passed[`${lesson.id}/${e.id}`] ? "done" : ""}>
                  {p.passed[`${lesson.id}/${e.id}`] ? "✓ " : `${i + 1}. `}{e.title}
                </button>
              </li>
            ))}
          </ul>
        </>}
      </aside>
    </div>
  );
}
