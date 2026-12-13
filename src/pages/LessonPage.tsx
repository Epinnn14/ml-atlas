import { useEffect, useState } from "react";
import type { Lesson } from "../lib/lesson.ts";
import { type LessonMeta, lessonsOf, loadLesson, neighbours, TRACKS } from "../content.ts";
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
      <p className="muted" role="status">{failed ? "This lesson could not be loaded. Check your connection and reload the page." : "Loading the lesson…"}</p>
    </main>
  );
  return <LessonPage lesson={lesson} />;
}

function LessonPage({ lesson }: { lesson: Lesson }) {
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
      <nav className="side" aria-label={`${track.title} lessons`}>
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
          <p className="crumbs"><a href="#/">Curriculum</a> / {track.title}</p>
          <h1>{lesson.title}</h1>
          <p className="lede">{lesson.summary}</p>
          <p className="meta"><Level level={lesson.level} /> <span>{lesson.minutes} min</span> <span>{exercises.length} exercises</span></p>
          <PythonLinks lesson={lesson.id} />
        </header>
        {lesson.blocks.map((b, i) =>
          b.type === "md" ? <Markdown key={i} text={b.text} />
          : b.type === "exercise" ? <Exercise key={b.id} ex={b} lesson={lesson.id} n={++exN} />
          : b.type === "viz" ? <Viz key={`viz-${i}`} name={b.name} params={b.params} />
          : <Quiz key={b.id} quiz={b} />)}
        <section className={`level-card${p.levels[levelKey(stage.n)] ? " passed" : ""}`} aria-label={`Level ${stage.n} exam`}>
          <p><strong>Level {stage.n} exam: {stage.title}</strong></p>
          <p className="small muted">
            Ten questions from this level's quizzes and two of its exercises; 100% {stage.n < 3 ? `opens Level ${stage.n + 1}` : "completes the course"}.
            {lastOfStage && !p.levels[levelKey(stage.n)] ? " You have reached the end of this level: this is a good moment." : ""}
          </p>
          <a className={`btn${p.levels[levelKey(stage.n)] ? "" : " primary"}`} href={`#/level/${stage.n}`}>{p.levels[levelKey(stage.n)] ? "✓ Passed, take it again" : `Take the Level ${stage.n} exam`}</a>
        </section>
        <nav className="pager" aria-label="Next and previous lesson">
          {prev ? <a href={`#/lesson/${prev.id}`} className="prev"><span>Previous</span>{prev.title}</a> : <span />}
          {next ? <a href={`#/lesson/${next.id}`} className="next"><span>Next</span>{next.title}</a> : <span />}
        </nav>
      </main>

      <aside className="toc" aria-label="On this page">
        <p className="toc-h">On this page</p>
        <ul>
          {lesson.headings.map((h) => <li key={h.id}><button onClick={() => jump(h.id)}>{h.text}</button></li>)}
        </ul>
        {exercises.length > 0 && <>
          <p className="toc-h">Exercises</p>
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
