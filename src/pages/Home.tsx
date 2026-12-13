// The curriculum: every track and lesson, with what this learner has finished.
import { exercisesOf, LESSONS, lessonsOf, PROJECTS, projectKey, TOTAL_EXERCISES, TRACKS } from "../content.ts";
import type { LessonMeta } from "../content.ts";
import { dueReviews, useProgress } from "../lib/progress.ts";
import Level from "../components/Level.tsx";
import PathPanel from "../components/PathPanel.tsx";
import { CODING, levelKey, QUESTIONS, STAGES, stageOpen } from "../lib/levels.ts";

export function lessonState(l: LessonMeta, p: ReturnType<typeof useProgress>): "done" | "started" | "new" {
  const ex = exercisesOf(l);
  if (ex.length && ex.every((e) => p.passed[`${l.id}/${e.id}`])) return "done";
  return p.visited[l.id] ? "started" : "new";
}

export default function Home() {
  const p = useProgress();
  const passed = Object.keys(p.passed).filter((k) => !k.startsWith("project-")).length;
  const last = Object.entries(p.visited).sort((a, b) => b[1] - a[1])[0]?.[0];
  const resume = LESSONS.find((l) => l.id === last);
  const minutes = LESSONS.reduce((n, l) => n + l.minutes, 0);
  const due = dueReviews(p).length;

  return (
    <main id="main" tabIndex={-1} className="page home">
      <section className="intro">
        <h1>Machine learning, worked out by hand.</h1>
        <p className="lede">
          {LESSONS.length} lessons from vectors and gradients to Transformers, diffusion and reinforcement learning.
          Each one explains the idea, derives the formulas, and asks you to implement it in Python with NumPy.
          Your code runs and is tested right here in the browser, on your own computer.
        </p>
        <div className="intro-row">
          {resume
            ? <a className="btn primary big" href={`#/lesson/${resume.id}`}>Continue: {resume.title}</a>
            : <a className="btn primary big" href={`#/lesson/${LESSONS[0].id}`}>Start with {LESSONS[0].title}</a>}
          <p className="muted">
            {passed} of {TOTAL_EXERCISES} exercises passed · about {Math.round(minutes / 60)} hours in total
          </p>
        </div>
        {due > 0 && (
          <p className="review-due">
            <strong>{due} question{due === 1 ? "" : "s"} to review.</strong> You missed {due === 1 ? "it" : "them"} in a lesson; a quick second try makes it stick.{" "}
            <a className="btn" href="#/review">Review now</a>
          </p>
        )}
      </section>

      <PathPanel />

      <ol className="stages">
        {STAGES.map((st) => {
          const open = stageOpen(p.levels, st.n);
          const done = !!p.levels[levelKey(st.n)];
          return (
          <li key={st.n} className={`stage${open ? "" : " locked"}`} aria-labelledby={`stage-${st.n}`}>
            <header className="stage-head">
              <h2 id={`stage-${st.n}`}>
                {!open && <span aria-hidden="true">🔒 </span>}Level {st.n}: {st.title}{done && <span className="tick"> ✓</span>}
              </h2>
              <p>{st.blurb}{!open && ` Opens when you pass the Level ${st.n - 1} exam.`}</p>
            </header>
                <ol className="tracks">
                  {TRACKS.filter((t) => st.tracks.includes(t.id)).map((t) => {
                    const ti = TRACKS.indexOf(t);
              const ls = lessonsOf(t.id);
              const done = ls.filter((l) => lessonState(l, p) === "done").length;
              return (
                <li key={t.id} className="track" id={`track-${t.id}`}>
                  <div className="track-head">
                    <span className="track-n">Part {ti + 1}</span>
                    <h3>{t.title}</h3>
                    <p>{t.blurb}</p>
                    <p className="small muted">{done} of {ls.length} lessons finished</p>
                  </div>
                  <ol className="lesson-list">
                    {ls.map((l) => {
                      const st = lessonState(l, p);
                      const ex = exercisesOf(l).length;
                      return (
                        <li key={l.id} className={st}>
                          <a href={`#/lesson/${l.id}`}>
                            <span className="state" aria-label={st === "done" ? "finished" : st === "started" ? "started" : "not started"}>
                              {st === "done" ? "✓" : ""}
                            </span>
                            <span className="l-main">
                              <strong>{l.title}</strong>
                              <span className="l-sum">{l.summary}</span>
                            </span>
                            <span className="l-meta">
                              <Level level={l.level} />
                              <span>{l.minutes} min · {ex} exercise{ex === 1 ? "" : "s"}</span>
                            </span>
                          </a>
                        </li>
                      );
                    })}
                  </ol>
                </li>
              );
            })}
                </ol>
            <ProjectCard n={st.n} open={open} />
            <div className={`level-card${done ? " passed" : ""}`}>
              <p><strong>Level {st.n} exam</strong> <span className="small muted">· {QUESTIONS} questions and {CODING} exercises from this level, pass with 100%</span></p>
              {open
                ? <a className={`btn${done ? "" : " primary"}`} href={`#/level/${st.n}`}>{done ? "✓ Passed, take it again" : `Take the Level ${st.n} exam`}</a>
                : <a className="btn" href={`#/level/${st.n - 1}`}>Take the Level {st.n - 1} exam first</a>}
            </div>
          </li>
          );
        })}
      </ol>
    </main>
  );
}

function ProjectCard({ n, open }: { n: number; open: boolean }) {
  const p = useProgress();
  const pr = PROJECTS.find((x) => x.stage === n);
  if (!pr) return null;
  const done = pr.exercises.filter((e) => p.passed[`${projectKey(pr)}/${e.id}`]).length;
  const all = done === pr.exercises.length;
  return (
    <div className={`project-card${all ? " passed" : ""}`}>
      <p>
        <strong>{pr.title}</strong>{all && <span className="tick"> ✓</span>}
        <span className="small muted"> · {pr.summary}</span>
      </p>
      <p className="small muted">{pr.exercises.length} steps · {pr.minutes} min{done > 0 && !all ? ` · ${done} of ${pr.exercises.length} passed` : ""}</p>
      {open && <a className="btn" href={`#/project/${n}`}>{all ? "Open the project" : done ? "Continue the project" : "Start the project"}</a>}
    </div>
  );
}
