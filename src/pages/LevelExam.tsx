// A level exam: ten questions from the level's quizzes, checked together, then two coding exercises
// run against their tests. 100% passes the level and opens the next one. Every answer is explained.
import { useEffect, useState } from "react";
import Exercise from "../components/Exercise.tsx";
import Markdown from "../components/Markdown.tsx";
import { CODING, draw, levelKey, lessonsOfStage, loadPool, type PoolExercise, type PoolQuestion, QUESTIONS, STAGES, type Stage, stageOpen } from "../lib/levels.ts";
import { passLevel, useProgress } from "../lib/progress.ts";

interface Saved { qs: string[]; ex: string[]; answers: Record<string, number>; checked: boolean }
const KEY = (n: number) => `ml-atlas:exam:${n}`;
const read = (n: number): Saved | null => {
  try { return JSON.parse(localStorage.getItem(KEY(n)) ?? "null"); } catch { return null; }
};
const write = (n: number, s: Saved) => {
  try { localStorage.setItem(KEY(n), JSON.stringify(s)); } catch { /* private mode: kept for this visit */ }
};

type Pool = { questions: PoolQuestion[]; exercises: PoolExercise[] };

export default function LevelExam({ stage }: { stage: Stage }) {
  const p = useProgress();
  const [all, setAll] = useState<Pool | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => { loadPool(stage).then(setAll, () => setFailed(true)); }, [stage]);
  if (!stageOpen(p.levels, stage.n)) return <Locked stage={stage} />;
  if (!all) return <main id="main" className="page narrow"><p className="muted" role="status">{failed ? "The exam could not be loaded. Check your connection and reload the page." : "Loading the exam…"}</p></main>;
  return <Exam stage={stage} all={all} />;
}

function Exam({ stage, all }: { stage: Stage; all: Pool }) {
  const p = useProgress();
  const fresh = (): Saved => ({ qs: draw(all.questions, QUESTIONS).map((q) => q.key), ex: draw(all.exercises, CODING).map((e) => e.key), answers: {}, checked: false });
  const [saved, setSaved] = useState<Saved>(() => {
    const s = read(stage.n);
    const valid = s && s.qs.every((k) => all.questions.some((q) => q.key === k)) && s.ex.every((k) => all.exercises.some((e) => e.key === k));
    return valid ? s! : fresh();
  });
  useEffect(() => write(stage.n, saved), [stage.n, saved]);
  useEffect(() => { document.title = `Level ${stage.n} exam · ML Atlas`; return () => { document.title = "ML Atlas"; }; }, [stage.n]);

  const qs = saved.qs.map((k) => all.questions.find((q) => q.key === k)!);
  const exs = saved.ex.map((k) => all.exercises.find((e) => e.key === k)!);
  const right = qs.filter((q) => q.q.options[saved.answers[q.key]]?.correct).length;
  const codeDone = exs.filter((e) => p.passed[e.key]).length;
  const passed = !!p.levels[levelKey(stage.n)];
  const perfect = saved.checked && right === qs.length && codeDone === exs.length;
  useEffect(() => { if (perfect) passLevel(levelKey(stage.n)); }, [perfect, stage.n]);
  const next = STAGES.find((s) => s.n === stage.n + 1);

  return (
    <main id="main" tabIndex={-1} className="page narrow exam">
      <p className="crumbs"><a href="#/">Curriculum</a> / Level {stage.n}</p>
      <h1>Level {stage.n} exam: {stage.title}</h1>
      <p className="lede">
        {QUESTIONS} questions drawn from the level's quizzes and {CODING} of its coding exercises. You pass with 100%{next ? `, which opens Level ${next.n}` : ""}.
        Every answer comes with its explanation, and a retry gives you new questions.
      </p>
      <p className={`exam-status ${passed || perfect ? "good" : ""}`} role="status">
        <strong>{passed || perfect ? "✓ Passed with 100%" : saved.checked ? `${right} of ${qs.length} questions right, ${codeDone} of ${exs.length} exercises passed` : "Not passed yet"}</strong>
      </p>

      <section className="quiz exam-part" aria-labelledby="eq-h">
        <h2 id="eq-h">Part 1: questions</h2>
        {qs.map((item, i) => {
          const chosen = saved.answers[item.key];
          return (
            <fieldset key={item.key} className="question">
              <legend><span className="qn">{i + 1}.</span> <Markdown text={item.q.q} inline /></legend>
              <p className="muted small">from <a href={`#/lesson/${item.lesson.id}`}>{item.lesson.title}</a></p>
              {item.q.options.map((o, j) => {
                const cls = !saved.checked ? "" : o.correct ? "right" : j === chosen ? "wrong" : "";
                return (
                  <label key={j} className={`option ${cls}`}>
                    <input type="radio" name={`exam-${item.key}`} checked={chosen === j} disabled={saved.checked} onChange={() => setSaved({ ...saved, answers: { ...saved.answers, [item.key]: j } })} />
                    <Markdown text={o.text} inline />
                    {saved.checked && o.correct && <span className="tag">correct answer</span>}
                    {saved.checked && j === chosen && !o.correct && <span className="tag">your answer</span>}
                  </label>
                );
              })}
              {saved.checked && (
                <div className={`why ${item.q.options[chosen]?.correct ? "good" : "bad"}`}>
                  <strong>{item.q.options[chosen]?.correct ? "Right." : "Not quite."}</strong> <Markdown text={item.q.why} inline />
                </div>
              )}
            </fieldset>
          );
        })}
        <p className="exam-actions">
          {saved.checked ? (
            !perfect && !passed && <button className="btn" onClick={() => setSaved(fresh())}>Try again with new questions</button>
          ) : (
            <button className="btn primary" disabled={Object.keys(saved.answers).length < qs.length} onClick={() => setSaved({ ...saved, checked: true })}>
              Check answers ({Object.keys(saved.answers).length} of {qs.length} answered)
            </button>
          )}
        </p>
      </section>

      <section className="exam-part" aria-labelledby="ec-h">
        <h2 id="ec-h">Part 2: coding</h2>
        <p>Write the code and press <em>Check</em> to run the tests. Hints and the solution are there if you need them.</p>
        {exs.map((e, i) => (
          <div key={e.key}>
            <p className="muted small">Exercise {i + 1}, from <a href={`#/lesson/${e.lesson.id}`}>{e.lesson.title}</a></p>
            <Exercise ex={e.ex} lesson={e.lesson.id} n={i + 1} />
          </div>
        ))}
      </section>
      {(passed || perfect) && next && (
        <p className="exam-next"><a className="btn primary big" href={`#/lesson/${lessonsOfStage(next)[0]?.id ?? ""}`}>Start Level {next.n}: {next.title}</a></p>
      )}
    </main>
  );
}

export function Locked({ stage }: { stage: Stage }) {
  const before = STAGES.find((s) => s.n === stage.n - 1)!;
  return (
    <main id="main" tabIndex={-1} className="page narrow locked">
      <h1><span aria-hidden="true">🔒 </span>Level {stage.n} is locked</h1>
      <p className="lede">Level {stage.n} ({stage.title}) opens when you pass the Level {before.n} exam with 100%. Already know the material? Take the exam now; it is the only key.</p>
      <p className="intro-row">
        <a className="btn primary" href={`#/level/${before.n}`}>Take the Level {before.n} exam</a>
        <a className="btn" href="#/">Back to the curriculum</a>
      </p>
    </main>
  );
}
