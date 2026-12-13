// Questions answered wrong in a lesson come back here a day later, then after 3 and 7 days,
// until they are answered right three times in a row.
import { useEffect, useState } from "react";
import { tr } from "../lib/i18n.ts";
import { lessonById, loadLesson } from "../content.ts";
import type { QuizQuestion } from "../lib/lesson.ts";
import { dueReviews, reviewAnswer, useProgress } from "../lib/progress.ts";
import Markdown from "../components/Markdown.tsx";

const SESSION = 10;
interface Item { key: string; lesson: string; title: string; q: QuizQuestion }
/** "linear-regression-quiz-2/1" -> the lesson "linear-regression" */
const lessonOf = (key: string) => key.replace(/-quiz-\d+\/\d+$/, "");

export default function Review() {
  const p = useProgress();
  // the questions are fixed when the page opens, so answering does not reshuffle the list
  const [keys] = useState(() => dueReviews(p).filter((k) => lessonById.has(lessonOf(k))).slice(0, SESSION));
  const [items, setItems] = useState<Item[] | null>(null);
  const [chosen, setChosen] = useState<Record<string, number>>({});
  useEffect(() => { document.title = `${tr("Review", "Ulangan")} · ML Atlas`; return () => { document.title = "ML Atlas"; }; }, []);
  useEffect(() => {
    Promise.all(keys.map(async (key) => {
      const l = await loadLesson(lessonOf(key));
      const [quizId, i] = key.split("/");
      const q = l.blocks.find((b) => b.type === "quiz" && b.id === quizId);
      return q && q.type === "quiz" && q.questions[Number(i)] ? { key, lesson: l.id, title: l.title, q: q.questions[Number(i)] } : null;
    })).then((xs) => setItems(xs.filter((x): x is Item => x !== null)), () => setItems([]));
  }, [keys]);

  const pick = (it: Item, j: number) => {
    if (chosen[it.key] !== undefined) return;
    setChosen({ ...chosen, [it.key]: j });
    reviewAnswer(it.key, it.q.options[j].correct);
  };
  const done = items ? items.filter((it) => chosen[it.key] !== undefined).length : 0;
  const right = items ? items.filter((it) => it.q.options[chosen[it.key]]?.correct).length : 0;

  return (
    <main id="main" tabIndex={-1} className="page narrow review">
      <p className="crumbs"><a href="#/">{tr("Curriculum", "Kurikulum")}</a> / {tr("Review", "Ulangan")}</p>
      <h1>{tr("Review", "Ulangan")}</h1>
      <p className="lede">{tr("Questions you missed in the lessons come back after a day, then after 3 and 7 days. Answer one right three times and it is done.", "Soal yang salah kamu jawab di pelajaran muncul lagi setelah sehari, lalu setelah 3 dan 7 hari. Jawab benar tiga kali dan soal itu selesai.")}</p>
      {!items ? <p className="muted" role="status">{tr("Loading the questions…", "Memuat soal…")}</p>
        : items.length === 0 ? <p>{tr("Nothing to review right now.", "Belum ada yang perlu diulang sekarang.")} <a href="#/">{tr("Back to the curriculum", "Kembali ke kurikulum")}</a>.</p>
        : <>
          <section className="quiz" aria-label={tr("Review questions", "Soal ulangan")}>
            {items.map((it, i) => {
              const c = chosen[it.key];
              const answered = c !== undefined;
              return (
                <fieldset key={it.key} className="question">
                  <legend><span className="qn">{i + 1}.</span> <Markdown text={it.q.q} inline /></legend>
                  <p className="muted small">{tr("from", "dari")} <a href={`#/lesson/${it.lesson}`}>{it.title}</a></p>
                  {it.q.options.map((o, j) => (
                    <label key={j} className={`option ${!answered ? "" : o.correct ? "right" : j === c ? "wrong" : ""}`}>
                      <input type="radio" name={`review-${it.key}`} checked={c === j} disabled={answered && c !== j} onChange={() => pick(it, j)} />
                      <Markdown text={o.text} inline />
                      {answered && o.correct && <span className="tag">{tr("correct answer", "jawaban benar")}</span>}
                      {answered && j === c && !o.correct && <span className="tag">{tr("your answer", "jawabanmu")}</span>}
                    </label>
                  ))}
                  {answered && (
                    <div className={`why ${it.q.options[c].correct ? "good" : "bad"}`} role="status">
                      <strong>{it.q.options[c].correct ? tr("Right.", "Benar.") : tr("Not quite, it comes back tomorrow.", "Belum tepat, soal ini muncul lagi besok.")}</strong> <Markdown text={it.q.why} inline />
                    </div>
                  )}
                </fieldset>
              );
            })}
          </section>
          {done === items.length && <p className="exam-status good" role="status"><strong>{tr(`${right} of ${items.length} right.`, `${right} dari ${items.length} benar.`)}</strong> <a href="#/">{tr("Back to the curriculum", "Kembali ke kurikulum")}</a></p>}
        </>}
    </main>
  );
}
