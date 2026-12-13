// The whole route, across both sites: Python in codepedia first, then machine learning here.
import { CODEPEDIA, codepediaStatus } from "../lib/codepedia.ts";
import { useProgress } from "../lib/progress.ts";
import { STAGES } from "../lib/levels.ts";

export default function PathPanel() {
  const p = useProgress();
  const c = codepediaStatus();
  const levelsHere = Object.keys(p.levels).length;
  const steps = [
    {
      title: "Python basics",
      where: "codepedia",
      href: `${CODEPEDIA}#/python`,
      text: "Variables, loops, functions, lists and dictionaries, classes: the language itself, in 20 chapters.",
      status: `${c.basicsRead} of ${c.basicsTotal} chapters read · ${c.levels} of 3 level exams passed`,
      done: c.levels >= 2,
    },
    {
      title: "Python for data",
      where: "codepedia",
      href: `${CODEPEDIA}#/python`,
      text: "NumPy, pandas and matplotlib, the tools every lesson here is written with.",
      status: `${c.dataRead} of ${c.dataTotal} chapters read`,
      done: c.dataRead === c.dataTotal,
    },
    {
      title: "Machine learning, deep learning and AI",
      where: "here",
      href: "#/",
      text: "From linear regression to Transformers and diffusion, implemented by you in NumPy.",
      status: `${levelsHere} of ${STAGES.length} level exams passed`,
      done: levelsHere === STAGES.length,
    },
  ];
  return (
    <section className="path" aria-labelledby="path-h">
      <h2 id="path-h">Your path</h2>
      <p className="small muted">
        Already comfortable with Python and NumPy? Start with Level 1 below. New to programming? Begin at codepedia, a sister site on the same address, so your progress there shows up here.
      </p>
      <ol className="path-steps">
        {steps.map((s, i) => (
          <li key={s.title} className={s.done ? "done" : ""}>
            <span className="path-n" aria-hidden="true">{s.done ? "✓" : i + 1}</span>
            <div>
              <p className="path-title">
                {s.where === "here" ? <strong>{s.title}</strong> : <a href={s.href}><strong>{s.title}</strong></a>}
                <span className="path-where">{s.where === "here" ? "this site" : "codepedia"}</span>
              </p>
              <p className="small">{s.text}</p>
              <p className="small muted">{s.done ? "Done: " : ""}{s.status}</p>
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}
