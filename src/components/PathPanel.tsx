// The whole route, across both sites: Python in codepedia first, then machine learning here.
import { CODEPEDIA, codepediaStatus } from "../lib/codepedia.ts";
import { tr } from "../lib/i18n.ts";
import { useProgress } from "../lib/progress.ts";
import { STAGES } from "../lib/levels.ts";

export default function PathPanel() {
  const p = useProgress();
  const c = codepediaStatus();
  const levelsHere = Object.keys(p.levels).length;
  const steps = [
    {
      title: tr("Python basics", "Dasar Python"),
      where: "codepedia",
      href: `${CODEPEDIA}#/python`,
      text: tr("Variables, loops, functions, lists and dictionaries, classes: the language itself, in 20 chapters.", "Variabel, perulangan, fungsi, list dan dictionary, class: bahasanya sendiri, dalam 20 bab."),
      status: tr(`${c.basicsRead} of ${c.basicsTotal} chapters read · ${c.levels} of 3 level exams passed`, `${c.basicsRead} dari ${c.basicsTotal} bab dibaca · ${c.levels} dari 3 ujian level lulus`),
      done: c.levels >= 2,
    },
    {
      title: tr("Python for data", "Python untuk data"),
      where: "codepedia",
      href: `${CODEPEDIA}#/python`,
      text: tr("NumPy, pandas and matplotlib, the tools every lesson here is written with.", "NumPy, pandas, dan matplotlib, alat yang dipakai untuk menulis setiap pelajaran di sini."),
      status: tr(`${c.dataRead} of ${c.dataTotal} chapters read`, `${c.dataRead} dari ${c.dataTotal} bab dibaca`),
      done: c.dataRead === c.dataTotal,
    },
    {
      title: tr("Machine learning, deep learning and AI", "Machine learning, deep learning, dan AI"),
      where: "here",
      href: "#/",
      text: tr("From linear regression to Transformers and diffusion, implemented by you in NumPy.", "Dari regresi linear sampai Transformer dan diffusion, kamu terapkan sendiri dengan NumPy."),
      status: tr(`${levelsHere} of ${STAGES.length} level exams passed`, `${levelsHere} dari ${STAGES.length} ujian level lulus`),
      done: levelsHere === STAGES.length,
    },
  ];
  return (
    <section className="path" aria-labelledby="path-h">
      <h2 id="path-h">{tr("Your path", "Jalur belajarmu")}</h2>
      <p className="small muted">
        {tr("Already comfortable with Python and NumPy? Start with Level 1 below. New to programming? Begin at codepedia, a sister site on the same address, so your progress there shows up here.",
            "Sudah nyaman dengan Python dan NumPy? Mulai dari Level 1 di bawah. Baru belajar pemrograman? Mulailah di codepedia, situs saudara di alamat yang sama, jadi progresmu di sana tampil di sini.")}
      </p>
      <ol className="path-steps">
        {steps.map((s, i) => (
          <li key={s.title} className={s.done ? "done" : ""}>
            <span className="path-n" aria-hidden="true">{s.done ? "✓" : i + 1}</span>
            <div>
              <p className="path-title">
                {s.where === "here" ? <strong>{s.title}</strong> : <a href={s.href}><strong>{s.title}</strong></a>}
                <span className="path-where">{s.where === "here" ? tr("this site", "situs ini") : "codepedia"}</span>
              </p>
              <p className="small">{s.text}</p>
              <p className="small muted">{s.done ? tr("Done: ", "Selesai: ") : ""}{s.status}</p>
            </div>
          </li>
        ))}
      </ol>
    </section>
  );
}
