// A level's mini project: one bigger task in steps, each checked by its own tests.
import { useEffect, useState } from "react";
import { loadProject, type ProjectMeta, projectKey } from "../content.ts";
import type { Lesson } from "../lib/lesson.ts";
import { STAGES, stageOpen } from "../lib/levels.ts";
import { useProgress } from "../lib/progress.ts";
import Markdown from "../components/Markdown.tsx";
import Exercise from "../components/Exercise.tsx";
import Quiz from "../components/Quiz.tsx";
import { Locked } from "./LevelExam.tsx";

export default function Project({ project }: { project: ProjectMeta }) {
  const p = useProgress();
  const stage = STAGES.find((s) => s.n === project.stage)!;
  const open = stageOpen(p.levels, stage.n);
  const [doc, setDoc] = useState<Lesson | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => { if (open) loadProject(project).then(setDoc, () => setFailed(true)); }, [project, open]);
  useEffect(() => { document.title = `${project.title} · ML Atlas`; return () => { document.title = "ML Atlas"; }; }, [project.title]);
  if (!open) return <Locked stage={stage} />;
  const key = projectKey(project);
  const done = project.exercises.filter((e) => p.passed[`${key}/${e.id}`]).length;
  let n = 0;
  return (
    <main id="main" tabIndex={-1} className="page narrow project">
      <p className="crumbs"><a href="#/">Curriculum</a> / Level {stage.n}</p>
      <h1>{project.title}</h1>
      <p className="lede">{project.summary}</p>
      <p className="meta muted small">
        <span>{project.minutes} min</span> · <span>{done} of {project.exercises.length} steps passed</span>
      </p>
      {!doc ? <p className="muted" role="status">{failed ? "The project could not be loaded. Check your connection and reload the page." : "Loading the project…"}</p>
        : doc.blocks.map((b, i) =>
          b.type === "md" ? <Markdown key={i} text={b.text} />
          : b.type === "exercise" ? <Exercise key={b.id} ex={b} lesson={key} n={++n} />
          : b.type === "quiz" ? <Quiz key={b.id} quiz={b} />
          : null)}
      {doc && done === project.exercises.length && (
        <p className="exam-status good" role="status"><strong>✓ Project complete.</strong> <a href={`#/level/${stage.n}`}>On to the Level {stage.n} exam</a></p>
      )}
    </main>
  );
}
