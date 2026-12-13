// The course in three levels. Each level ends with an exam: ten questions drawn from its lessons'
// quizzes and two of its coding exercises. Passing with 100% opens the next level.
import { LESSONS, loadLesson } from "../content.ts";
import type { Exercise, Lesson, QuizQuestion } from "./lesson.ts";
import { tr } from "./i18n.ts";

export interface Stage { n: 1 | 2 | 3; title: string; blurb: string; tracks: string[] }
const stage = (n: 1 | 2 | 3, title: [string, string], blurb: [string, string], tracks: string[]): Stage =>
  ({ n, tracks, get title() { return tr(...title); }, get blurb() { return tr(...blurb); } });
export const STAGES: Stage[] = [
  stage(1, ["Foundations", "Fondasi"], ["The maths and NumPy everything else is built on.", "Matematika dan NumPy yang menjadi dasar semua bagian lain."], ["foundations"]),
  stage(2, ["Classical machine learning", "Machine learning klasik"], ["Supervised and unsupervised models, and how to evaluate them honestly.", "Model supervised dan unsupervised, serta cara mengevaluasinya dengan jujur."], ["supervised", "unsupervised"]),
  stage(3, ["Deep learning and beyond", "Deep learning dan selanjutnya"], ["Neural networks to Transformers and diffusion, then the methods senior practitioners use.", "Jaringan saraf sampai Transformer dan diffusion, lalu metode yang dipakai praktisi senior."], ["deep-learning", "advanced"]),
];
export const QUESTIONS = 10;
export const CODING = 2;

export const stageOf = (l: { track: string }): Stage => STAGES.find((s) => s.tracks.includes(l.track)) ?? STAGES[0];
export const lessonsOfStage = (s: Stage) => LESSONS.filter((l) => s.tracks.includes(l.track));
export const levelKey = (n: number) => `level-${n}`;
/** Level 1 is always open; every next level opens when the exam before it is passed. */
export const stageOpen = (passed: Record<string, number>, n: number) => n <= 1 || !!passed[levelKey(n - 1)];

export interface PoolQuestion { key: string; lesson: Lesson; q: QuizQuestion }
export interface PoolExercise { key: string; lesson: Lesson; ex: Exercise }
/** Every quiz question and exercise of a level; loads the level's lessons. */
export async function loadPool(s: Stage): Promise<{ questions: PoolQuestion[]; exercises: PoolExercise[] }> {
  const questions: PoolQuestion[] = [];
  const exercises: PoolExercise[] = [];
  for (const l of await Promise.all(lessonsOfStage(s).map((m) => loadLesson(m.id))))
    for (const b of l.blocks) {
      if (b.type === "quiz") b.questions.forEach((q, i) => questions.push({ key: `${b.id}/${i}`, lesson: l, q }));
      if (b.type === "exercise") exercises.push({ key: `${l.id}/${b.id}`, lesson: l, ex: b });
    }
  return { questions, exercises };
}

/** k distinct items, drawn at random. */
export function draw<T>(items: T[], k: number): T[] {
  const a = [...items];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a.slice(0, k);
}
