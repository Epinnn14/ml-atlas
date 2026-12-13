// Every lesson's outline comes with the first download (from vite.config.ts's lesson index); a lesson's
// full text, exercises and quizzes are fetched and parsed the first time it is opened.
import { parseLesson, type Lesson, type Track, type Formula, type Level } from "./lib/lesson.ts";
import tracksJson from "../content/tracks.json";
import index, { projects } from "virtual:lesson-index";

export interface LessonMeta {
  id: string;
  track: string;
  order: number;
  title: string;
  level: Level;
  minutes: number;
  summary: string;
  headings: { id: string; text: string }[];
  formulas: Formula[];
  exercises: { id: string; title: string }[];
  /** the Markdown file, relative to src/ */
  file: string;
}

/** A mini project: one per level, a bigger task in steps that puts the level's lessons together. */
export interface ProjectMeta {
  stage: number;
  id: string;
  title: string;
  summary: string;
  minutes: number;
  exercises: { id: string; title: string }[];
  file: string;
}
export const PROJECTS: ProjectMeta[] = projects;
/** Exercise progress of a project is kept under "project-<id>/<exercise>". */
export const projectKey = (p: ProjectMeta) => `project-${p.id}`;
const projectFiles = import.meta.glob("../projects/*.md", { query: "?raw", import: "default" }) as Record<string, () => Promise<string>>;
export async function loadProject(p: ProjectMeta): Promise<Lesson> {
  const file = projectFiles[p.file];
  if (!file) throw new Error(`no project "${p.id}"`);
  return parseLesson(await file(), p.file);
}

const files = import.meta.glob("../content/*/*.md", { query: "?raw", import: "default" }) as Record<string, () => Promise<string>>;

export const TRACKS: Track[] = tracksJson;
const trackOrder = new Map(TRACKS.map((t, i) => [t.id, i]));

export const LESSONS: LessonMeta[] = [...index].sort((a, b) => (trackOrder.get(a.track)! - trackOrder.get(b.track)!) || a.order - b.order);
export const lessonById = new Map(LESSONS.map((l) => [l.id, l]));
export const lessonsOf = (track: string) => LESSONS.filter((l) => l.track === track);
export const FORMULAS: Formula[] = LESSONS.flatMap((l) => l.formulas);
export const exercisesOf = (l: LessonMeta) => l.exercises;
export const TOTAL_EXERCISES = LESSONS.reduce((n, l) => n + l.exercises.length, 0);

const cache = new Map<string, Promise<Lesson>>();
/** The full lesson, parsed once. */
export function loadLesson(id: string): Promise<Lesson> {
  let p = cache.get(id);
  if (!p) {
    const meta = lessonById.get(id);
    const file = meta && files[meta.file];
    if (!file) return Promise.reject(new Error(`no lesson "${id}"`));
    p = file().then((src) => parseLesson(src, meta.file));
    cache.set(id, p);
  }
  return p;
}

export function neighbours(id: string): [LessonMeta | undefined, LessonMeta | undefined] {
  const i = LESSONS.findIndex((l) => l.id === id);
  return [LESSONS[i - 1], LESSONS[i + 1]];
}
