// Every lesson's outline comes with the first download (from vite.config.ts's lesson index); a lesson's
// full text, exercises and quizzes are fetched and parsed the first time it is opened. Lessons with an
// Indonesian translation (NN-slug.id.md) show it when the site is in Indonesian; the rest stay English.
import { parseLesson, type Lesson, type Track, type Formula, type Level } from "./lib/lesson.ts";
import tracksJson from "../content/tracks.json";
import index, { projects } from "virtual:lesson-index";
import { getLocale } from "./lib/i18n.ts";

interface Outline {
  title: string;
  summary: string;
  headings: { id: string; text: string }[];
  formulas: Formula[];
  exercises: { id: string; title: string }[];
}
export interface LessonMeta extends Outline {
  id: string;
  track: string;
  order: number;
  level: Level;
  minutes: number;
  /** the Markdown file, relative to src/ */
  file: string;
  /** the Indonesian outline and file, when the lesson is translated */
  tr?: Outline & { file: string };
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
  tr?: { title: string; summary: string; exercises: { id: string; title: string }[]; file: string };
}

/** The outline fields read the translation when the site is in Indonesian. */
function localised<T extends { tr?: object }>(raw: T, keys: string[]): T {
  const out = { ...raw };
  for (const k of keys)
    Object.defineProperty(out, k, { enumerable: true, get: () => ((getLocale() === "id" && raw.tr ? (raw.tr as Record<string, unknown>)[k] : undefined) ?? (raw as Record<string, unknown>)[k]) });
  return out;
}
const OUTLINE = ["title", "summary", "headings", "formulas", "exercises"];

/** True when this lesson or project is shown in the current language (always true in English). */
export const isTranslated = (m: { tr?: object }) => getLocale() === "en" || !!m.tr;

const enFiles = import.meta.glob(["../content/*/*.md", "!../content/*/*.id.md"], { query: "?raw", import: "default" }) as Record<string, () => Promise<string>>;
const idFiles = import.meta.glob("../content/*/*.id.md", { query: "?raw", import: "default" }) as Record<string, () => Promise<string>>;
const projectFiles = import.meta.glob("../projects/*.md", { query: "?raw", import: "default" }) as Record<string, () => Promise<string>>;

export const TRACKS: Track[] = (tracksJson as Track[]).map((t) => localised(t, ["title", "blurb"]));
const trackOrder = new Map(TRACKS.map((t, i) => [t.id, i]));

export const LESSONS: LessonMeta[] = [...index]
  .sort((a, b) => (trackOrder.get(a.track)! - trackOrder.get(b.track)!) || a.order - b.order)
  .map((l) => localised(l, OUTLINE));
export const lessonById = new Map(LESSONS.map((l) => [l.id, l]));
export const lessonsOf = (track: string) => LESSONS.filter((l) => l.track === track);
export const formulas = (): Formula[] => LESSONS.flatMap((l) => l.formulas);
export const exercisesOf = (l: LessonMeta) => l.exercises;
export const TOTAL_EXERCISES = LESSONS.reduce((n, l) => n + l.exercises.length, 0);

export const PROJECTS: ProjectMeta[] = projects.map((p) => localised(p, ["title", "summary", "exercises"]));
/** Exercise progress of a project is kept under "project-<id>/<exercise>". */
export const projectKey = (p: ProjectMeta) => `project-${p.id}`;

const cache = new Map<string, Promise<Lesson>>();
async function load(enFile: string, idFile: string | undefined, sources: Record<string, () => Promise<string>>, idSources: Record<string, () => Promise<string>>): Promise<Lesson> {
  const en = sources[enFile];
  if (!en) throw new Error(`no lesson file ${enFile}`);
  const base = parseLesson(await en(), enFile);
  const id = idFile && getLocale() === "id" ? idSources[idFile] : undefined;
  return id ? parseLesson(await id(), idFile!, base) : base;
}
function cached(key: string, make: () => Promise<Lesson>) {
  const k = `${getLocale()}:${key}`;
  let p = cache.get(k);
  if (!p) { p = make(); cache.set(k, p); p.catch(() => cache.delete(k)); }
  return p;
}

/** The full lesson in the current language, parsed once. */
export function loadLesson(id: string): Promise<Lesson> {
  const meta = lessonById.get(id);
  if (!meta) return Promise.reject(new Error(`no lesson "${id}"`));
  return cached(id, () => load(meta.file, meta.tr?.file, enFiles, idFiles));
}
export function loadProject(p: ProjectMeta): Promise<Lesson> {
  return cached(`project:${p.id}`, () => load(p.file, p.tr?.file, projectFiles, projectFiles));
}

export function neighbours(id: string): [LessonMeta | undefined, LessonMeta | undefined] {
  const i = LESSONS.findIndex((l) => l.id === id);
  return [LESSONS[i - 1], LESSONS[i + 1]];
}
