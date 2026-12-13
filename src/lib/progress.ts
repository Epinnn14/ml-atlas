// What the learner has done, kept in this browser only (localStorage).
import { useSyncExternalStore } from "react";

interface Progress {
  passed: Record<string, number>;      // "lesson/exercise" -> time first passed
  peeked: Record<string, number>;      // solution shown
  answers: Record<string, number>;     // "quiz-id/question" -> chosen option
  visited: Record<string, number>;     // lesson -> last visit
  levels: Record<string, number>;      // "level-1" -> time the level exam was passed
  review: Record<string, Review>;      // "quiz-id/question" answered wrong -> when to ask again
}
/** A missed question comes back after 1 day; each right answer pushes it further (3, then 7 days) until it is retired. */
export interface Review { due: number; box: number }
const DAY = 86_400_000;
const GAPS = [1, 3, 7];
const KEY = "ml-atlas:progress";
const empty = (): Progress => ({ passed: {}, peeked: {}, answers: {}, visited: {}, levels: {}, review: {} });

function load(): Progress {
  try { return { ...empty(), ...JSON.parse(localStorage.getItem(KEY) ?? "{}") }; } catch { return empty(); }
}
let state = load();
const listeners = new Set<() => void>();
function save(next: Progress) {
  state = next;
  try { localStorage.setItem(KEY, JSON.stringify(state)); } catch { /* private mode: kept for this visit */ }
  listeners.forEach((l) => l());
}

export const useProgress = () => useSyncExternalStore((l) => { listeners.add(l); return () => listeners.delete(l); }, () => state);
export const markPassed = (key: string) => { if (!state.passed[key]) save({ ...state, passed: { ...state.passed, [key]: Date.now() } }); };
export const markPeeked = (key: string) => save({ ...state, peeked: { ...state.peeked, [key]: Date.now() } });
/** A quiz answer. The first answer to a question decides whether it goes on the review list. */
export const answer = (key: string, choice: number, correct: boolean) => {
  const first = state.answers[key] === undefined;
  const review = first && !correct ? { ...state.review, [key]: { due: Date.now() + DAY, box: 0 } } : state.review;
  save({ ...state, answers: { ...state.answers, [key]: choice }, review });
};
/** An answer during review: right moves the question on, wrong starts it over. */
export const reviewAnswer = (key: string, correct: boolean) => {
  const r = state.review[key];
  if (!r) return;
  const review = { ...state.review };
  if (!correct) review[key] = { due: Date.now() + DAY, box: 0 };
  else if (r.box + 1 >= GAPS.length) delete review[key];
  else review[key] = { due: Date.now() + GAPS[r.box + 1] * DAY, box: r.box + 1 };
  save({ ...state, review });
};
export const dueReviews = (p: Progress, now = Date.now()) => Object.entries(p.review).filter(([, r]) => r.due <= now).sort((a, b) => a[1].due - b[1].due).map(([k]) => k);
export const visit = (lesson: string) => save({ ...state, visited: { ...state.visited, [lesson]: Date.now() } });
export const passLevel = (key: string) => { if (!state.levels[key]) save({ ...state, levels: { ...state.levels, [key]: Date.now() } }); };
export const resetProgress = () => save(empty());

/** Code the learner typed, per exercise, so a reload keeps it. */
export const savedCode = (key: string): string | null => { try { return localStorage.getItem("ml-atlas:code:" + key); } catch { return null; } };
export const saveCode = (key: string, code: string | null) => {
  try { if (code === null) localStorage.removeItem("ml-atlas:code:" + key); else localStorage.setItem("ml-atlas:code:" + key, code); } catch { /* ignore */ }
};
