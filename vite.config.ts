import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import { loadLessons, loadProjects, loadTranslations } from "./scripts/load-lessons.mjs";

/**
 * `virtual:lesson-index`: what the home page, search, formula sheet and navigation need from every
 * lesson (titles, headings, formulas, exercise names), without the lesson texts. The full lessons
 * load one at a time when opened, so the first download stays small.
 */
function lessonIndex(): Plugin {
  const id = "virtual:lesson-index";
  return {
    name: "lesson-index",
    resolveId: (s) => (s === id ? "\0" + id : null),
    load(s) {
      if (s !== "\0" + id) return null;
      const { lessons } = loadLessons();
      const projects = loadProjects();
      const translated = new Map([...loadTranslations(undefined, lessons), ...loadTranslations(undefined, projects)].map((t) => [t.en.path, t]));
      for (const l of [...lessons, ...projects, ...translated.values()]) this.addWatchFile(l.path);
      const exercises = (l) => l.blocks.filter((b) => b.type === "exercise").map((b) => ({ id: b.id, title: b.title }));
      // what the Indonesian version changes in the outline
      const tr = (l) => {
        const t = translated.get(l.path);
        return t ? { tr: { title: t.title, summary: t.summary, headings: t.headings, formulas: t.formulas, exercises: exercises(t), file: "../" + t.path } } : {};
      };
      const index = lessons.map((l) => ({
        id: l.id, track: l.track, order: l.order, title: l.title, level: l.level, minutes: l.minutes, summary: l.summary,
        headings: l.headings, formulas: l.formulas, file: "../" + l.path, exercises: exercises(l), ...tr(l),
      }));
      const projectIndex = projects.map((p) => ({
        stage: p.stage, id: p.id, title: p.title, summary: p.summary, minutes: p.minutes, file: "../" + p.path, exercises: exercises(p), ...tr(p),
      }));
      return `export default ${JSON.stringify(index)};\nexport const projects = ${JSON.stringify(projectIndex)};`;
    },
  };
}

// BASE is "/ml-atlas/" on GitHub Pages and "./" for the downloadable copy.
export default defineConfig({
  base: process.env.BASE ?? "./",
  plugins: [react(), lessonIndex()],
  worker: { format: "es" },
  build: { target: "es2022", chunkSizeWarningLimit: 1500 },
});
