// Reads and parses every lesson with the same parser the site uses.
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { parseLesson } from "../src/lib/lesson.ts";

export function loadLessons(root = process.cwd()) {
  const content = join(root, "content");
  const tracks = JSON.parse(readFileSync(join(content, "tracks.json"), "utf8"));
  const lessons = [];
  for (const dir of readdirSync(content, { withFileTypes: true }).filter((d) => d.isDirectory()).map((d) => d.name).sort()) {
    for (const f of readdirSync(join(content, dir)).filter((f) => f.endsWith(".md") && !f.endsWith(".id.md")).sort()) {
      const path = `content/${dir}/${f}`;
      lessons.push({ path, ...parseLesson(readFileSync(join(root, path), "utf8"), path) });
    }
  }
  return { tracks, lessons };
}

/** The three mini projects (projects/N-slug.md), one per level, in the same format as a lesson. */
export function loadProjects(root = process.cwd()) {
  const dir = join(root, "projects");
  return readdirSync(dir).filter((f) => /^\d+-.+\.md$/.test(f) && !f.endsWith(".id.md")).sort().map((f) => {
    const path = `projects/${f}`;
    return { path, ...parseLesson(readFileSync(join(root, path), "utf8"), path), stage: Number(f.split("-")[0]) };
  });
}

/** Indonesian translations (NN-slug.id.md next to the English file), parsed with the English lesson as base. */
export function loadTranslations(root = process.cwd(), english = loadLessons(root).lessons) {
  const out = [];
  for (const en of english) {
    const path = en.path.replace(/\.md$/, ".id.md");
    if (!existsSync(join(root, path))) continue;
    out.push({ path, en, ...parseLesson(readFileSync(join(root, path), "utf8"), path, en) });
  }
  return out;
}
