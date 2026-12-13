// Browser check of the built site: `npm run build && npm run e2e`.
// Opens every page on a phone and a desktop, in light and dark, and fails on console errors,
// sideways scrolling or missing content. In a few lessons it shows the solution, runs the tests
// in the browser's Python and expects them all to pass; one is typed in by hand.
import { chromium } from "playwright";
import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";
import { loadLessons } from "./load-lessons.mjs";

const out = process.argv[2] ?? ".cache/shots";
mkdirSync(out, { recursive: true });
const { lessons } = loadLessons();
const port = 4317;
const server = spawn("npx", ["vite", "preview", "--port", String(port), "--strictPort"], { stdio: "ignore" });
const base = `http://localhost:${port}/`;
for (let i = 0; i < 50; i++) { try { await fetch(base); break; } catch { await new Promise((r) => setTimeout(r, 200)); } }

const problems = [];
const browser = await chromium.launch();
/** unlocked: start with the Level 1 and 2 exams passed, so every lesson opens */
async function open(label, opts, theme, unlocked = true) {
  const ctx = await browser.newContext(opts);
  await ctx.addInitScript((t) => { try { localStorage.setItem("ml-atlas:theme", t); } catch {} }, theme);
  if (unlocked) await ctx.addInitScript(() => { try { if (!localStorage.getItem("ml-atlas:progress")) localStorage.setItem("ml-atlas:progress", JSON.stringify({ levels: { "level-1": 1, "level-2": 1 } })); } catch {} });
  const page = await ctx.newPage();
  page.on("pageerror", (e) => problems.push(`${label}: page error ${e.message}`));
  page.on("console", (m) => { if (m.type() === "error") problems.push(`${label}: console ${m.text()}`); });
  page.on("dialog", (d) => d.accept());
  return page;
}
async function overflow(page, label, where) {
  const px = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  if (px > 1) problems.push(`${label}: ${where} scrolls sideways by ${px}px`);
}

// 1. every lesson renders, on a phone (light) and a desktop (dark)
for (const [label, opts, theme] of [["phone", { viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true }, "light"],
                                     ["desktop", { viewport: { width: 1400, height: 900 } }, "dark"]]) {
  const page = await open(label, opts, theme);
  await page.goto(base);
  await page.getByRole("heading", { level: 1 }).first().waitFor();
  await overflow(page, label, "home");
  await page.screenshot({ path: `${out}/${label}-home.png`, fullPage: label === "desktop" });
  for (const l of lessons) {
    await page.goto(`${base}#/lesson/${l.id}`);
    try { await page.getByRole("heading", { level: 1, name: l.title }).waitFor({ timeout: 10000 }); }
    catch { problems.push(`${label}: lesson ${l.id} did not render`); continue; }
    // the lesson's visual loads and draws
    try { await page.locator("figure.viz").first().waitFor({ timeout: 10000 }); }
    catch { problems.push(`${label}: ${l.id} shows no visual`); }
    const katexErrors = await page.locator(".katex-error").count();
    if (katexErrors) problems.push(`${label}: ${l.id} has ${katexErrors} formulas KaTeX could not render`);
    await overflow(page, label, l.id);
  }
  await page.screenshot({ path: `${out}/${label}-lesson-last.png` });
  for (const p of ["formulas", "playground"]) {
    await page.goto(`${base}#/${p}`);
    await page.getByRole("heading", { level: 1 }).first().waitFor();
    await overflow(page, label, p);
    await page.screenshot({ path: `${out}/${label}-${p}.png`, fullPage: label === "desktop" });
  }
  await page.context().close();
}

// 2. Python in the browser: solutions pass, typed code passes, the playground draws a figure
{
  const page = await open("python", { viewport: { width: 1400, height: 900 } }, "light");
  const pick = lessons.filter((l, i) => i % Math.max(1, Math.floor(lessons.length / 6)) === 0).slice(0, 6);
  for (const l of pick) {
    await page.goto(`${base}#/lesson/${l.id}`);
    const ex = page.locator("section.exercise").first();
    await ex.getByRole("button", { name: "Solution" }).click();
    await ex.getByRole("button", { name: /^Check/ }).click();
    try { await ex.getByText(/All \d+ checks passed\./).waitFor({ timeout: 90000 }); }
    catch { problems.push(`python: solution of the first exercise in ${l.id} did not pass in the browser: ${await ex.locator(".report").innerText().catch(() => "no report")}`); }
  }
  // typed by hand, then the first lesson shows as passed on the home page
  const first = lessons[0];
  const ex0 = first.blocks.find((b) => b.type === "exercise");
  await page.goto(`${base}#/lesson/${first.id}`);
  const ex = page.locator("section.exercise").first();
  await ex.getByRole("button", { name: "Reset" }).click();
  await ex.locator(".cm-content").click();
  await page.keyboard.press("ControlOrMeta+a");
  await page.keyboard.insertText(ex0.solution);
  await page.keyboard.press("ControlOrMeta+Enter");
  try { await ex.getByText(/All \d+ checks passed\./).waitFor({ timeout: 60000 }); }
  catch { problems.push(`python: typed solution did not pass: ${await ex.locator(".report").innerText().catch(() => "no report")}`); }
  await page.screenshot({ path: `${out}/exercise-passed.png`, fullPage: false });
  // a wrong answer shows which checks failed
  await ex.getByRole("button", { name: "Reset" }).click();
  await ex.getByRole("button", { name: /^Check/ }).click();
  await ex.locator(".report.bad").waitFor({ timeout: 30000 }).catch(() => problems.push("python: starter code did not show a failing report"));
  // quiz: answer the first question
  const q = page.locator("fieldset.question").first();
  await q.locator("label.option").first().click();
  await q.locator(".why").waitFor({ timeout: 5000 }).catch(() => problems.push("quiz: no explanation after answering"));
  // playground draws a figure
  await page.goto(`${base}#/playground`);
  await page.getByRole("button", { name: /^Run/ }).click();
  await page.locator(".output img").waitFor({ timeout: 90000 }).catch(() => problems.push("playground: no figure"));
  await page.screenshot({ path: `${out}/playground-run.png` });
  // an endless loop is stopped
  await page.locator(".cm-content").click();
  await page.keyboard.press("ControlOrMeta+a");
  await page.keyboard.insertText("while True:\n    pass\n");
  await page.getByRole("button", { name: /^Run/ }).click();
  await page.getByRole("button", { name: "Stop" }).click();
  await page.getByRole("button", { name: /^Run/ }).click();
  await page.getByText(/printed nothing/).waitFor({ timeout: 30000 }).catch(() => {}); // stopped run, then the loop again
  await page.getByRole("button", { name: "Stop" }).click().catch(() => {});
  await page.context().close();
}

// 3. levels: Level 2 is locked until the Level 1 exam is passed with 100%
{
  const page = await open("levels", { viewport: { width: 1400, height: 900 } }, "light", false);
  const l2 = lessons.find((l) => l.track === "supervised");
  await page.goto(`${base}#/lesson/${l2.id}`);
  if (!(await page.getByRole("heading", { name: /Level 2 is locked/ }).count())) problems.push("levels: a Level 2 lesson opens before the Level 1 exam");
  await page.goto(`${base}#/level/1`);
  await page.getByRole("heading", { name: /Level 1 exam/ }).waitFor();
  const saved = await page.evaluate(() => JSON.parse(localStorage.getItem("ml-atlas:exam:1")));
  const quizOf = (key) => {
    const [quiz, i] = key.split("/");
    for (const l of lessons) for (const b of l.blocks) if (b.type === "quiz" && b.id === quiz) return b.questions[Number(i)];
  };
  if (saved.qs.length !== 10 || saved.ex.length !== 2) problems.push(`levels: the exam has ${saved.qs.length} questions and ${saved.ex.length} exercises`);
  const qs = page.locator("fieldset.question");
  for (const [i, key] of saved.qs.entries()) await qs.nth(i).locator("label.option").nth(quizOf(key).options.findIndex((o) => o.correct)).click();
  await page.getByRole("button", { name: /Check answers/ }).click();
  if ((await page.locator(".why.good").count()) !== 10) problems.push("levels: right answers are not all explained");
  for (const [i] of saved.ex.entries()) {
    const ex = page.locator("section.exercise").nth(i);
    await ex.getByRole("button", { name: "Solution" }).click();
    await ex.getByRole("button", { name: /^Check/ }).click();
    await ex.getByText(/All \d+ checks passed\./).waitFor({ timeout: 90000 }).catch(() => problems.push(`levels: exam exercise ${i + 1} did not pass`));
  }
  await page.getByText("✓ Passed with 100%").waitFor({ timeout: 10000 }).catch(() => problems.push("levels: 100% does not pass the exam"));
  await page.goto(`${base}#/lesson/${l2.id}`);
  await page.getByRole("heading", { level: 1, name: l2.title }).waitFor({ timeout: 10000 }).catch(() => problems.push("levels: passing Level 1 does not open Level 2"));
  await page.context().close();
}

// 4. codepedia and ml-atlas: the path shows codepedia progress, lessons link to its chapters, one progress file
{
  const page = await open("sites", { viewport: { width: 1400, height: 900 } }, "light", false);
  await page.addInitScript(() => {
    localStorage.setItem("codepedia:read", JSON.stringify(["python/intro", "python/loops", "python/numpy-arrays"]));
    localStorage.setItem("codepedia:passed", JSON.stringify(["python/level/beginner"]));
  });
  await page.goto(base);
  await page.locator("section.path").waitFor();
  const path = await page.locator("section.path").innerText();
  if (!path.includes("2 of 20 chapters read") || !path.includes("1 of 3 level exams passed") || !path.includes("1 of 6 chapters read")) problems.push(`sites: the path does not show codepedia progress: ${path}`);
  if ((await page.locator('header.top a.site-jump[href*="codepedia"]').count()) !== 1) problems.push("sites: no link to codepedia in the header");
  await page.goto(`${base}#/lesson/numpy-essentials`);
  const links = page.locator(".py-links a[href*='codepedia/#/python/numpy-arrays']");
  if ((await links.count()) !== 1) problems.push("sites: the NumPy lesson does not link to codepedia's NumPy chapter");
  if (!(await page.locator(".py-links").innerText()).includes("✓")) problems.push("sites: a chapter read in codepedia is not ticked");
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "save to a file" }).click()]);
  const file = JSON.parse(await (await import("node:fs")).promises.readFile(await download.path(), "utf8"));
  if (file.app !== "codepedia+ml-atlas" || !file.data["codepedia:read"] || !file.data["ml-atlas:progress"]) problems.push(`sites: the progress file does not hold both sites: ${Object.keys(file.data)}`);
  if (!(await page.locator(".site-foot a[href*='issues/new']").count())) problems.push("sites: no report-a-problem link");
  await page.context().close();
}

await browser.close();
server.kill();
if (problems.length) { console.error(problems.join("\n")); process.exit(1); }
console.log(`e2e ok: ${lessons.length} lessons with visuals on phone and desktop, Python checks passed, level exam opens the next level`);
