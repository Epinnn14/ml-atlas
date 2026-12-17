import { lazy, Suspense, useEffect, useState } from "react";
import { getLocale, setLocale, tr } from "./lib/i18n.ts";
import { usePyStatus, warmUp } from "./py/runner.ts";
import Home from "./pages/Home.tsx";
const LessonPage = lazy(() => import("./pages/LessonPage.tsx"));
const Formulas = lazy(() => import("./pages/Formulas.tsx"));
const Playground = lazy(() => import("./pages/Playground.tsx"));
const LevelExam = lazy(() => import("./pages/LevelExam.tsx"));
const Review = lazy(() => import("./pages/Review.tsx"));
const Project = lazy(() => import("./pages/Project.tsx"));
import { STAGES } from "./lib/levels.ts";
import Search from "./components/Search.tsx";
import { lessonById, PROJECTS } from "./content.ts";
import { CODEPEDIA, DATA_ATLAS } from "./lib/codepedia.ts";
import Footer from "./components/Footer.tsx";

function useRoute(): string[] {
  const read = () => window.location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  const [r, setR] = useState(read);
  useEffect(() => {
    const on = () => { setR(read()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return r;
}

type Theme = "light" | "dark";
function useTheme(): [Theme, () => void] {
  const sys = () => (window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  const [t, setT] = useState<Theme>(() => (document.documentElement.dataset.theme as Theme) || sys());
  useEffect(() => {
    document.documentElement.dataset.theme = t;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", t === "dark" ? "#15171b" : "#f6f4ee");
  }, [t]);
  return [t, () => {
    const next = t === "dark" ? "light" : "dark";
    try { localStorage.setItem("ml-atlas:theme", next); } catch { /* ignore */ }
    setT(next);
  }];
}

function PyBadge() {
  const [s, why] = usePyStatus();
  const text = {
    idle: tr("Python not started", "Python belum menyala"), loading: tr("Starting Python…", "Menyalakan Python…"), ready: tr("Python ready", "Python siap"),
    running: tr("Running…", "Menjalankan…"), failed: tr("Python failed to start", "Python gagal menyala"),
  }[s];
  return (
    <span className={`py-badge ${s}`} title={s === "failed" ? why : tr("Python runs inside your browser, nothing is sent anywhere.", "Python berjalan di dalam browsermu, tidak ada yang dikirim ke mana pun.")}>
      <span className="dot" aria-hidden="true" />{text}
    </span>
  );
}

export default function App() {
  const route = useRoute();
  const [theme, toggle] = useTheme();
  const page = route[0] ?? "";
  // start Python as soon as a page with code is open
  useEffect(() => { if (page === "lesson" || page === "playground" || page === "level") warmUp().catch(() => {}); }, [page]);

  let body;
  if (page === "lesson" && route[1] && lessonById.has(route[1])) body = <LessonPage key={route[1]} meta={lessonById.get(route[1])!} />;
  else if (page === "level" && STAGES.some((s) => String(s.n) === route[1])) body = <LevelExam key={route[1]} stage={STAGES.find((s) => String(s.n) === route[1])!} />;
  else if (page === "formulas") body = <Formulas />;
  else if (page === "review") body = <Review />;
  else if (page === "project" && PROJECTS.some((x) => String(x.stage) === route[1])) body = <Project key={route[1]} project={PROJECTS.find((x) => String(x.stage) === route[1])!} />;
  else if (page === "playground") body = <Playground />;
  else if (page === "" ) body = <Home />;
  else body = (
    <main id="main" className="page narrow">
      <h1>{tr("Page not found", "Halaman tidak ditemukan")}</h1>
      <p>{tr("There is nothing at this address.", "Tidak ada apa pun di alamat ini.")} <a href="#/">{tr("Go to the curriculum", "Ke kurikulum")}</a>.</p>
    </main>
  );

  return (
    <>
      <a className="skip" href="#main" onClick={(e) => { e.preventDefault(); document.getElementById("main")?.focus(); }}>{tr("Skip to content", "Langsung ke isi")}</a>
      <header className="top">
        <a className="brand" href="#/" aria-label={tr("ML Atlas, home", "ML Atlas, beranda")}>
          <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true"><rect width="32" height="32" rx="6" fill="var(--accent)" /><path d="M6 22c4-1 6-9 10-9s6 6 10 5" stroke="var(--on-accent)" strokeWidth="2.4" fill="none" strokeLinecap="round" /><circle cx="16" cy="13" r="2.4" fill="var(--on-accent)" /></svg>
          <span>ML Atlas</span>
        </a>
        <nav aria-label={tr("Main", "Utama")}>
          <a href="#/" aria-current={page === "" || page === "lesson" ? "page" : undefined}>{tr("Curriculum", "Kurikulum")}</a>
          <a href="#/formulas" aria-current={page === "formulas" ? "page" : undefined}>{tr("Formulas", "Rumus")}</a>
          <a href="#/playground" aria-current={page === "playground" ? "page" : undefined}>Playground</a>
          <a className="site-jump" href={CODEPEDIA} aria-label={tr("codepedia: learn Python first", "codepedia: belajar Python dulu")}>codepedia</a>
          <a className="site-jump" href={DATA_ATLAS} aria-label={tr("data-atlas: SQL, data analysis and engineering", "data-atlas: SQL, analisis dan engineering data")}>data-atlas</a>
        </nav>
        <Search />
        <PyBadge />
        <div className="seg" role="group" aria-label={tr("Language", "Bahasa")}>
          {(["en", "id"] as const).map((l) => (
            <button key={l} type="button" lang={l} aria-pressed={getLocale() === l} onClick={() => setLocale(l)}>{l.toUpperCase()}</button>
          ))}
        </div>
        <button className="icon-btn" onClick={toggle} aria-label={theme === "dark" ? tr("Use light theme", "Pakai tema terang") : tr("Use dark theme", "Pakai tema gelap")} title={theme === "dark" ? tr("Light theme", "Tema terang") : tr("Dark theme", "Tema gelap")}>
          {theme === "dark"
            ? <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><circle cx="12" cy="12" r="4.5" fill="none" stroke="currentColor" strokeWidth="1.8" /><path d="M12 2v2.5M12 19.5V22M2 12h2.5M19.5 12H22M4.9 4.9l1.8 1.8M17.3 17.3l1.8 1.8M4.9 19.1l1.8-1.8M17.3 6.7l1.8-1.8" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" /></svg>
            : <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round" /></svg>}
        </button>
      </header>
      <Suspense fallback={<main id="main" className="page"><p className="muted">{tr("Loading…", "Memuat…")}</p></main>}>{body}</Suspense>
      <Footer key={route.join("/")} />
    </>
  );
}
