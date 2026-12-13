// codepedia, the sister site for learning Python itself. Both sites live on epinnn14.github.io, so the
// chapters this learner has read there are in the same localStorage and can be shown here.
export const CODEPEDIA = "https://epinnn14.github.io/codepedia/";

const BASICS = ["intro", "variables", "operators", "strings", "input-output", "conditionals", "loops", "functions", "collections", "maps-sets", "oop", "interfaces", "errors", "modules", "files", "functional", "memory", "concurrency", "testing", "idioms"];
const DATA = ["numpy-arrays", "numpy-math", "pandas-dataframes", "pandas-analysis", "matplotlib", "data-project"];

/** codepedia's Python chapter titles, for links from lessons here. */
export const CHAPTERS: Record<string, string> = {
  functions: "Functions", collections: "Lists, arrays and tuples", "maps-sets": "Maps, dictionaries and sets", oop: "Classes, structs and objects",
  strings: "Strings and text", errors: "Errors and exceptions", modules: "Modules and packages", testing: "Testing", files: "Files and data formats",
  "numpy-arrays": "NumPy arrays", "numpy-math": "Calculating with NumPy", "pandas-dataframes": "pandas: tables of data",
  "pandas-analysis": "Cleaning and summarising data", matplotlib: "Charts with matplotlib", "data-project": "From data to an answer",
};

/** The Python each lesson leans on, as codepedia chapters. Lessons not listed use plain NumPy from earlier lessons. */
export const PYTHON_FOR: Record<string, string[]> = {
  "what-is-ml": ["functions", "collections"],
  "numpy-essentials": ["numpy-arrays", "numpy-math"],
  "linear-algebra": ["numpy-math"],
  "calculus-gradients": ["functions", "numpy-math"],
  probability: ["numpy-math"],
  "statistics-estimation": ["numpy-math", "matplotlib"],
  "gradient-descent": ["numpy-math"],
  "data-preprocessing": ["pandas-analysis", "numpy-math"],
  "linear-regression": ["numpy-math", "matplotlib"],
  "evaluation-metrics": ["numpy-arrays"],
  "cross-validation": ["numpy-arrays"],
  knn: ["numpy-math"],
  "naive-bayes": ["maps-sets", "numpy-math"],
  "decision-trees": ["functions", "maps-sets"],
  "k-means": ["numpy-math"],
  pca: ["numpy-math"],
  "neural-networks": ["numpy-math"],
  autograd: ["oop", "functions"],
  "word-embeddings": ["maps-sets", "numpy-math"],
  "time-series": ["pandas-dataframes", "numpy-math"],
  "recommender-systems": ["pandas-analysis", "numpy-math"],
  tokenization: ["strings", "maps-sets"],
  "ml-in-production": ["modules", "testing", "errors"],
};

export interface CodepediaStatus {
  basicsRead: number;
  basicsTotal: number;
  dataRead: number;
  dataTotal: number;
  /** Python level exams passed: beginner, intermediate, advanced */
  levels: number;
  read: Set<string>;
}

const list = (key: string): string[] => {
  try {
    const v = JSON.parse(localStorage.getItem(key) ?? "[]");
    return Array.isArray(v) ? v.filter((x) => typeof x === "string") : [];
  } catch { return []; }
};

export function codepediaStatus(): CodepediaStatus {
  const read = new Set(list("codepedia:read").filter((x) => x.startsWith("python/")).map((x) => x.slice(7)));
  const passed = new Set(list("codepedia:passed"));
  return {
    basicsRead: BASICS.filter((s) => read.has(s)).length,
    basicsTotal: BASICS.length,
    dataRead: DATA.filter((s) => read.has(s)).length,
    dataTotal: DATA.length,
    levels: ["beginner", "intermediate", "advanced"].filter((l) => passed.has(`python/level/${l}`)).length,
    read,
  };
}

export const chapterUrl = (slug: string) => `${CODEPEDIA}#/python/${slug}`;
