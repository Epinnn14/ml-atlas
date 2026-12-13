import type { Level as L } from "../lib/lesson.ts";
import { tr } from "../lib/i18n.ts";
import { LEVELS } from "../lib/lesson.ts";

const NAME: Record<L, [string, string]> = { beginner: ["Beginner", "Pemula"], intermediate: ["Intermediate", "Menengah"], advanced: ["Advanced", "Mahir"], senior: ["Senior", "Senior"] };

/** Difficulty as one to four filled steps plus the word, so it never relies on colour. */
export default function Level({ level }: { level: L }) {
  const n = LEVELS.indexOf(level) + 1;
  const name = tr(...NAME[level]);
  return (
    <span className="level" title={`${name} (${tr(`${n} of 4`, `${n} dari 4`)})`}>
      <span className="steps" aria-hidden="true">{LEVELS.map((_, i) => <i key={i} className={i < n ? "on" : ""} />)}</span>
      {name}
    </span>
  );
}
