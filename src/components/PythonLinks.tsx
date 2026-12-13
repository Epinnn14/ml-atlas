// The codepedia chapters that teach the Python a lesson uses, for a quick refresher.
import { chapterUrl, CHAPTERS, codepediaStatus, PYTHON_FOR } from "../lib/codepedia.ts";

export default function PythonLinks({ lesson }: { lesson: string }) {
  const slugs = PYTHON_FOR[lesson];
  if (!slugs?.length) return null;
  const read = codepediaStatus().read;
  return (
    <p className="py-links small">
      <span className="muted">Python used here, explained in codepedia: </span>
      {slugs.map((s, i) => (
        <span key={s}>
          {i > 0 && " · "}
          <a href={chapterUrl(s)}>{CHAPTERS[s]}</a>
          {read.has(s) && <span className="tick"> ✓<span className="sr-only"> (read)</span></span>}
        </span>
      ))}
    </p>
  );
}
