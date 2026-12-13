import type { RunResult } from "../py/runner.ts";
import { tr } from "../lib/i18n.ts";
import ErrorNote from "./ErrorNote.tsx";

export function Output({ r }: { r: RunResult }) {
  const empty = !r.stdout && !r.error && r.figures.length === 0;
  return (
    <div className="output">
      {r.stdout && <pre>{r.stdout}</pre>}
      {r.error && <pre className="err">{r.error}</pre>}
      <ErrorNote message={r.error} />
      {r.figures.map((f, i) => <img key={i} src={`data:image/png;base64,${f}`} alt={tr(`Figure ${i + 1} drawn by the code`, `Gambar ${i + 1} yang digambar oleh kode`)} />)}
      {empty && <p className="muted small">{tr(`The code ran in ${r.ms} ms and printed nothing. Use print() to see values.`, `Kode berjalan dalam ${r.ms} ms dan tidak mencetak apa pun. Pakai print() untuk melihat nilai.`)}</p>}
    </div>
  );
}
