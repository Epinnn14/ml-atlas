import { friendlyNote } from "../lib/friendly-errors.ts";
import { tr } from "../lib/i18n.ts";

/** A short explanation under an error message, when the error is one we know. */
export default function ErrorNote({ message }: { message: string | null | undefined }) {
  const note = message ? friendlyNote(message) : null;
  return note ? <p className="err-note"><strong>{tr("What this usually means: ", "Biasanya artinya: ")}</strong>{note}</p> : null;
}
