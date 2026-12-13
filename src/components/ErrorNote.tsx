import { friendlyNote } from "../lib/friendly-errors.ts";

/** A short explanation under an error message, when the error is one we know. */
export default function ErrorNote({ message }: { message: string | null | undefined }) {
  const note = message ? friendlyNote(message) : null;
  return note ? <p className="err-note"><strong>What this usually means: </strong>{note}</p> : null;
}
