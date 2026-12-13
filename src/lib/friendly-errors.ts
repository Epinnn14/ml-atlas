// Plain-language notes for the Python and NumPy errors learners meet most often. Each note says what
// the message usually means here and what to try; the original message is always shown as well.
interface Rule { test: RegExp; note: (m: RegExpMatchArray) => string }

const RULES: Rule[] = [
  { test: /operands could not be broadcast together with shapes? (\S+) (\S+)/,
    note: (m) => `Two arrays with shapes ${m[1]} and ${m[2]} were combined element by element. Lined up from the right, each pair of sizes must be equal or one of them must be 1. Print the .shape of both, and reshape one (for example x[:, None] or x.reshape(-1, 1)) if a dimension is missing.` },
  { test: /matmul: Input operand \d+ has a mismatch in its core dimension|shapes \(.*\) and \(.*\) not aligned/,
    note: () => "For A @ B (or np.dot), the number of columns of A must equal the number of rows of B. Print both shapes; often one of them needs a transpose (.T)." },
  { test: /cannot reshape array of size (\d+) into shape (\S+)/,
    note: (m) => `reshape keeps every element, so the new shape ${m[2]} must hold exactly ${m[1]} of them. Use -1 for the one size you want NumPy to work out.` },
  { test: /index (-?\d+) is out of bounds for axis (\d+) with size (\d+)/,
    note: (m) => `Axis ${m[2]} has ${m[3]} entries, numbered 0 to ${Number(m[3]) - 1}, so index ${m[1]} does not exist. Check the loop range or the axis you index.` },
  { test: /too many indices for array/,
    note: () => "The array has fewer dimensions than the indices you gave: a 1-D array takes a[i], not a[i, j]. Print .ndim and .shape to see what you have." },
  { test: /truth value of an array with more than one element is ambiguous/,
    note: () => "if, and, or and not need one True or False, but a comparison of arrays gives one per element. Use .any() or .all(), and & | ~ (with parentheses) to combine conditions element by element." },
  { test: /setting an array element with a sequence|inhomogeneous shape/,
    note: () => "np.array got lists of different lengths, so the result would not be a rectangle. Check that every row has the same number of values." },
  { test: /only integer scalar arrays can be converted|arrays used as indices must be of integer|indices must be integers/,
    note: () => "Indices must be whole numbers. A value computed with / or np.floor is a float: convert it with int(...) or .astype(int)." },
  { test: /'NoneType' object|NoneType/,
    note: () => "Something is None where a value was expected. The usual cause is a function that computes a result but never returns it: check that every path ends with return." },
  { test: /object is not callable/,
    note: () => "Something that is not a function was called with (). A common cause is a variable that hides a function, such as sum = ... or max = ..., or a missing * between a number and a bracket." },
  { test: /name 'np' is not defined/,
    note: () => "NumPy is not imported in this code. Add import numpy as np at the top." },
  { test: /NameError: name '(\w+)' is not defined/,
    note: (m) => `Python does not know the name ${m[1]}. Check the spelling, and that it is defined (or imported) before this line runs.` },
  { test: /IndentationError|TabError/,
    note: () => "The indentation does not match: every line in a block needs the same number of spaces, and a line ending in : needs an indented block after it." },
  { test: /SyntaxError/,
    note: () => "Python could not read the code. Look at the line shown, and the one before it, for a missing bracket, colon or quote." },
  { test: /ZeroDivisionError|divide by zero/,
    note: () => "A division by zero. For probabilities and normalising, add a small epsilon to the denominator or guard the case where it is 0." },
  { test: /invalid value encountered|RuntimeWarning: overflow/,
    note: () => "The calculation produced nan or inf, for example 0/0, log(0) or exp of a large number. Clip the input (np.clip) or use the stable form from the lesson, such as subtracting the maximum before exp." },
  { test: /KeyError: (.+)/,
    note: (m) => `The dictionary has no key ${m[1].trim()}. Use d.get(key, default) or check with key in d first.` },
];

export function friendlyNote(message: string): string | null {
  for (const r of RULES) {
    const m = message.match(r.test);
    if (m) return r.note(m);
  }
  return null;
}
