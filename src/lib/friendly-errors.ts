// Plain-language notes for the Python and NumPy errors learners meet most often. Each note says what
// the message usually means here and what to try; the original message is always shown as well.
import { tr } from "./i18n.ts";
interface Rule { test: RegExp; note: (m: RegExpMatchArray) => string }

const RULES: Rule[] = [
  { test: /operands could not be broadcast together with shapes? (\S+) (\S+)/,
    note: (m) => tr(`Two arrays with shapes ${m[1]} and ${m[2]} were combined element by element. Lined up from the right, each pair of sizes must be equal or one of them must be 1. Print the .shape of both, and reshape one (for example x[:, None] or x.reshape(-1, 1)) if a dimension is missing.`, `Dua array dengan shape ${m[1]} dan ${m[2]} digabung per elemen. Disejajarkan dari kanan, setiap pasangan ukuran harus sama atau salah satunya 1. Cetak .shape keduanya, lalu ubah bentuk salah satunya (misalnya x[:, None] atau x.reshape(-1, 1)) jika ada dimensi yang kurang.`) },
  { test: /matmul: Input operand \d+ has a mismatch in its core dimension|shapes \(.*\) and \(.*\) not aligned/,
    note: () => tr("For A @ B (or np.dot), the number of columns of A must equal the number of rows of B. Print both shapes; often one of them needs a transpose (.T).", "Untuk A @ B (atau np.dot), banyak kolom A harus sama dengan banyak baris B. Cetak kedua shape-nya; sering salah satunya perlu ditranspos (.T).") },
  { test: /cannot reshape array of size (\d+) into shape (\S+)/,
    note: (m) => tr(`reshape keeps every element, so the new shape ${m[2]} must hold exactly ${m[1]} of them. Use -1 for the one size you want NumPy to work out.`, `reshape mempertahankan semua elemen, jadi shape baru ${m[2]} harus memuat tepat ${m[1]} elemen. Pakai -1 untuk satu ukuran yang ingin dihitungkan NumPy.`) },
  { test: /index (-?\d+) is out of bounds for axis (\d+) with size (\d+)/,
    note: (m) => tr(`Axis ${m[2]} has ${m[3]} entries, numbered 0 to ${Number(m[3]) - 1}, so index ${m[1]} does not exist. Check the loop range or the axis you index.`, `Axis ${m[2]} punya ${m[3]} entri, bernomor 0 sampai ${Number(m[3]) - 1}, jadi indeks ${m[1]} tidak ada. Periksa rentang loop atau axis yang kamu indeks.`) },
  { test: /too many indices for array/,
    note: () => tr("The array has fewer dimensions than the indices you gave: a 1-D array takes a[i], not a[i, j]. Print .ndim and .shape to see what you have.", "Array-nya punya dimensi lebih sedikit daripada indeks yang kamu berikan: array 1-D memakai a[i], bukan a[i, j]. Cetak .ndim dan .shape untuk melihat isinya.") },
  { test: /truth value of an array with more than one element is ambiguous/,
    note: () => tr("if, and, or and not need one True or False, but a comparison of arrays gives one per element. Use .any() or .all(), and & | ~ (with parentheses) to combine conditions element by element.", "if, and, or, dan not butuh satu True atau False, tetapi perbandingan array memberi satu per elemen. Pakai .any() atau .all(), dan & | ~ (dengan kurung) untuk menggabungkan kondisi per elemen.") },
  { test: /setting an array element with a sequence|inhomogeneous shape/,
    note: () => tr("np.array got lists of different lengths, so the result would not be a rectangle. Check that every row has the same number of values.", "np.array menerima list dengan panjang berbeda, jadi hasilnya tidak berbentuk persegi panjang. Periksa bahwa setiap baris punya jumlah nilai yang sama.") },
  { test: /only integer scalar arrays can be converted|arrays used as indices must be of integer|indices must be integers/,
    note: () => tr("Indices must be whole numbers. A value computed with / or np.floor is a float: convert it with int(...) or .astype(int).", "Indeks harus bilangan bulat. Nilai yang dihitung dengan / atau np.floor bertipe float: ubah dengan int(...) atau .astype(int).") },
  { test: /'NoneType' object|NoneType/,
    note: () => tr("Something is None where a value was expected. The usual cause is a function that computes a result but never returns it: check that every path ends with return.", "Ada yang bernilai None padahal seharusnya berisi nilai. Penyebab yang biasa: fungsi menghitung hasil tetapi tidak pernah mengembalikannya. Periksa bahwa setiap jalur berakhir dengan return.") },
  { test: /object is not callable/,
    note: () => tr("Something that is not a function was called with (). A common cause is a variable that hides a function, such as sum = ... or max = ..., or a missing * between a number and a bracket.", "Sesuatu yang bukan fungsi dipanggil dengan (). Penyebab umum: variabel yang menutupi fungsi, seperti sum = ... atau max = ..., atau * yang hilang di antara angka dan kurung.") },
  { test: /name 'np' is not defined/,
    note: () => tr("NumPy is not imported in this code. Add import numpy as np at the top.", "NumPy belum diimpor di kode ini. Tambahkan import numpy as np di bagian atas.") },
  { test: /NameError: name '(\w+)' is not defined/,
    note: (m) => tr(`Python does not know the name ${m[1]}. Check the spelling, and that it is defined (or imported) before this line runs.`, `Python tidak mengenal nama ${m[1]}. Periksa ejaannya, dan pastikan nama itu didefinisikan (atau diimpor) sebelum baris ini berjalan.`) },
  { test: /IndentationError|TabError/,
    note: () => tr("The indentation does not match: every line in a block needs the same number of spaces, and a line ending in : needs an indented block after it.", "Indentasinya tidak cocok: setiap baris dalam satu blok butuh jumlah spasi yang sama, dan baris yang diakhiri : butuh blok berindentasi sesudahnya.") },
  { test: /SyntaxError/,
    note: () => tr("Python could not read the code. Look at the line shown, and the one before it, for a missing bracket, colon or quote.", "Python tidak bisa membaca kodenya. Lihat baris yang ditunjukkan, dan baris sebelumnya, untuk kurung, titik dua, atau tanda kutip yang hilang.") },
  { test: /ZeroDivisionError|divide by zero/,
    note: () => tr("A division by zero. For probabilities and normalising, add a small epsilon to the denominator or guard the case where it is 0.", "Pembagian dengan nol. Untuk probabilitas dan normalisasi, tambahkan epsilon kecil ke penyebut atau tangani kasus ketika penyebutnya 0.") },
  { test: /invalid value encountered|RuntimeWarning: overflow/,
    note: () => tr("The calculation produced nan or inf, for example 0/0, log(0) or exp of a large number. Clip the input (np.clip) or use the stable form from the lesson, such as subtracting the maximum before exp.", "Perhitungannya menghasilkan nan atau inf, misalnya 0/0, log(0), atau exp dari angka besar. Batasi input-nya (np.clip) atau pakai bentuk stabil dari pelajaran, seperti mengurangi nilai maksimum sebelum exp.") },
  { test: /KeyError: (.+)/,
    note: (m) => tr(`The dictionary has no key ${m[1].trim()}. Use d.get(key, default) or check with key in d first.`, `Dictionary itu tidak punya kunci ${m[1].trim()}. Pakai d.get(kunci, bawaan) atau periksa dulu dengan kunci in d.`) },
];

export function friendlyNote(message: string): string | null {
  for (const r of RULES) {
    const m = message.match(r.test);
    if (m) return r.note(m);
  }
  return null;
}
