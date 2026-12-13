---
title: Tokenisasi dan BPE
summary: Bagaimana teks menjadi bilangan bulat yang dibaca model bahasa. Karakter lawan kata lawan subkata, algoritma byte-pair encoding langkah demi langkah, dan cara-cara mengejutkan tokenisasi membentuk apa yang bisa dilakukan model.
---

## Mengapa harus tokenisasi

Model butuh kosakata simbol yang berhingga, masing-masing dipetakan ke sebuah [embedding](#/lesson/word-embeddings). Pilihan simbolnya adalah tarik-ulur:

| Satuan | Kosakata | Panjang barisan | Masalah |
|---|---|---|---|
| Karakter atau byte | sangat kecil (256 byte) | sangat panjang | model harus mempelajari ejaan, dan biaya attention tumbuh seiring panjang |
| Kata | sangat besar (jutaan, dengan nama, salah ketik, imbuhan) | pendek | kata yang tidak dikenal, tidak ada berbagi antara "lari" dan "berlari" |
| **Subkata** | 30 ribu–200 ribu | sedang | kompromi yang standar |

Tokenizer subkata mempertahankan kata yang sering muncul secara utuh ("the", "machine") dan memecah kata langka menjadi potongan ("tokenisation" → "token", "isation"), jadi string apa pun bisa dikodekan dan pola yang umum menjadi murah.

## Byte-pair encoding

BPE membangun kosakata dari bawah ke atas dari sebuah korpus latih:

1. Mulai dengan setiap kata dipecah menjadi karakter (atau byte), dengan frekuensi kata dihitung.
2. Hitung setiap pasangan simbol yang bersebelahan, diberi bobot frekuensi kata.
3. **Gabungkan** pasangan yang paling sering menjadi simbol baru, di mana pun ia muncul.
4. Ulangi sampai kosakata mencapai ukuran target.

Daftar penggabungan yang berurutan itulah *tokenizer*-nya. Untuk mengodekan teks baru, pecah menjadi karakter lalu terapkan penggabungan yang dipelajari sesuai urutan dipelajarinya. BPE tingkat byte (sejak GPT-2) dimulai dari 256 nilai byte, jadi setiap string yang mungkin, dalam bahasa apa pun atau dengan emoji, bisa direpresentasikan tanpa token "tidak dikenal". WordPiece (BERT) dan metode Unigram (SentencePiece) adalah kerabat dekat yang memilih penggabungan atau potongan menurut likelihood alih-alih hitungan mentah.

<!-- viz: bpe -->

## Banyaknya token itu penting

- **Biaya dan konteks**: model ditagih dan dibatasi per token. Bahasa yang kurang terwakili dalam data latih tokenizer butuh beberapa kali lebih banyak token untuk kalimat yang sama, membuatnya lebih lambat, lebih mahal, dan memberinya konteks efektif yang lebih sedikit.
- **Aritmetika dan ejaan**: "1234567" bisa dipecah menjadi potongan seperti "123", "45", "67", yang menyembunyikan struktur digitnya; meminta model menghitung huruf dalam sebuah kata itu sulit ketika ia tidak pernah melihat hurufnya.
- **Spasi di depan**: " cat" dan "cat" biasanya token yang berbeda, karena itulah prompt peka terhadap spasi di akhir.
- **Kompresi**: tokenizer yang baik rata-rata memuat sekitar 3–4 karakter bahasa Inggris per token.

## Token khusus

Kosakata juga menyisihkan token tanpa makna teks: awal dan akhir barisan, padding, pemisah, dan di model chat penanda giliran sistem, pengguna, dan asisten. Token-token ini tidak boleh dihasilkan dari pengodean teks pengguna biasa, kalau tidak pengguna bisa memalsukan batas giliran.

<!-- exercise: pair-counts | Menghitung pasangan dan menggabungkan -->
Kata-kata diberikan sebagai dict yang memetakan tuple simbol ke frekuensinya, misalnya `{("l","o","w"): 5}`. Tulis `pair_counts(vocab)` yang mengembalikan dict dari pasangan simbol bersebelahan ke total frekuensinya, dan `merge(vocab, pair)` yang mengembalikan dict baru dengan setiap kemunculan `pair` di dalam sebuah kata diganti oleh simbol gabungannya (telusuri dari kiri ke kanan, tanpa tumpang tindih).

~~~checks
pasangan diberi bobot frekuensi kata
menggabungkan ('l', 'o') menggantinya di setiap kata
('a', 'a') di 'aaa' digabung sekali dari kiri
~~~
<!-- /exercise -->

<!-- exercise: bpe | Melatih BPE dan mengodekan -->
Tulis `train_bpe(word_freqs, n_merges)` dengan `word_freqs` memetakan kata (string) ke hitungannya. Pecah setiap kata menjadi karakter, lalu ulangi sebanyak `n_merges` kali: cari pasangan yang paling sering (jika seri, pilih pasangan **terkecil secara leksikografis**), gabungkan, dan catat. Kembalikan list penggabungannya. Lalu `encode(word, merges)` memecah sebuah kata menjadi karakter dan menerapkan penggabungan secara berurutan. Fungsi bantu `pair_counts` dan `merge` sudah disediakan. Berhenti lebih awal jika tidak ada pasangan tersisa.

~~~checks
penggabungan pertama mengikuti hitungannya: (e, s) dan (es, t) yang paling sering
seri diputuskan oleh pasangan terkecil
pengodean menerapkan penggabungan secara berurutan dan menangani kata yang belum pernah dilihat
tidak ada pasangan lagi berarti tidak ada penggabungan lagi
~~~

<!-- hint: `min(counts, key=lambda p: (-counts[p], p))` memilih pasangan yang paling sering dan, jika seri, yang terkecil. -->
<!-- /exercise -->

<!-- quiz -->
1. Mengapa model bahasa modern memakai token subkata alih-alih kata utuh?
   - [x] String apa pun bisa dikodekan dengan kosakata berukuran sedang, dan kata yang sering muncul tetap menjadi satu token
   - [ ] Subkata membuat setiap barisan lebih pendek daripada kata
   - [ ] Kata tidak bisa di-embed
   > Kosakata kata meledak dan tetap melewatkan kata baru; karakter membuat barisan sangat panjang.
2. Apa output yang dipelajari dari pelatihan BPE?
   - [ ] Sebuah jaringan saraf
   - [x] Daftar penggabungan yang berurutan (dan kosakata yang dihasilkannya)
   - [ ] Probabilitas untuk setiap kata
   > Pengodean memutar ulang penggabungan sesuai urutan dipelajarinya.
3. Mengapa kalimat yang sama bisa butuh lebih banyak token dalam bahasa Indonesia daripada bahasa Inggris di sebagian tokenizer?
   - [ ] Kata bahasa Indonesia selalu lebih panjang
   - [x] Jika tokenizer dilatih terutama pada bahasa Inggris, lebih sedikit pola bahasa Indonesia yang menjadi token gabungan
   - [ ] Tokenizer hanya mendukung bahasa Inggris
   > Penggabungan mencerminkan korpus latihnya; bahasa yang kurang terwakili dipecah menjadi lebih banyak potongan.
4. Mengapa tokenizer BPE tingkat byte tidak pernah butuh token "tidak dikenal"?
   - [x] Ia dimulai dari semua 256 nilai byte, jadi teks apa pun bisa direpresentasikan sebagai byte
   - [ ] Ia menghapus karakter yang tidak dikenal
   - [ ] Kosakatanya memuat setiap kata yang mungkin
   > Karakter langka kembali ke byte-byte individualnya.
<!-- /quiz -->
