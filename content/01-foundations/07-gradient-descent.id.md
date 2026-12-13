---
title: Gradient descent
summary: Optimizer di balik hampir semua machine learning, mengapa learning rate menentukan berhasil atau gagalnya, dan bagaimana mini-batch stokastik membuatnya sanggup menangani jutaan contoh.
---

## Berjalan menuruni bukit

Untuk meminimalkan loss $L(\mathbf w)$ kita mulai dari suatu titik lalu berulang kali mengambil langkah kecil melawan gradien:

<!-- formula: Update gradient descent -->
$$\mathbf w_{t+1} = \mathbf w_t - \eta\,\nabla L(\mathbf w_t)$$

$\eta > 0$ adalah **learning rate** (ukuran langkah). Gradien menunjuk ke atas bukit, jadi menguranginya berarti turun. Di dekat minimum gradiennya mengecil, sehingga langkahnya ikut mengecil dengan sendirinya.

## Learning rate

Ambil loss paling sederhana, $L(w) = \tfrac{a}{2}w^2$ dengan gradien $aw$. Satu langkah menghasilkan $w_{t+1} = (1 - \eta a)\,w_t$. Jadi:

- $0 < \eta < 1/a$: $w$ mengecil dengan mulus menuju 0.
- $1/a < \eta < 2/a$: $w$ melampaui dan berganti tanda setiap langkah, tetapi tetap konvergen.
- $\eta > 2/a$: $|1 - \eta a| > 1$ dan $w$ **divergen**, membesar setiap langkah.

Untuk loss dengan banyak arah, arah tercuram (kelengkungan terbesar) menentukan batasnya, sedangkan arah terdatar menentukan berapa banyak langkah yang kamu butuhkan. Jika kelengkungannya sangat berbeda (masalah yang **ill-conditioned**, misalnya fitur dengan skala yang sangat berbeda), gradient descent berzig-zag melintasi arah curam dan merayap di sepanjang arah datar. Ini salah satu alasan untuk [menstandarkan fitur](#/lesson/data-preprocessing), dan alasan [momentum dan Adam](#/lesson/optimizers) ada.

Resep praktis: coba learning rate pada skala log (1, 0.1, 0.01, ...), gambar loss terhadap langkah, dan pilih yang terbesar yang masih turun dengan mulus.

<!-- viz: gd-valley -->

## Konveksitas

Sebuah fungsi **konveks** jika ruas garis di antara dua titik mana pun pada grafiknya berada di atas grafik. Untuk loss konveks setiap minimum lokal adalah minimum global, jadi gradient descent dengan langkah yang cukup kecil menemukan parameter terbaik yang mungkin. Regresi linear dan logistik punya loss konveks; jaringan saraf tidak, karena itu pelatihannya bergantung pada inisialisasi dan keberuntungan dengan cara yang tidak terjadi pada model linear.

## Gradient descent stokastik dan mini-batch

Loss adalah rata-rata atas $n$ contoh, jadi gradiennya adalah rata-rata dari $n$ gradien per contoh. Dengan jutaan contoh, satu langkah butuh satu kali lintasan penuh atas data. **Stochastic gradient descent** (SGD) memperkirakan gradien dari **mini-batch** acak yang kecil $B$ sebagai gantinya:

<!-- formula: Perkiraan gradien mini-batch -->
$$\nabla L(\mathbf w) \approx \frac{1}{|B|}\sum_{i\in B}\nabla \ell_i(\mathbf w)$$

Perkiraan ini bernoise tetapi tidak bias, dan satu langkah hanya butuh $|B|$ contoh, bukan $n$. Dalam praktik:

- Acak data setiap **epoch** (satu lintasan atas semua contoh) lalu telusuri dalam batch berukuran 32 sampai 512.
- Noise-nya membuat SGD terus memantul di dekat minimum; menurunkan learning rate seiring waktu membuatnya tenang.
- Noise itu juga membantu jaringan saraf keluar dari daerah yang buruk, jadi noise adalah keuntungan sekaligus biaya.

<!-- exercise: gd | Gradient descent pada fungsi apa pun -->
Tulis `gradient_descent(grad, w0, lr, steps)` yang menerapkan aturan update sebanyak `steps` kali dan mengembalikan `w` terakhir serta list semua iterasinya (termasuk `w0`), sebagai `(w, history)`.

~~~checks
mencapai minimum (3, -1)
history berisi steps + 1 entri dan dimulai dari w0
satu langkah adalah w0 - lr * grad(w0)
dengan lr di atas 2 / kelengkungan (= 0.1 di sini) arah yang curam meledak
entri history adalah array terpisah, bukan objek sama yang diubah di tempat
~~~

<!-- hint: Simpan `w.copy()` di history; kalau tidak, setiap entri bisa menunjuk ke array yang sama. -->
<!-- /exercise -->

<!-- exercise: sgd | SGD mini-batch untuk regresi linear -->
Cocokkan model linear $\hat y = X\mathbf w$ (tanpa bias) dengan SGD mini-batch pada mean squared error. Tulis `sgd_linear(X, y, lr, epochs, batch_size, seed)`:

1. `rng = np.random.default_rng(seed)`, `w = np.zeros(d)`.
2. Setiap epoch: `order = rng.permutation(n)`, lalu untuk setiap potongan berurutan `idx` sepanjang `batch_size` ambil `Xb, yb = X[idx], y[idx]` dan update dengan gradien MSE batch itu, $\frac{2}{|B|}X_B^\top(X_B\mathbf w - \mathbf y_B)$.
3. Kembalikan `w`.

~~~checks
menemukan bobot yang dekat dengan bobot sebenarnya
berakhir dekat solusi least squares yang tepat
dengan batch_size = n ini menjadi gradient descent biasa
seed sama, hasil sama
~~~

<!-- hint: `for start in range(0, n, batch_size): idx = order[start:start + batch_size]` menelusuri urutan yang sudah diacak. -->
<!-- hint: Bagi dengan `len(idx)`, bukan `batch_size`: batch terakhir bisa lebih pendek. -->
<!-- /exercise -->

<!-- quiz -->
1. Loss latih naik turun dengan liar lalu menjadi `nan`. Apa penyebab yang paling mungkin?
   - [x] Learning rate terlalu besar
   - [ ] Learning rate terlalu kecil
   - [ ] Data latihnya terlalu sedikit
   > Ukuran langkah di atas batas stabil membuat setiap update melampaui lebih jauh daripada sebelumnya, sampai angkanya overflow.
2. Mengapa gradien mini-batch berguna meskipun bernoise?
   - [ ] Lebih akurat daripada gradien penuh
   - [x] Perkiraannya tidak bias dan biayanya hanya sebagian kecil dari satu lintasan penuh, jadi kamu bisa mengambil jauh lebih banyak langkah
   - [ ] Menjamin konvergen ke minimum global untuk loss apa pun
   > Rata-ratanya menunjuk ke arah yang sama dengan gradien penuh, dan banyak langkah murah yang bernoise mengalahkan sedikit langkah mahal yang tepat.
3. Satu fitur diukur dalam milimeter (nilainya sekitar 10 000) dan fitur lain berupa pecahan antara 0 dan 1. Apa yang terjadi pada gradient descent biasa?
   - [ ] Tidak ada, gradient descent mengabaikan skala fitur
   - [x] Permukaan loss sangat memanjang, memaksa learning rate kecil dan kemajuan yang sangat lambat di sepanjang fitur kecil
   - [ ] Konvergen lebih cepat karena fitur besar mendominasi
   > Skala yang sangat berbeda menciptakan kelengkungan yang sangat berbeda. Menstandarkan fitur membuat permukaannya bulat dan masalahnya well conditioned.
4. Untuk loss mana setiap minimum lokal dijamin merupakan minimum global?
   - [ ] Loss jaringan saraf dalam
   - [x] Loss konveks seperti least squares
   - [ ] Loss apa pun dengan gradien yang mulus
   > Konveksitas meniadakan lembah lokal yang terpisah. Loss jaringan saraf tidak konveks.
<!-- /quiz -->
