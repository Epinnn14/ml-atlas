---
title: Proyek mini: memprediksi harga rumah
summary: Level 1 dirangkai menjadi satu. Skalakan fitur, cocokkan model linear dengan gradient descent, dan periksa dengan jujur terhadap baseline pada data yang belum pernah dilihatnya.
---

## Tugasnya

Sebuah agen properti kecil punya tabel rumah: luas lantai, jumlah kamar, dan usia bangunan, beserta harga jual masing-masing. Mereka menginginkan model yang memprediksi harga rumah berikutnya. Kamu akan membangunnya hanya dengan NumPy dan gagasan-gagasan dari Level 1:

1. **Praproses**: letakkan fitur-fitur pada skala yang sama, hanya memakai data latih.
2. **Gradient descent**: cocokkan model linear dengan mengikuti gradien mean squared error.
3. **Evaluasi yang jujur**: bagi datanya, lalu bandingkan model dengan tebakan paling sederhana.

Setiap langkah diperiksa sendiri-sendiri. Langkah berikutnya dimulai dari versi langkah sebelumnya yang sudah berfungsi, jadi langkah yang macet tidak pernah menghalangi langkah berikutnya.

<!-- exercise: scale | Langkah 1: standarkan dengan statistik data latih -->
Tulis `standardize(X_train, X_test)` yang mengembalikan kedua matriks yang diskalakan ke rata-rata 0 dan simpangan baku 1 **per kolom**, memakai rata-rata dan simpangan baku `X_train` untuk keduanya. Kolom yang simpangan baku latihnya 0 sebaiknya dibagi dengan 1, sehingga tidak ada yang menjadi `nan`.

~~~checks
kolom-kolom latih punya rata-rata 0 dan simpangan baku 1
baris tes diskalakan dengan rata-rata dan simpangan baku data latih
kolom konstan menjadi 0, bukan nan
array input tidak diubah
~~~

<!-- hint: Hitung `mean` dan `std` dengan `axis=0`, lalu `np.where(std == 0, 1.0, std)`. -->
<!-- hint: Kembalikan `(X_train - mean) / std, (X_test - mean) / std`: broadcasting mengerjakan setiap baris sekaligus. -->
<!-- /exercise -->

## Mencocokkan model

Modelnya $\hat y = X\mathbf w + b$. Mean squared error dan gradien-gradiennya adalah

<!-- formula: Gradien MSE untuk model linear dengan bias -->
$$\frac{\partial L}{\partial \mathbf w} = \frac{2}{n} X^\top(\hat{\mathbf y} - \mathbf y), \qquad \frac{\partial L}{\partial b} = \frac{2}{n}\sum_i (\hat y_i - y_i)$$

Pada fitur yang sudah distandarkan, satu learning rate cocok untuk setiap bobot, dan itulah alasan langkah 1 dikerjakan lebih dulu.

<!-- exercise: fit | Langkah 2: cocokkan dengan gradient descent -->
Tulis `fit_gd(X, y, lr=0.1, steps=500)`. Mulai dari `w = np.zeros(d)` dan `b = 0.0`, terapkan update gradient descent sebanyak `steps` kali memakai gradien di atas, lalu kembalikan `(w, b, losses)` dengan `losses` berisi MSE **sebelum** setiap update (jadi berisi `steps` entri).

~~~checks
setelah cukup banyak langkah hasilnya sama dengan least squares yang tepat
losses berisi satu entri per langkah dan yang pertama adalah loss dari w = 0, b = 0
dengan learning rate yang masuk akal, loss turun di setiap langkah
satu langkah dari nol menggeser w dan b sebesar gradiennya
~~~

<!-- hint: Di dalam loop: `err = X @ w + b - y`, catat `np.mean(err ** 2)`, lalu perbarui keduanya. -->
<!-- hint: Hitung kedua gradien dari `err` yang sama sebelum mengubah `w`, sehingga `b` memakai prediksi lama. -->
<!-- /exercise -->

## Apakah modelnya bagus?

Error tes sendirian hampir tidak bermakna. Bandingkan dengan **baseline** yang mengabaikan fitur dan selalu memprediksi rata-rata harga latih. Model yang layak dipertahankan mengalahkan baseline dengan jelas pada data yang belum pernah dilihatnya.

<!-- exercise: report | Langkah 3: bagi, latih, bandingkan -->
Tulis `train_and_report(X, y, seed=0)`:

1. Acak dengan `order = np.random.default_rng(seed).permutation(len(y))`; 80% pertama (dibulatkan ke bawah, `int(0.8 * n)`) adalah training set, sisanya test set.
2. Standarkan dengan `standardize`, cocokkan dengan `fit_gd(X_train, y_train, lr=0.1, steps=1000)`.
3. Kembalikan dictionary berisi `"train_mse"`, `"test_mse"`, dan `"baseline_mse"` (MSE tes dari selalu memprediksi rata-rata `y_train`).

Versi langkah 1 dan 2 yang sudah berfungsi ada di kode awal.

~~~checks
mengembalikan train_mse, test_mse, dan baseline_mse
memakai pembagian 80/20 dari seed: error tesnya sama dengan pencocokan tepat pada pembagian itu
baseline memprediksi rata-rata data latih
model jauh lebih baik daripada baseline pada data yang belum pernah dilihat
~~~

<!-- hint: `tr, te = order[:cut], order[cut:]`, lalu `Xtr, Xte = standardize(X[tr], X[te])`. -->
<!-- hint: Error baseline-nya `np.mean((y[tr].mean() - y[te]) ** 2)`. -->
<!-- /exercise -->

## Yang sudah kamu bangun

Pipeline regresi yang lengkap dan jujur: penskalaan yang dicocokkan hanya pada data latih, model yang dilatih dengan gradient descent, dan skor tes yang bermakna karena dibandingkan dengan baseline. Setiap model di Level 2 mengikuti tiga langkah yang sama; hanya langkah tengahnya yang berubah.

<!-- quiz -->
1. Mengapa fitur tes diskalakan dengan rata-rata dan simpangan baku data latih?
   - [x] Test set mewakili data masa depan, yang statistiknya tidak kamu ketahui saat melatih
   - [ ] Lebih cepat
   - [ ] Test set terlalu kecil untuk punya rata-rata
   > Memakai statistik tes membocorkan informasi dari data yang seharusnya dipakai untuk menilai model.
2. MSE tes model 900 dan MSE baseline 950. Apa artinya?
   - [ ] Modelnya bagus, karena 900 lebih kecil dari 950
   - [x] Fitur-fiturnya hanya sedikit menambah; model hampir tidak lebih baik daripada menebak rata-rata
   - [ ] Baseline-nya rusak
   > Model yang berguna mengalahkan baseline dengan selisih lebar, bukan beberapa persen saja.
3. Mengapa standardisasi membantu gradient descent di sini?
   - [x] Dengan fitur pada skala yang sama, satu learning rate cocok untuk setiap bobot
   - [ ] Menghilangkan noise dari data
   - [ ] Membuat fungsi loss menjadi linear
   > Pada data yang tidak diskalakan, luas lantai dalam meter persegi akan butuh langkah jauh lebih kecil daripada jumlah kamar, jadi arah yang curam divergen sementara arah yang datar hampir tidak bergerak.
<!-- /quiz -->
