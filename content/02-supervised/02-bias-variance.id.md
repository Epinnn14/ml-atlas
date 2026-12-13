---
title: Overfitting dan tarik-ulur bias–varians
summary: Mengapa model yang lebih fleksibel bisa memprediksi lebih buruk, bagaimana error tes terbagi menjadi bias, varians, dan noise, dan bagaimana validation set memberi tahu seberapa banyak fleksibilitas yang didukung data.
---

## Underfitting dan overfitting

Cocokkan polinomial dengan derajat yang makin tinggi ke dua puluh titik bernoise dari sebuah kurva yang mulus:

- **Derajat 1**: garis lurus meleset dari kurva di mana-mana. Error latih dan error tes sama-sama tinggi. Modelnya terlalu sederhana: **underfitting**.
- **Derajat 4**: mengikuti kurva, mengabaikan sebagian besar noise. Kedua error rendah.
- **Derajat 15**: melewati hampir setiap titik latih dan berayun liar di antaranya. Error latih hampir nol, error tes sangat besar: **overfitting**.

Error latih selalu turun seiring bertambahnya fleksibilitas. Error tes turun, lalu naik lagi. Seluruh isi pelajaran ini adalah tentang menemukan dasar huruf U itu.

## Fitur polinomial

Polinomial berderajat $p$ dalam satu variabel adalah model linear pada fitur $(1, x, x^2, \dots, x^p)$:

<!-- formula: Regresi polinomial -->
$$\hat y = w_0 + w_1 x + w_2 x^2 + \dots + w_p x^p$$

Jadi kita bisa mencocokkannya dengan [least squares](#/lesson/linear-regression) biasa. Matriks pangkat-pangkat itu disebut **matriks Vandermonde**. Untuk derajat tinggi, skalakan dulu $x$ ke kira-kira $[-1, 1]$, kalau tidak kolom-kolomnya berbeda sampai banyak orde besaran.

<!-- viz: poly-degree -->

## Dekomposisinya

Bayangkan mengambil banyak training set dari sumber yang sama dan mencocokkan jenis model yang sama ke masing-masing. Pada input tetap $x$, dengan fungsi sebenarnya $f$ dan varians noise $\sigma^2$, ekspektasi squared error dari model hasil pencocokan $\hat f$ terbagi menjadi tiga bagian:

<!-- formula: Dekomposisi bias–varians -->
$$\mathbb E\big[(y - \hat f(x))^2\big] = \underbrace{\big(\mathbb E[\hat f(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\operatorname{Var}\big[\hat f(x)\big]}_{\text{varians}} + \underbrace{\sigma^2}_{\text{noise}}$$

- **Bias**: seberapa jauh rata-rata model hasil pencocokan dari kebenaran. Model sederhana punya bias tinggi.
- **Varians**: seberapa besar hasil pencocokan berubah dari satu training set ke yang lain. Model fleksibel punya varians tinggi.
- **Noise**: bagian yang tidak bisa dihilangkan model mana pun.

Membuat model lebih fleksibel menukar bias dengan varians. Data yang lebih banyak menurunkan varians tanpa menaikkan bias, karena itu dataset besar memungkinkan model besar.

## Memilih fleksibilitas dengan validation set

Kamu tidak bisa memilih derajat berdasarkan error latih (selalu memilih model yang paling fleksibel) dan tidak boleh memilihnya berdasarkan error tes (karena skor tes tidak lagi menjadi perkiraan yang jujur). Bagi menjadi tiga:

1. **Training set**: mencocokkan parameter.
2. **Validation set**: membandingkan pengaturan seperti derajat, dan memilih yang terbaik.
3. **Test set**: disentuh sekali, di bagian paling akhir, untuk melaporkan hasilnya.

[Cross-validation](#/lesson/cross-validation) melakukan langkah 2 dengan lebih efisien ketika data sedikit.

## Learning curve

Gambar error latih dan error validasi terhadap banyaknya contoh latih:

- Keduanya tinggi dan berdekatan: **bias tinggi**. Data tambahan tidak akan membantu; pakai model yang lebih fleksibel atau fitur yang lebih baik.
- Latih rendah, validasi jauh lebih tinggi, selisihnya mengecil seiring data bertambah: **varians tinggi**. Lebih banyak data, [regularisasi](#/lesson/regularization), atau model yang lebih sederhana akan membantu.

<!-- exercise: poly-features | Fitur polinomial -->
Tulis `poly_features(x, degree)` yang mengubah array 1-D sepanjang $n$ menjadi matriks $(n, \text{degree}+1)$ dengan kolom $x^0, x^1, \dots, x^{\text{degree}}$.

~~~checks
derajat 2 pada [1, 2, 3]
shape-nya (n, degree + 1)
derajat 0 adalah satu kolom berisi satu
sama dengan np.vander dengan pangkat menaik
~~~

<!-- hint: Mem-broadcast kolom `x[:, None]` terhadap baris pangkat `np.arange(degree + 1)` membangun seluruh matriks. -->
<!-- /exercise -->

<!-- exercise: best-degree | Memilih derajat dengan validation set -->
Tulis `validation_errors(x_tr, y_tr, x_val, y_val, degrees)` yang, untuk setiap derajat, mencocokkan least squares pada fitur polinomial data latih dan mengembalikan list mean squared error **validasi**, dengan urutan yang sama seperti `degrees`. Fungsi bantu `poly_features` sudah disediakan. Lalu `best_degree(...)` mengembalikan derajat dengan error validasi terendah.

~~~checks
mengembalikan satu error validasi per derajat
derajat 1 underfit dan derajat 16 overfit dibanding yang terbaik
error latihnya sendiri selalu turun (karena itulah kita memvalidasi)
derajat yang dipilih sedang
~~~

<!-- hint: Cocokkan dengan `np.linalg.lstsq(poly_features(x_tr, p), y_tr, rcond=None)[0]`, lalu evaluasi pada `poly_features(x_val, p)`. -->
<!-- /exercise -->

<!-- quiz -->
1. Error latih 0.01, error validasi 0.45. Apa masalah yang paling mungkin?
   - [ ] Bias tinggi
   - [x] Varians tinggi (overfitting)
   - [ ] Regularisasi terlalu kuat
   > Model yang cocok hampir sempurna dengan data latihnya tetapi buruk dalam generalisasi telah mempelajari noise di training set.
2. Error latih dan error validasi sama-sama tinggi dan hampir sama. Apa yang paling membantu?
   - [ ] Mengumpulkan jauh lebih banyak data
   - [x] Model yang lebih fleksibel atau fitur yang lebih informatif
   - [ ] Regularisasi yang lebih kuat
   > Modelnya terlalu sederhana untuk menangkap pola (bias tinggi). Data tambahan terutama mengurangi varians, yang bukan masalahnya di sini.
3. Mengapa tidak memilih derajat polinomial berdasarkan error pada test set?
   - [x] Skor tes lalu menjadi bagian dari pemilihan model dan tidak lagi menjadi perkiraan kinerja sebenarnya yang tidak bias
   - [ ] Test set terlalu kecil untuk menghitung error
   - [ ] Error tes tidak bergantung pada derajat
   > Data apa pun yang dipakai untuk membuat pilihan menjadi data latih yang menyamar. Simpan test set untuk laporan akhir.
4. Bagian mana dari ekspektasi error yang tidak bisa dihilangkan model mana pun?
   - [ ] Bias
   - [ ] Varians
   - [x] Noise $\sigma^2$
   > Bahkan fungsi sebenarnya tidak bisa memprediksi bagian acak dari $y$.
<!-- /quiz -->
