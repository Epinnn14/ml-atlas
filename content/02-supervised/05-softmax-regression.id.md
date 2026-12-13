---
title: Regresi softmax
summary: Regresi logistik untuk banyak kelas. Satu skor per kelas, softmax mengubah skor menjadi sebaran probabilitas, dan gradiennya lagi-lagi fitur dikalikan error.
---

## Satu skor per kelas

Dengan $K$ kelas (digit 0–9, sepuluh kategori produk) kita memberi setiap kelas $k$ vektor bobot $\mathbf w_k$ dan bias $b_k$ sendiri, lalu menghitung skor, atau **logit**, $z_k = \mathbf w_k^\top\mathbf x + b_k$. Dengan menumpuk vektor-vektor bobot sebagai kolom $W \in \mathbb{R}^{d\times K}$, semua logit untuk semua contoh menjadi satu perkalian matriks: $Z = XW + \mathbf b$, ber-shape $(n, K)$.

## Softmax

**Softmax** mengubah vektor logit menjadi probabilitas yang positif dan berjumlah satu:

<!-- formula: Softmax -->
$$\operatorname{softmax}(\mathbf z)_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}$$

Logit terbesar mendapat probabilitas terbesar, dan menambahkan konstanta yang sama ke setiap logit tidak mengubah apa pun. Sifat kedua itu memberi implementasi yang stabil: kurangi nilai maksimum baris sebelum memangkatkan e, persis [trik log-sum-exp](#/lesson/probability). Dengan $K = 2$, softmax menyusut menjadi sigmoid dari selisih dua logit, jadi ini benar-benar perluasan dari [regresi logistik](#/lesson/logistic-regression).

## Loss dan gradien

Loss-nya adalah [cross-entropy](#/lesson/information-theory) kategorikal: minus log probabilitas yang diberikan pada kelas yang benar,

<!-- formula: Cross-entropy kategorikal -->
$$\mathcal L = -\frac1n\sum_{i=1}^n \log p_{i, y_i}, \qquad \log p_{i,k} = z_{i,k} - \log\sum_j e^{z_{i,j}}$$

Misalkan $P$ matriks $(n, K)$ berisi probabilitas prediksi dan $Y$ matriks one-hot berisi label. Gradiennya punya bentuk yang sudah dikenal:

<!-- formula: Gradien regresi softmax -->
$$\nabla_W\mathcal L = \frac1n X^\top(P - Y), \qquad \nabla_{\mathbf b}\mathcal L = \frac1n \sum_i (P - Y)_{i,:}$$

Bobot setiap kelas bergerak mendekati contoh-contoh kelas itu (tempat $Y = 1$ dan $P < 1$) dan menjauhi contoh kelas lain yang salah diklaimnya.

Lapisan persis seperti ini, pemetaan linear diikuti softmax dan cross-entropy, adalah lapisan output hampir setiap classifier jaringan saraf ([jaringan saraf](#/lesson/neural-networks)) dan setiap model bahasa yang menebak token berikutnya ([model bahasa](#/lesson/language-models)).

## Temperature

Membagi logit dengan temperature $T$ sebelum softmax mengatur seberapa runcing sebarannya: $T < 1$ menajamkannya ke kelas teratas, $T > 1$ meratakannya ke arah seragam. Ini dipakai untuk [mengkalibrasi](#/lesson/calibration-uncertainty) probabilitas dan mengatur keacakan saat mengambil sampel teks.

<!-- viz: softmax -->

<!-- exercise: softmax | Softmax yang stabil dan cross-entropy -->
Tulis `softmax(Z)` yang bekerja baris demi baris pada array logit 2-D tanpa overflow, dan `cross_entropy(Z, y)` yang mengembalikan rata-rata cross-entropy kategorikal untuk label bilangan bulat `y`, dihitung dari logit dengan bentuk log-sum-exp.

~~~checks
setiap baris adalah sebaran probabilitas
tidak overflow untuk logit sekitar 1000
menambahkan konstanta ke sebuah baris tidak mengubah apa pun
untuk dua kelas, p(kelas 1) = sigmoid(z1 - z0)
sama dengan -mean log p[kelas benar], dan stabil untuk logit yang sangat besar
~~~

<!-- hint: Kurangi `Z.max(axis=1, keepdims=True)` sebelum `np.exp`. -->
<!-- hint: `Z[np.arange(n), y]` mengambil logit kelas yang benar di setiap baris. -->
<!-- /exercise -->

<!-- exercise: train-softmax | Melatih classifier tiga kelas -->
Tulis `fit_softmax(X, y, K, lr=0.5, steps=500)` yang dimulai dari `W = zeros((d, K))`, `b = zeros(K)` lalu menjalankan gradient descent full-batch dengan gradien di atas, dan mengembalikan `(W, b)`. Lalu `predict(X, W, b)` mengembalikan kelas yang paling mungkin per baris. `softmax` yang stabil sudah disediakan.

~~~checks
memisahkan tiga gumpalan dengan akurasi di atas 90%
W berukuran (d, K) dan b berukuran (K,)
cross-entropy turun dengan langkah yang lebih banyak
satu langkah dari nol cocok dengan rumus gradien
~~~

<!-- hint: `G = softmax(X @ W + b) - Y` ber-shape `(n, K)`; lalu `W -= lr * X.T @ G / n`. -->
<!-- /exercise -->

<!-- quiz -->
1. Logit untuk tiga kelas adalah $(2, 2, 2)$. Apa yang dikembalikan softmax?
   - [ ] $(2, 2, 2)$
   - [x] $(1/3, 1/3, 1/3)$
   - [ ] $(0, 0, 1)$
   > Logit yang sama berarti probabilitas yang sama, berapa pun nilai bersamanya.
2. Mengapa mengurangi nilai maksimum baris sebelum memangkatkan e?
   - [x] Mencegah overflow dan tidak mengubah hasil, karena softmax mengabaikan pergeseran konstan
   - [ ] Membuat probabilitasnya lebih tajam
   - [ ] Wajib agar gradiennya benar
   > $e^{1000}$ overflow menjadi tak hingga; setelah digeser, pangkat terbesarnya $e^0 = 1$.
3. Membagi logit dengan temperature $T = 0.1$ sebelum softmax...
   - [x] membuat sebarannya jauh lebih runcing pada kelas teratas
   - [ ] membuat semua kelas hampir sama mungkinnya
   - [ ] tidak berpengaruh, seperti menambahkan konstanta
   > Penskalaan mengalikan selisih antar logit dengan 10, dan eksponensial memperbesar selisih.
4. Dengan $K = 2$, regresi softmax setara dengan...
   - [ ] regresi linear pada indeks kelas
   - [x] regresi logistik pada selisih dua skor
   - [ ] decision tree dengan satu split
   > $e^{z_1}/(e^{z_0} + e^{z_1}) = \sigma(z_1 - z_0)$, jadi hanya selisih dua vektor bobot yang berpengaruh.
<!-- /quiz -->
