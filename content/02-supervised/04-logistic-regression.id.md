---
title: Regresi logistik
summary: Klasifikasi dengan probabilitas. Peras skor linear lewat sigmoid, latih dengan cross-entropy loss, dan baca bobotnya sebagai perubahan log-odds.
---

## Dari skor ke probabilitas

Untuk target ya/tidak $y \in \{0, 1\}$ (spam atau bukan, gagal bayar atau tidak), kita menginginkan probabilitas $P(y = 1 \mid \mathbf x)$. Skor linear $z = \mathbf w^\top\mathbf x + b$ bisa bernilai berapa saja, jadi kita memerasnya ke $(0, 1)$ dengan **sigmoid**:

<!-- formula: Sigmoid -->
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

$\sigma(0) = 0.5$, skor positif besar memberi probabilitas mendekati 1, skor negatif besar mendekati 0, dan $\sigma(-z) = 1 - \sigma(z)$. Modelnya adalah

<!-- formula: Regresi logistik -->
$$P(y = 1\mid\mathbf x) = \sigma(\mathbf w^\top\mathbf x + b)$$

Untuk mengklasifikasi, prediksi 1 ketika probabilitasnya di atas ambang, biasanya 0.5, yang sama dengan $z > 0$. **Batas keputusan** $\mathbf w^\top\mathbf x + b = 0$ adalah garis lurus (hyperplane di dimensi yang lebih banyak), jadi regresi logistik adalah classifier linear.

## Log-odds

Membalik sigmoid menghasilkan **logit**:

<!-- formula: Log-odds (logit) -->
$$\log\frac{p}{1-p} = \mathbf w^\top\mathbf x + b$$

Jadi modelnya linear pada log-odds. Bobot $w_j = 0.7$ berarti satu satuan tambahan $x_j$ mengalikan odds dengan $e^{0.7} \approx 2$. Hal ini membuat regresi logistik menjadi favorit di kedokteran dan credit scoring, tempat efeknya harus bisa dijelaskan.

## Loss-nya: binary cross-entropy

Squared error pada probabilitas bekerja buruk di sini (permukaan loss-nya tidak konveks untuk model ini). Pilihan yang berprinsip adalah maximum likelihood: setiap label adalah pengambilan Bernoulli dengan probabilitas $p_i = \sigma(z_i)$, dan negative log-likelihood-nya adalah

<!-- formula: Binary cross-entropy -->
$$\mathcal L = -\frac1n\sum_{i=1}^n \Big[y_i\log p_i + (1 - y_i)\log(1 - p_i)\Big]$$

yaitu [cross-entropy](#/lesson/information-theory) antara label dan prediksi. Loss ini konveks pada $\mathbf w$, dan gradiennya sangat sederhana:

<!-- formula: Gradien regresi logistik -->
$$\nabla_{\mathbf w}\mathcal L = \frac1n X^\top(\mathbf p - \mathbf y), \qquad \frac{\partial\mathcal L}{\partial b} = \frac1n\sum_i (p_i - y_i)$$

bentuknya sama seperti untuk regresi linear: fitur dikalikan error. Tidak ada rumus tertutup, jadi kita memakai [gradient descent](#/lesson/gradient-descent).

<!-- viz: sigmoid-1d -->

## Kehati-hatian numerik

`1 / (1 + np.exp(-z))` overflow untuk $z$ negatif besar (NumPy memberi peringatan dan hasilnya tetap benar), dan $\log(p)$ gagal ketika $p$ dibulatkan menjadi tepat 0 atau 1. Dua kebiasaan yang kokoh:

- Hitung sigmoid dengan `np.exp(-np.abs(z))`, yang tidak pernah overflow, dengan memilih rumus menurut tanda $z$.
- Hitung loss langsung dari skornya: $\log(1 + e^{z}) - yz$ per contoh, dengan `np.logaddexp(0, z)` untuk $\log(1 + e^z)$.

## Data yang terpisah sempurna

Jika sebuah garis memisahkan kelas-kelasnya dengan sempurna, loss terus turun seiring bobot membesar, dan bobot itu lari ke tak hingga, memberi probabilitas tepat 0 dan 1. [Regularisasi](#/lesson/regularization) (penalti L2) menjaga bobot tetap berhingga dan probabilitasnya masuk akal. Lebih dari dua kelas butuh perluasan [softmax](#/lesson/softmax-regression).

<!-- exercise: sigmoid-bce | Sigmoid dan loss yang stabil -->
Tulis `sigmoid(z)` yang bekerja per elemen tanpa peringatan overflow untuk `z` berapa pun (coba `z = -1000`), dan `bce_from_logits(z, y)` yang mengembalikan rata-rata binary cross-entropy yang dihitung dari skor `z`, sebagai $\frac1n\sum_i [\log(1 + e^{z_i}) - y_i z_i]$ dengan `np.logaddexp(0, z)`.

~~~checks
sigmoid(0) = 0.5 dan sigmoid(-z) = 1 - sigmoid(z)
input ekstrem memberi 0 dan 1 tanpa peringatan
sama dengan -mean(y log p + (1-y) log(1-p)) untuk skor sedang
skor -800 untuk contoh positif berbiaya sekitar 800, bukan inf
~~~

<!-- hint: Untuk `z >= 0` pakai `1 / (1 + exp(-z))`; untuk `z < 0` pakai `exp(z) / (1 + exp(z))`. Keduanya sama dengan sigmoid, dan `np.exp(-np.abs(z))` memberi eksponensial yang dibutuhkan dengan aman. -->
<!-- /exercise -->

<!-- exercise: fit-logistic | Melatih regresi logistik -->
Tulis `fit_logistic(X, y, lr=0.1, steps=2000)` yang dimulai dari bobot dan bias nol lalu menjalankan gradient descent full-batch dengan gradien di atas, dan mengembalikan `(w, b)`. Lalu `predict_proba(X, w, b)` dan `predict(X, w, b)` (label 0/1 dengan ambang 0.5). `sigmoid` yang stabil sudah disediakan.

~~~checks
mengklasifikasi data latih dengan baik
bobotnya menunjuk ke arah yang sama dengan bobot sebenarnya
setelah pelatihan, rata-rata gradiennya mendekati nol
probabilitas berada di (0, 1) dan label bernilai 0 atau 1
~~~

<!-- hint: Setiap langkah: `p = sigmoid(X @ w + b)`, lalu `w -= lr * X.T @ (p - y) / n` dan `b -= lr * np.mean(p - y)`. -->
<!-- /exercise -->

<!-- quiz -->
1. Bobot regresi logistik untuk "punya penjamin" bernilai 1.1. Bagaimana punya penjamin mengubah odds pelunasan?
   - [ ] Menambahkan 1.1 ke probabilitas
   - [x] Mengalikan odds dengan sekitar $e^{1.1} \approx 3$
   - [ ] Menaikkan probabilitas sebesar 110%
   > Modelnya linear pada log-odds, jadi bobot bekerja secara aditif pada log-odds dan multiplikatif pada odds.
2. Apa bentuk batas keputusan regresi logistik pada fitur mentah?
   - [x] Garis lurus (hyperplane)
   - [ ] Kurva berbentuk S
   - [ ] Lingkaran di sekitar kelas positif
   > Batasnya berada di tempat $\mathbf w^\top\mathbf x + b = 0$. Sigmoid hanya memetakan skor ke probabilitas; sigmoid tidak membengkokkan batas.
3. Mengapa vektor bobot membesar tanpa batas pada data yang terpisah sempurna?
   - [ ] Learning rate-nya terlalu tinggi
   - [x] Memperbesar bobot selalu membuat titik-titik yang terpisah makin yakin benar, jadi loss terus turun menuju nol
   - [ ] Cross-entropy tidak konveks
   > Tanpa penalti, nilai infimum loss hanya dicapai pada bobot tak hingga. Penalti L2 memperbaikinya.
4. Mana gradien rata-rata binary cross-entropy terhadap $\mathbf w$?
   - [ ] $X^\top(\mathbf y - \mathbf p)\,\mathbf p(1 - \mathbf p)$
   - [x] $\frac1n X^\top(\mathbf p - \mathbf y)$
   - [ ] $\frac2n X^\top(X\mathbf w - \mathbf y)$
   > Turunan sigmoid meniadakan turunan log, menyisakan fitur dikalikan error prediksi.
<!-- /quiz -->
