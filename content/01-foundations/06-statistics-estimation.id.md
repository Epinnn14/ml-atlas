---
title: Estimasi, MLE, dan MAP
summary: Cara menebak parameter sebuah sebaran dari data, mengapa maximum likelihood menjadi prinsip di balik sebagian besar loss, bagaimana prior mengubahnya menjadi MAP, dan bootstrap untuk rentang error.
---

## Estimator

Kita mengamati data $x_1, \dots, x_n$ yang diambil dari sebaran dengan parameter yang tidak diketahui $\theta$ (misalnya rata-ratanya). **Estimator** $\hat\theta$ adalah resep apa pun yang mengubah data menjadi tebakan. Karena datanya acak, $\hat\theta$ juga acak, dan dua sifat menggambarkan seberapa baik estimator itu:

<!-- formula: Bias dan varians estimator -->
$$\operatorname{Bias}(\hat\theta) = \mathbb E[\hat\theta] - \theta, \qquad \operatorname{MSE}(\hat\theta) = \operatorname{Bias}(\hat\theta)^2 + \operatorname{Var}(\hat\theta)$$

Sebuah estimator bisa sedikit bias namun tetap lebih baik secara keseluruhan jika variansnya jauh lebih rendah. Tarik-ulur ini muncul lagi, dalam bentuk lain, di [bias dan varians model](#/lesson/bias-variance).

<!-- viz: sample-means -->

## Maximum likelihood

**Likelihood** adalah probabilitas data yang diamati sebagai fungsi dari parameter, $L(\theta) = \prod_i p(x_i\mid\theta)$ untuk data yang independen. Maximum likelihood estimation (MLE) memilih parameter yang membuat data paling mungkin. Dalam praktik kita memaksimalkan log-nya:

<!-- formula: Maximum likelihood -->
$$\hat\theta_{\text{MLE}} = \arg\max_\theta \sum_{i=1}^n \log p(x_i \mid \theta)$$

Dua hasil yang didapat dengan membuat turunannya nol:

- Lemparan koin dengan $k$ angka dalam $n$ lemparan: $\hat p = k / n$.
- Data Gaussian: rata-rata sampel dan rata-rata simpangan kuadrat.

<!-- formula: MLE Gaussian -->
$$\hat\mu = \frac1n\sum_i x_i, \qquad \hat\sigma^2 = \frac1n\sum_i (x_i - \hat\mu)^2$$

Perkiraan varians ini membagi dengan $n$ dan sedikit bias ke bawah: ia mengukur sebaran di sekitar rata-rata sampel, yang selalu lebih dekat ke data daripada rata-rata sebenarnya. Membagi dengan $n-1$ (koreksi Bessel) menghilangkan bias itu. `np.var` di NumPy membagi dengan $n$ kecuali kamu memberikan `ddof=1`.

**Mengapa ini penting untuk ML:** meminimalkan mean squared error adalah MLE di bawah noise Gaussian, dan meminimalkan cross-entropy adalah MLE untuk label Bernoulli atau kategorikal. Sebagian besar loss di atlas ini adalah negative log-likelihood yang menyamar.

## MAP: menambahkan prior

Dengan data yang sedikit, MLE bisa ekstrem: tiga angka dalam tiga lemparan memberi $\hat p = 1$. Jika kita punya keyakinan awal $p(\theta)$, aturan Bayes memberi posterior, dan puncaknya adalah estimasi **maximum a posteriori**:

<!-- formula: Estimasi MAP -->
$$\hat\theta_{\text{MAP}} = \arg\max_\theta \Big[\sum_i \log p(x_i\mid\theta) + \log p(\theta)\Big]$$

Untuk koin dengan prior Beta$(\alpha, \beta)$, yang berperan seperti $\alpha - 1$ angka dan $\beta - 1$ gambar yang dibayangkan:

<!-- formula: MAP Beta-Bernoulli -->
$$\hat p_{\text{MAP}} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2}$$

Suku log-prior adalah penalti yang ditambahkan ke loss. Prior Gaussian pada bobot menghasilkan tepat penalti L2 dari [regresi ridge](#/lesson/regularization).

## Bootstrap

Seberapa tidak pasti sebuah estimasi? Jika kamu bisa mengumpulkan banyak dataset baru, kamu akan melihat seberapa besar $\hat\theta$ bervariasi. Bootstrap meniru hal ini dengan satu dataset yang kamu punya: ambil $n$ titik **dengan pengembalian**, hitung ulang estimasinya, ulangi beberapa ribu kali, lalu baca sebarannya. Persentil 2,5% dan 97,5% dari estimasi bootstrap memberi perkiraan interval kepercayaan 95%. Cara ini bekerja untuk hampir semua statistik, termasuk yang tidak punya rumus, seperti median atau skor F1.

<!-- exercise: gaussian-mle | Mencocokkan Gaussian dan koin -->
Tulis `gaussian_mle(x)` yang mengembalikan `(mu, sigma2)` dengan rumus MLE (bagi dengan $n$), dan `coin_map(k, n, alpha, beta)` yang mengembalikan estimasi MAP Beta-Bernoulli.

~~~checks
[2, 4, 6] memberi rata-rata 4 dan varians 8/3
varians MLE membagi dengan n (sama dengan np.var dengan ddof=0)
menemukan kembali parameter sebenarnya dari sampel besar
prior Beta(2, 2) menarik 3 angka dari 3 lemparan menjadi 0.8
dengan Beta(1, 1), MAP sama dengan MLE k / n
~~~
<!-- /exercise -->

<!-- exercise: bootstrap | Interval kepercayaan bootstrap -->
Tulis `bootstrap_ci(x, stat, n_boot=2000, level=0.95, seed=0)`. Pakai `rng = np.random.default_rng(seed)` dan, sebanyak `n_boot` kali, ambil indeks dengan `rng.integers(0, n, size=n)`, hitung `stat` pada data hasil sampel ulang, lalu simpan. Kembalikan persentil bawah dan atas `(100 - 100*level)/2` dan `100 - nilai itu` dari nilai-nilai yang disimpan, sebagai dua float.

~~~checks
intervalnya memuat rata-rata sampel
untuk rata-rata, lebar 95% mendekati 2 * 1.96 * s / sqrt(n)
interval 50% lebih sempit daripada interval 95%
seed yang sama memberi interval yang sama
memakai rng.integers(0, n, size=n) dan np.percentile seperti dijelaskan
~~~

<!-- hint: Simpan setiap statistik dalam array, lalu panggil `np.percentile(stats, [2.5, 97.5])` untuk level 0.95. -->
<!-- /exercise -->

<!-- quiz -->
1. Kamu melempar koin 4 kali dan mendapat 4 angka. Berapa estimasi maximum likelihood untuk $P(\text{angka})$?
   - [x] 1.0
   - [ ] 0.5
   - [ ] 0.8
   > MLE adalah $k/n = 4/4$. Jawaban yang terlalu yakin ini alasan prior (MAP) membantu untuk sampel kecil.
2. Meminimalkan mean squared error pada regresi linear setara dengan maximum likelihood di bawah asumsi apa?
   - [ ] Fiturnya Gaussian
   - [x] Noise pada target berupa Gaussian dengan varians konstan
   - [ ] Bobotnya punya prior Gaussian
   > Log-densitas Gaussian memuat $-(y - \hat y)^2/(2\sigma^2)$, jadi memaksimalkan likelihood berarti meminimalkan squared error. Prior Gaussian pada bobot akan menambahkan penalti (ridge).
3. Mengapa bootstrap mengambil sampel *dengan* pengembalian?
   - [ ] Supaya perhitungannya lebih cepat
   - [x] Mengambil n titik tanpa pengembalian hanya akan menghasilkan dataset asli setiap kali
   - [ ] Karena datanya harus independen
   > Mengambil dengan pengembalian menciptakan dataset yang berbeda dari aslinya, meniru variasi sampel baru.
4. Satu estimator tidak bias tetapi variansnya sangat besar. Estimator lain sedikit bias dan variansnya sangat kecil. Mana yang mean squared error-nya lebih rendah?
   - [ ] Selalu yang tidak bias
   - [x] Tergantung, dan sering yang sedikit bias menang, karena MSE adalah bias kuadrat ditambah varians
   - [ ] MSE keduanya sama
   > Menerima sedikit bias demi penurunan varians yang besar adalah alasan shrinkage dan regularisasi bekerja.
<!-- /quiz -->
