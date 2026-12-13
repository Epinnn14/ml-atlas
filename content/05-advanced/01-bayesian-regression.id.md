---
title: Regresi linear Bayesian
summary: Alih-alih satu himpunan bobot terbaik, simpan sebaran atas semua bobot yang masuk akal. Posterior Gaussian dalam bentuk tertutup, prediksi dengan rentang error yang jujur, dan bagaimana regresi ridge muncul sebagai titik yang paling mungkin.
---

## Ketidakpastian tentang bobot

[Regresi linear](#/lesson/linear-regression) mengembalikan satu vektor bobot. Dengan data yang sedikit, banyak vektor bobot cocok hampir sama baiknya, dan satu jawaban menyembunyikan hal itu. Pendekatan Bayesian memperlakukan bobot sebagai tidak pasti: mulai dari **prior**, perbarui dengan data lewat [aturan Bayes](#/lesson/probability), dan simpan seluruh **posterior**. Prediksi lalu datang dengan ketidakpastian yang menyusut di tempat ada data dan membesar di tempat tidak ada.

## Prior dan likelihood

Pakai prior Gaussian berata-rata nol pada bobot dengan presisi (kebalikan varians) $\alpha$, dan noise Gaussian dengan presisi $\beta$:

<!-- formula: Model regresi linear Bayesian -->
$$p(\mathbf w) = \mathcal N(\mathbf 0,\ \alpha^{-1}I), \qquad p(y\mid\mathbf x, \mathbf w) = \mathcal N(\mathbf w^\top\mathbf x,\ \beta^{-1})$$

## Posteriornya

Prior Gaussian dikali likelihood Gaussian kembali menjadi Gaussian (prior-nya **konjugat**), jadi posteriornya punya bentuk tertutup:

<!-- formula: Posterior atas bobot -->
$$p(\mathbf w\mid X, \mathbf y) = \mathcal N(\mathbf m_N, S_N), \qquad S_N = \big(\alpha I + \beta X^\top X\big)^{-1}, \qquad \mathbf m_N = \beta\,S_NX^\top\mathbf y$$

Bandingkan dengan [regresi ridge](#/lesson/regularization): rata-rata posterior $\mathbf m_N = (X^\top X + \tfrac{\alpha}{\beta}I)^{-1}X^\top\mathbf y$ tepat merupakan solusi ridge dengan $\lambda = \alpha/\beta$. Ridge adalah estimasi **MAP**; pandangan Bayesian menambahkan kovarians $S_N$, yang menyatakan seberapa tidak pasti setiap arah bobot. Data yang lebih banyak membuat $X^\top X$ lebih besar dan $S_N$ lebih kecil.

<!-- viz: bayes-line -->

## Prediksi dengan rentang error

Untuk input baru $\mathbf x_*$, rata-ratakan prediksinya atas semua bobot yang masuk akal. **Sebaran prediktif**-nya juga Gaussian:

<!-- formula: Sebaran prediktif -->
$$p(y_*\mid\mathbf x_*, X, \mathbf y) = \mathcal N\big(\mathbf m_N^\top\mathbf x_*,\ \ \sigma_*^2\big), \qquad \sigma_*^2 = \underbrace{\beta^{-1}}_{\text{noise}} + \underbrace{\mathbf x_*^\top S_N\mathbf x_*}_{\text{ketidakpastian bobot}}$$

Kedua suku memisahkan ketidakpastian **aleatorik** (noise dalam data, tidak bisa dikurangi) dari ketidakpastian **epistemik** (kita belum melihat cukup data, yang menyusut dengan data tambahan). Jauh dari input latih, suku kedua membesar: model tahu ketika sedang mengekstrapolasi. Inilah tepat informasi yang kamu butuhkan untuk [ketidakpastian yang terkalibrasi](#/lesson/calibration-uncertainty) dan untuk eksplorasi di [bandit](#/lesson/bandits).

## Memilih α dan β

Hyperparameter bisa ditetapkan dengan memaksimalkan **marginal likelihood** (evidence) $p(\mathbf y\mid X, \alpha, \beta)$, yang mengintegralkan habis bobotnya dan secara otomatis menyeimbangkan kecocokan dengan kompleksitas: "empirical Bayes". Gagasan yang sama menyetel kernel di [Gaussian process](#/lesson/gaussian-processes), yang merupakan regresi linear Bayesian dengan tak hingga banyak fitur.

## Di luar Gaussian

Untuk regresi logistik atau jaringan saraf, posteriornya tidak punya bentuk tertutup. Pilihannya: aproksimasi Laplace (Gaussian di titik MAP), variational inference, Markov chain Monte Carlo, atau pengganti murah seperti deep ensemble dan MC dropout.

<!-- exercise: posterior | Posterior atas bobot -->
Tulis `posterior(X, y, alpha, beta)` yang mengembalikan `(m_N, S_N)` dari rumus di atas. Pakai `np.linalg.inv` untuk $S_N$ (matriksnya kecil di sini).

~~~checks
rata-ratanya (d,) dan kovariansnya (d, d)
rata-rata posterior sama dengan ridge dengan lambda = alpha / beta
tanpa data, posteriornya adalah prior
data yang lebih banyak memberi kovarians posterior yang lebih kecil
~~~
<!-- /exercise -->

<!-- exercise: predictive | Prediksi dengan ketidakpastian -->
Tulis `predictive(X_new, m_N, S_N, beta)` yang mengembalikan `(mean, var)` untuk setiap baris `X_new`, dengan varians yang memuat suku noise dan suku ketidakpastian bobot. Hitung bentuk kuadratiknya untuk semua baris sekaligus (tanpa loop Python).

~~~checks
cocok dengan rumusnya baris demi baris
variansnya tidak pernah di bawah varians noise 1/beta
jauh di luar data, ketidakpastiannya lebih besar daripada di dalamnya
~~~

<!-- hint: Untuk setiap baris $\mathbf x$, $\mathbf x^\top S\mathbf x$ adalah `np.sum((X_new @ S_N) * X_new, axis=1)`. -->
<!-- /exercise -->

<!-- quiz -->
1. Apa hubungan antara regresi linear Bayesian dan regresi ridge?
   - [ ] Tidak berhubungan
   - [x] Rata-rata (dan modus) posterior sama dengan solusi ridge dengan $\lambda = \alpha/\beta$
   - [ ] Ridge adalah varians posterior
   > Prior Gaussian pada bobot adalah penalti L2; Bayes menambahkan kovarians posterior lengkap di atasnya.
2. Mengapa varians prediktif membesar jauh dari input latih?
   - [x] Suku ketidakpastian bobot $\mathbf x_*^\top S_N\mathbf x_*$ membesar di sepanjang arah yang tidak dipastikan oleh data
   - [ ] Varians noise naik di sana
   - [ ] Prior-nya menjadi lebih lebar
   > Ketidakpastian tentang kemiringan makin berpengaruh makin jauh kamu mengekstrapolasi.
3. Bagian mana dari varians prediktif yang tidak menyusut dengan data tambahan?
   - [ ] Suku ketidakpastian bobot
   - [x] Suku noise $\beta^{-1}$ (ketidakpastian aleatorik)
   - [ ] Tidak keduanya; keduanya menuju nol
   > Bahkan bobot yang sebenarnya tidak bisa memprediksi noise acak.
4. Apa arti "prior konjugat" di sini?
   - [ ] Prior-nya punya varians yang sama dengan noise
   - [x] Posteriornya berada dalam keluarga yang sama (Gaussian) dengan prior, jadi punya bentuk tertutup
   - [ ] Prior-nya dipilih setelah melihat data
   > Prior Gaussian dan likelihood Gaussian memberi posterior Gaussian.
<!-- /quiz -->
