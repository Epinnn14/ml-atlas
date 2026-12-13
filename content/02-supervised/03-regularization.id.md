---
title: Regularisasi: ridge dan lasso
summary: Memberi penalti pada bobot yang besar untuk melawan overfitting. Ridge punya rumus tertutup dan mengecilkan setiap bobot; lasso, yang diselesaikan dengan coordinate descent, membuat banyak bobot tepat nol.
---

## Beri penalti langsung pada kompleksitas

Alih-alih memilih antara model sederhana dan model fleksibel, pertahankan yang fleksibel dan tambahkan penalti yang membesar seiring ukuran bobot:

<!-- formula: Least squares dengan regularisasi -->
$$\min_{\mathbf w}\; \lVert X\mathbf w - \mathbf y\rVert^2 + \lambda\,\Omega(\mathbf w)$$

$\lambda \ge 0$ menentukan kekuatannya. $\lambda = 0$ adalah least squares biasa; $\lambda$ yang sangat besar memaksa bobot menjadi nol. Seperti derajat polinomial, $\lambda$ adalah **hyperparameter** yang dipilih dengan data validasi ([cross-validation](#/lesson/cross-validation)).

Dua aturan praktis:

- **Standarkan fitur dulu.** Penalti memperlakukan semua bobot sama, jadi bobot-bobot itu harus berskala sebanding.
- **Jangan beri penalti pada intercept.** Mengecilkannya ke arah nol akan membuat setiap prediksi bias. Cara yang rapi: pusatkan $X$ dan $\mathbf y$, cocokkan tanpa intercept, lalu dapatkan kembali $b = \bar y - \bar{\mathbf x}^\top \mathbf w$.

## Ridge: penalti L2

Dengan $\Omega(\mathbf w) = \lVert\mathbf w\rVert_2^2$ gradiennya $2X^\top(X\mathbf w - \mathbf y) + 2\lambda\mathbf w$, dan membuatnya nol menghasilkan rumus tertutup:

<!-- formula: Regresi ridge -->
$$\hat{\mathbf w}_{\text{ridge}} = (X^\top X + \lambda I)^{-1}X^\top\mathbf y$$

Menambahkan $\lambda I$ membuat matriksnya punya invers bahkan ketika fitur-fiturnya kolinear atau $d > n$, jadi ridge juga obat untuk bobot yang tidak stabil. Ridge mengecilkan semua bobot dengan mulus ke arah nol tetapi jarang membuat satu pun tepat nol. Dalam istilah Bayesian, ridge adalah [estimasi MAP](#/lesson/statistics-estimation) di bawah prior Gaussian pada bobot ([regresi Bayesian](#/lesson/bayesian-regression)).

<!-- viz: ridge-path -->

## Lasso: penalti L1

Dengan $\Omega(\mathbf w) = \lVert\mathbf w\rVert_1 = \sum_j |w_j|$ (di sini biasanya ditulis dengan faktor $\tfrac12$ pada squared error), solusinya **sparse**: banyak bobot menjadi tepat nol, jadi lasso sekaligus memilih fitur. Alasannya geometris: bola L1 punya sudut di sumbu-sumbu, dan kontur error biasanya menyentuhnya di sebuah sudut.

Nilai mutlak tidak punya turunan di 0, jadi tidak ada rumus tertutup. **Coordinate descent** menyelesaikannya dengan memperbarui satu bobot setiap kali sementara yang lain tetap. Setiap masalah satu dimensi punya jawaban tepat yang diberikan oleh **soft thresholding**:

<!-- formula: Soft thresholding -->
$$S(z, \gamma) = \operatorname{sign}(z)\,\max(|z| - \gamma,\; 0)$$

Untuk tujuan $\tfrac12\lVert X\mathbf w - \mathbf y\rVert^2 + \lambda\lVert\mathbf w\rVert_1$, update bobot $j$ adalah

<!-- formula: Update koordinat lasso -->
$$w_j \leftarrow \frac{S\!\left(\mathbf x_j^\top \mathbf r_j,\; \lambda\right)}{\mathbf x_j^\top\mathbf x_j}, \qquad \mathbf r_j = \mathbf y - X\mathbf w + \mathbf x_j w_j$$

dengan $\mathbf x_j$ kolom ke-$j$ dan $\mathbf r_j$ residual dengan kontribusi fitur $j$ ditambahkan kembali. Telusuri semua $j$ berulang kali sampai bobotnya berhenti berubah.

## Elastic net dan jalur regularisasi

**Elastic net** mencampur kedua penalti, $\lambda_1\lVert\mathbf w\rVert_1 + \lambda_2\lVert\mathbf w\rVert_2^2$: sparse seperti lasso, tetapi stabil ketika fitur-fiturnya berkorelasi (lasso cenderung mempertahankan satu fitur dari kelompok yang berkorelasi secara acak). Menggambar setiap bobot terhadap $\lambda$ menghasilkan **jalur regularisasi**: seiring $\lambda$ membesar, bobot ridge meluncur ke arah nol bersama-sama, sedangkan bobot lasso keluar satu per satu.

Gagasan yang sama muncul di jaringan saraf sebagai **weight decay** ([regularisasi di deep learning](#/lesson/regularization-dl)).

<!-- exercise: ridge | Regresi ridge dengan intercept tanpa penalti -->
Tulis `ridge(X, y, lam)` yang mengembalikan `(w, b)`. Pusatkan `X` (rata-rata kolom) dan `y`, selesaikan $(X_c^\top X_c + \lambda I)\mathbf w = X_c^\top \mathbf y_c$ dengan `np.linalg.solve`, lalu tetapkan $b = \bar y - \bar{\mathbf x}^\top\mathbf w$.

~~~checks
lambda = 0 memberi least squares biasa dengan intercept
lambda yang lebih besar memberi vektor bobot yang lebih kecil
dengan lambda yang sangat besar, bobot menuju 0 tetapi intercept menuju mean(y)
bekerja ketika dua kolom identik (OLS akan singular)
~~~

<!-- hint: `np.eye(d)` adalah matriks identitas; hanya bobot, bukan intercept, yang terkena penalti karena datanya sudah dipusatkan. -->
<!-- /exercise -->

<!-- exercise: lasso | Lasso dengan coordinate descent -->
Tulis `soft_threshold(z, gamma)` dan `lasso(X, y, lam, sweeps=200)` yang meminimalkan $\tfrac12\lVert X\mathbf w - \mathbf y\rVert^2 + \lambda\lVert\mathbf w\rVert_1$ (tanpa intercept: tesnya memakai data yang sudah dipusatkan) dengan coordinate descent, mulai dari nol dan memperbarui $w_0, w_1, \dots$ secara berurutan di setiap putaran.

~~~checks
S(3, 1) = 2, S(-3, 1) = -2, S(0.5, 1) = 0
lambda sedang mempertahankan 3 fitur sungguhan dan menolkan sisanya
lambda = 0 memberi solusi least squares
lambda yang lebih besar dari max |X^T y| menolkan setiap bobot
di solusinya, |x_j^T r| <= lambda untuk setiap bobot yang nol
~~~

<!-- hint: Simpan residual berjalan `r = y - X @ w`. Sebelum memperbarui `w[j]`, tambahkan kembali `X[:, j] * w[j]` ke residual itu; sesudahnya kurangi kontribusi yang baru. -->
<!-- hint: Bobot barunya `soft_threshold(X[:, j] @ r, lam) / (X[:, j] @ X[:, j])`. -->
<!-- /exercise -->

<!-- quiz -->
1. Kamu butuh model yang hanya memakai segelintir dari 500 calon fitur. Penalti mana yang paling cocok?
   - [ ] Ridge (L2)
   - [x] Lasso (L1)
   - [ ] Tanpa penalti
   > Penalti L1 membuat banyak bobot tepat nol, sehingga sekaligus memilih fitur; ridge hanya mengecilkannya.
2. Mengapa intercept biasanya tidak diberi penalti?
   - [ ] Selalu bernilai nol setelah standardisasi
   - [x] Mengecilkannya akan menarik setiap prediksi ke arah nol, bias yang tidak ada hubungannya dengan kompleksitas model
   - [ ] Membuat rumus tertutup tidak mungkin
   > Intercept hanya mengatur level prediksi; memberinya penalti berarti jawaban model bergantung pada letak nol target yang kebetulan.
3. Datamu punya lebih banyak fitur daripada contoh ($d > n$). Apa yang ditawarkan ridge yang tidak dimiliki least squares biasa?
   - [x] $X^\top X + \lambda I$ punya invers, jadi ada solusi yang unik dan stabil
   - [ ] Membuang fitur secara otomatis
   - [ ] Membuat masalahnya konveks
   > Dengan $d > n$, $X^\top X$ singular dan least squares punya tak hingga banyak solusi. Menambahkan $\lambda I$ memperbaikinya.
4. Apa yang terjadi pada bobot ridge ketika $\lambda \to \infty$?
   - [ ] Menjadi sparse, dengan sebagian besar tepat nol
   - [x] Semuanya mengecil ke arah nol bersama-sama
   - [ ] Membesar tanpa batas
   > Penalti mendominasi dan menarik setiap bobot dengan mulus ke arah nol, tetapi tidak satu pun mencapainya tepat pada $\lambda$ yang berhingga.
<!-- /quiz -->
