---
title: Boosting
summary: Membangun model kuat dari model-model lemah yang ditambahkan berurutan, masing-masing memperbaiki kesalahan model sebelumnya. Pembobotan ulang AdaBoost, gradient boosting sebagai gradient descent pada fungsi, dan apa yang ditambahkan XGBoost serta LightGBM.
---

## Berurutan, bukan paralel

[Bagging](#/lesson/random-forests) melatih model-model independen lalu merata-ratakannya untuk memangkas varians. **Boosting** melatih model kecil berbias tinggi (sering stump atau pohon berkedalaman 3) satu demi satu, masing-masing berfokus pada apa yang masih salah dari ensemble saat ini. Boosting terutama mengurangi bias, dan dengan hati-hati menghasilkan model paling akurat yang dikenal untuk data tabular.

## AdaBoost

Untuk label $y_i \in \{-1, +1\}$, AdaBoost menyimpan bobot $w_i$ pada setiap contoh, mulai seragam. Di putaran $t$:

1. Cocokkan classifier lemah $h_t$ ke data berbobot.
2. Hitung error berbobotnya $\varepsilon_t = \sum_i w_i\,[h_t(\mathbf x_i) \ne y_i]$ (bobot berjumlah 1).
3. Beri classifier itu suara yang sebanding dengan seberapa baik ia:

<!-- formula: Bobot model AdaBoost -->
$$\alpha_t = \frac12\ln\frac{1 - \varepsilon_t}{\varepsilon_t}$$

4. Naikkan bobot contoh yang salah diklasifikasi, turunkan yang lain, lalu normalkan ulang:

<!-- formula: Update bobot AdaBoost -->
$$w_i \leftarrow \frac{w_i\, e^{-\alpha_t y_i h_t(\mathbf x_i)}}{Z_t}$$

Classifier akhirnya adalah $\operatorname{sign}\big(\sum_t \alpha_t h_t(\mathbf x)\big)$. Classifier dengan error 0.5 mendapat $\alpha = 0$; yang error-nya kecil mendapat suara besar. Setelah update, classifier sebelumnya punya error berbobot tepat 50%, jadi yang berikutnya harus menemukan sesuatu yang baru. AdaBoost ternyata adalah minimisasi bertahap dari exponential loss $\sum_i e^{-y_i F(\mathbf x_i)}$.

## Gradient boosting

Gradient boosting memperluas gagasan itu ke loss apa pun yang bisa diturunkan. Modelnya berupa jumlah $F_M(\mathbf x) = F_0 + \sum_m \nu\, h_m(\mathbf x)$. Di setiap tahap, hitung **gradien negatif** loss terhadap prediksi saat ini, yang disebut pseudo-residual, lalu cocokkan pohon berikutnya ke sana:

<!-- formula: Pseudo-residual -->
$$r_i = -\frac{\partial L\big(y_i, F(\mathbf x_i)\big)}{\partial F(\mathbf x_i)}$$

<!-- formula: Update gradient boosting -->
$$F_m(\mathbf x) = F_{m-1}(\mathbf x) + \nu\, h_m(\mathbf x)$$

Untuk squared error $L = \tfrac12(y - F)^2$, pseudo-residual-nya tidak lain residual $y_i - F(\mathbf x_i)$: setiap pohon mencocokkan apa yang belum terjelaskan. Ini adalah [gradient descent](#/lesson/gradient-descent) yang setiap langkahnya berupa fungsi (sebuah pohon), bukan perubahan bobot. $F_0$ adalah konstanta terbaik (rata-rata untuk squared error).

**Learning rate** (shrinkage) $\nu$, sekitar 0.05–0.1, membuat setiap pohon hanya dihitung sebagian. $\nu$ yang lebih kecil butuh lebih banyak pohon tetapi tergeneralisasi lebih baik. Berbeda dengan random forest, boosting **bisa** overfit dengan terlalu banyak pohon, jadi banyaknya putaran dipilih dengan validasi lewat **early stopping**.

<!-- viz: boosting -->

## Yang ditambahkan XGBoost, LightGBM, dan CatBoost

- Langkah orde kedua (Newton) yang memakai kelengkungan loss, dan penalti L1/L2 eksplisit pada nilai daun.
- Pencarian split berbasis histogram: kelompokkan setiap fitur ke sekitar 256 bin, membuat pelatihan cepat pada jutaan baris.
- Subsampling baris dan kolom per pohon (stochastic gradient boosting), dipinjam dari hutan.
- Penanganan bawaan untuk nilai kosong dan fitur kategorikal.

Kenop yang umum: learning rate, banyaknya pohon (dengan early stopping), kedalaman pohon atau banyaknya daun, minimal contoh per daun, dan laju subsampling.

<!-- exercise: adaboost-round | Satu putaran AdaBoost -->
Tulis `adaboost_round(w, y, pred)` untuk bobot contoh saat ini `w` (berjumlah 1), label `y`, dan prediksi classifier lemah `pred` (keduanya di $\{-1, +1\}$). Kembalikan `(alpha, new_w)` memakai rumus di atas, dengan `new_w` dinormalkan agar berjumlah 1.

~~~checks
error 0.2 memberi alpha = 0.5 ln 4
bobot baru berjumlah satu
setelah update, contoh yang salah klasifikasi memegang tepat setengah bobot
classifier dengan error berbobot 0.5 mendapat alpha 0
~~~
<!-- /exercise -->

<!-- exercise: gbm | Gradient boosting untuk regresi -->
Tulis `fit_gbm(x, y, n_rounds=100, lr=0.1)` untuk input 1-D `x`: mulai dengan `F0 = y.mean()`, lalu setiap putaran cocokkan stump regresi (disediakan) ke residual `y - F`, tambahkan `lr` kali prediksinya ke `F`, dan simpan stump itu. Kembalikan `(F0, stumps)`. `predict_gbm(x, F0, stumps, lr=0.1)` mengembalikan `F0 + lr * jumlah prediksi stump`.

~~~checks
dengan nol putaran, model memprediksi rata-rata
error latih turun seiring putaran ditambahkan
200 putaran stump mendekati sin(x) dengan baik
stump pertama dicocokkan ke y - mean(y)
~~~

<!-- hint: Simpan prediksi berjalan `F` pada titik-titik latih; residual di setiap putaran adalah `y - F`. -->
<!-- /exercise -->

<!-- quiz -->
1. Apa yang coba diprediksi setiap pohon baru dalam gradient boosting dengan squared-error loss?
   - [ ] Target asli $y$
   - [x] Residual ensemble saat ini, $y - F(\mathbf x)$
   - [ ] Sampel bootstrap dari target
   > Untuk squared error, gradien negatif terhadap prediksi adalah residual.
2. Kamu menurunkan learning rate dari 0.3 ke 0.03. Apa lagi yang perlu diubah?
   - [x] Tambah banyaknya pohon, kira-kira sepuluh kali, dan tetap pakai early stopping
   - [ ] Kurangi banyaknya pohon
   - [ ] Tidak ada
   > Setiap pohon kini menyumbang sepersepuluhnya, jadi butuh lebih banyak pohon untuk mencapai kecocokan yang sama; jalur yang lebih lambat biasanya tergeneralisasi lebih baik.
3. Bisakah boosting overfit seiring pohon ditambahkan?
   - [x] Bisa, karena itulah banyaknya putaran dipilih dengan validation set dan early stopping
   - [ ] Tidak, seperti random forest hanya mendatar
   - [ ] Hanya jika memakai stump
   > Setiap putaran menurunkan loss latih lebih jauh dan bisa mulai mencocokkan noise. Random forest merata-ratakan, boosting terus menambah.
4. Di AdaBoost, apa yang terjadi pada contoh yang salah diklasifikasi oleh classifier lemah saat ini?
   - [ ] Dibuang dari data
   - [x] Bobotnya naik, sehingga classifier lemah berikutnya berfokus padanya
   - [ ] Labelnya dibalik
   > Update mengalikan bobotnya dengan $e^{\alpha}$ sementara contoh yang benar dikalikan dengan $e^{-\alpha}$.
<!-- /quiz -->
