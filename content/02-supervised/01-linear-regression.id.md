---
title: Regresi linear
summary: Model sungguhan yang pertama. Cocokkan jumlah berbobot dari fitur dengan least squares, selesaikan secara tepat dengan persamaan normal, baca arti bobot-bobotnya, dan ukur kecocokannya dengan R².
---

## Modelnya

Regresi linear memprediksi angka sebagai jumlah berbobot dari fitur ditambah intercept:

<!-- formula: Regresi linear -->
$$\hat y = \mathbf w^\top \mathbf x + b = w_1x_1 + \dots + w_dx_d + b$$

Setiap bobot $w_j$ menyatakan seberapa besar prediksi berubah ketika fitur $j$ bertambah satu satuan dan fitur lain tetap. Intercept $b$ adalah prediksi ketika semua fitur bernilai nol.

Trik yang umum melipat intercept ke dalam bobot: tambahkan fitur konstan $x_0 = 1$ ke setiap contoh, sehingga $b$ menjadi bobot biasa. Untuk matriks data, artinya menambahkan kolom berisi angka satu.

## Least squares

Kita memilih $\mathbf w$ yang meminimalkan jumlah residual kuadrat, yang merupakan maximum likelihood ketika noise-nya Gaussian ([estimasi](#/lesson/statistics-estimation)):

<!-- formula: Tujuan least squares -->
$$\min_{\mathbf w}\; \lVert X\mathbf w - \mathbf y\rVert^2$$

Gradiennya $2X^\top(X\mathbf w - \mathbf y)$ ([gradien](#/lesson/calculus-gradients)). Membuatnya nol menghasilkan **persamaan normal**:

<!-- formula: Persamaan normal -->
$$X^\top X\,\hat{\mathbf w} = X^\top\mathbf y \quad\Longrightarrow\quad \hat{\mathbf w} = (X^\top X)^{-1}X^\top \mathbf y$$

Loss-nya konveks, jadi ini minimum global. Selesaikan dengan `np.linalg.solve(X.T @ X, X.T @ y)`, atau lebih baik `np.linalg.lstsq(X, y)`, yang juga sanggup ketika $X^\top X$ singular.

<!-- viz: least-squares -->

## Geometrinya

Prediksi $X\hat{\mathbf w}$ adalah titik di ruang yang dibentang kolom-kolom fitur yang paling dekat dengan $\mathbf y$, yaitu [proyeksi](#/lesson/linear-algebra) ortogonal. Residual $\mathbf y - X\hat{\mathbf w}$ ortogonal terhadap setiap kolom $X$, yang tidak lain persamaan normal yang dibaca dengan cara lain: $X^\top(\mathbf y - X\hat{\mathbf w}) = \mathbf 0$. Dengan kolom intercept, artinya residualnya berjumlah nol.

## Kapan memakai gradient descent

Menyelesaikan persamaan normal butuh sekitar $O(nd^2 + d^3)$. Itu instan untuk beberapa ratus fitur, tetapi dengan ratusan ribu fitur, atau data yang tidak muat di memori, [gradient descent](#/lesson/gradient-descent) pada loss yang sama adalah jalan yang praktis.

## Mengukur kecocokan: R²

**Koefisien determinasi** membandingkan squared error model dengan squared error dari selalu memprediksi rata-rata:

<!-- formula: R kuadrat -->
$$R^2 = 1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2}$$

$R^2 = 1$ berarti cocok sempurna, $0$ berarti tidak lebih baik daripada rata-rata, dan pada test set nilainya bisa negatif: lebih buruk daripada rata-rata.

## Membaca bobot, dengan hati-hati

- Bobot hanya bisa dibandingkan jika fitur-fiturnya berskala sama. Standarkan dulu jika kamu ingin membandingkan besarnya.
- Dua fitur yang berkorelasi kuat (**kolinearitas**) bisa berbagi efeknya dengan cara yang tidak stabil: satu bobot positif besar, yang lain negatif besar. Prediksinya baik, interpretasinya tidak. [Regularisasi](#/lesson/regularization) menstabilkan hal ini.
- Bobot mengukur asosiasi di dalam model ini, bukan sebab-akibat ([inferensi kausal](#/lesson/causal-inference)).
- "Linear" berarti linear pada bobotnya. Fiturnya boleh apa saja: $x^2$, $\log x$, $x_1x_2$. Menambahkan fitur seperti itu membuat model linear bisa mencocokkan kurva, yang langsung membawa kita ke [tarik-ulur bias–varians](#/lesson/bias-variance).

<!-- exercise: ols | Mencocokkan regresi linear dengan intercept -->
Tulis `fit_ols(X, y)` yang mengembalikan `(w, b)`: bobot (shape `(d,)`) dan intercept (float). Tambahkan kolom berisi angka satu, selesaikan least squares dengan `np.linalg.lstsq`, lalu pisahkan hasilnya. Kemudian tulis `predict(X, w, b)`.

~~~checks
menemukan kembali bobot dan intercept
mengembalikan array (d,) dan sebuah float
residual berjumlah nol dan ortogonal terhadap setiap fitur
dua titik menentukan satu garis secara tepat
~~~

<!-- hint: `np.hstack([X, np.ones((n, 1))])` menambahkan kolom berisi satu; koefisien terakhir lalu menjadi intercept. -->
<!-- /exercise -->

<!-- exercise: r2 | Skor R² -->
Tulis `r2_score(y, y_hat)` yang mengembalikan $R^2$ sebagai float.

~~~checks
prediksi yang sempurna mendapat skor 1
memprediksi rata-rata mendapat skor 0
prediksi yang lebih buruk dari rata-rata bernilai negatif
cocok dengan rumusnya pada contoh kecil
~~~
<!-- /exercise -->

<!-- quiz -->
1. Pada $\hat y = 2.5x_1 - 0.8x_2 + 10$, apa arti $-0.8$?
   - [ ] $x_2$ kurang penting daripada $x_1$
   - [x] Menaikkan $x_2$ satu satuan, dengan $x_1$ tetap, menurunkan prediksi sebesar 0.8
   - [ ] $x_2$ menyebabkan target turun
   > Bobot adalah efek parsial di dalam model. Membandingkan kepentingan butuh fitur berskala sama, dan klaim sebab-akibat butuh lebih dari sekadar regresi.
2. Setelah mencocokkan least squares dengan intercept, apa yang selalu benar tentang residual data latih?
   - [ ] Semuanya nol
   - [x] Berjumlah nol dan ortogonal terhadap setiap kolom fitur
   - [ ] Mengikuti sebaran normal
   > Persamaan normal menyatakan $X^\top(\mathbf y - X\hat{\mathbf w}) = 0$; baris untuk kolom berisi satu memberi jumlah nol.
3. Sebuah model mendapat $R^2 = -0.3$ pada test set. Apa artinya?
   - [x] Model memprediksi target tes lebih buruk daripada sekadar memprediksi rata-ratanya
   - [ ] Ada bug, karena $R^2$ tidak bisa negatif
   - [ ] Model menjelaskan 30% varians secara terbalik
   > Pada data yang tidak dipakai untuk mencocokkan model, $R^2$ tidak punya batas bawah.
4. Bisakah regresi linear mencocokkan kurva $y = x^2$?
   - [ ] Tidak, hanya bisa mencocokkan garis lurus
   - [x] Bisa, jika kamu menambahkan $x^2$ sebagai fitur, karena model hanya perlu linear pada bobotnya
   - [ ] Hanya dengan gradient descent
   > Dengan fitur $(x, x^2)$, model $w_1x + w_2x^2 + b$ tetap linear pada $\mathbf w$, jadi least squares bekerja tanpa perubahan.
<!-- /quiz -->
