---
title: Aljabar linear untuk ML
summary: Vektor, hasil kali titik, norma, matriks sebagai transformasi, menyelesaikan sistem linear, proyeksi, dan eigenvector, beserta makna masing-masing di dalam model.
---

## Vektor dan hasil kali titik

Vektor $\mathbf x \in \mathbb{R}^d$ adalah daftar $d$ angka: fitur satu contoh, atau bobot sebuah model. **Hasil kali titik** (dot product) dua vektor mengalikan entrinya satu per satu lalu menjumlahkannya:

<!-- formula: Hasil kali titik -->
$$\mathbf a^\top \mathbf b = \sum_{j=1}^{d} a_j b_j = \lVert\mathbf a\rVert\,\lVert\mathbf b\rVert \cos\theta$$

Prediksi model linear $\mathbf w^\top \mathbf x$ tepat berupa hasil kali titik: jumlah berbobot dari fitur-fitur. Bentuk kedua menyatakan bahwa hasil kali titik juga mengukur **keselarasan**: nilainya terbesar ketika kedua vektor menunjuk ke arah yang sama, nol ketika saling tegak lurus (**ortogonal**), dan negatif ketika menunjuk ke arah berlawanan.

## Norma

Norma mengukur panjang vektor. Dua norma muncul di mana-mana:

<!-- formula: Norma L2 dan L1 -->
$$\lVert\mathbf x\rVert_2 = \sqrt{\textstyle\sum_j x_j^2}, \qquad \lVert\mathbf x\rVert_1 = \textstyle\sum_j |x_j|$$

Norma L2 adalah jarak biasa; norma L1 menjumlahkan nilai mutlak. Kamu akan bertemu keduanya lagi sebagai penalti di [regularisasi](#/lesson/regularization), tempat keduanya berperilaku sangat berbeda.

Membagi dengan norma hanya menyisakan sudutnya, yaitu **cosine similarity**, yang dipakai untuk membandingkan word embedding dan dokumen:

<!-- formula: Cosine similarity -->
$$\cos\theta = \frac{\mathbf a^\top\mathbf b}{\lVert\mathbf a\rVert_2\,\lVert\mathbf b\rVert_2}$$

## Matriks adalah fungsi

Matriks $A \in \mathbb{R}^{m \times n}$ memetakan vektor di $\mathbb{R}^n$ ke vektor di $\mathbb{R}^m$ lewat $\mathbf x \mapsto A\mathbf x$. Setiap lapisan jaringan saraf dimulai dengan pemetaan seperti itu. Fakta yang berguna:

- $(AB)^\top = B^\top A^\top$, dan $(AB)C = A(BC)$, tetapi secara umum $AB \neq BA$.
- Matriks **identitas** $I$ tidak mengubah vektor. **Invers** $A^{-1}$, jika ada, membatalkan $A$: $A^{-1}A = I$.
- **Rank** $A$ adalah banyaknya arah independen yang bisa dihasilkannya. Jika kolom-kolom matriks data bergantung linear (satu fitur adalah jumlah dua fitur lain), $X^\top X$ tidak punya invers.

<!-- viz: matrix-2d -->

## Menyelesaikan sistem linear

Banyak model berakhir dengan "cari $\mathbf w$ sehingga $A\mathbf w = \mathbf b$". Di kode, jangan pernah menghitung `inv(A) @ b`: lebih lambat dan kurang akurat. Pakai `np.linalg.solve(A, b)`, yang memfaktorkan $A$ sebagai gantinya.

## Proyeksi

Proyeksi $\mathbf a$ ke arah $\mathbf b$ adalah titik terdekat ke $\mathbf a$ pada garis yang melewati $\mathbf b$:

<!-- formula: Proyeksi ke sebuah vektor -->
$$\operatorname{proj}_{\mathbf b}\mathbf a = \frac{\mathbf a^\top \mathbf b}{\mathbf b^\top\mathbf b}\,\mathbf b$$

Sisanya, $\mathbf a - \operatorname{proj}_{\mathbf b}\mathbf a$, ortogonal terhadap $\mathbf b$. [Least squares](#/lesson/linear-regression) adalah gagasan ini dalam banyak dimensi: prediksinya adalah proyeksi $\mathbf y$ ke ruang yang dibentang oleh kolom-kolom fitur.

## Eigenvector

Eigenvector dari matriks persegi $A$ adalah arah yang hanya direntangkan oleh $A$:

<!-- formula: Persamaan nilai eigen -->
$$A\mathbf v = \lambda \mathbf v$$

$\lambda$ adalah faktor rentangnya, yaitu nilai eigen (eigenvalue). Untuk matriks simetris seperti matriks kovarians, eigenvector-nya saling ortogonal dan yang nilai eigennya terbesar menunjuk ke arah dengan varians terbesar, yang menjadi inti [PCA](#/lesson/pca).

**Power iteration** menemukan eigenvector teratas itu: mulai dari vektor acak, lalu berulang kali kalikan dengan $A$ dan normalkan. Setiap perkalian membesarkan komponen di sepanjang eigenvector teratas paling cepat, sehingga komponen lain memudar.

<!-- exercise: project | Proyeksi dan cosine similarity -->
Tulis `project(a, b)` yang mengembalikan proyeksi `a` ke `b`, dan `cosine(a, b)` yang mengembalikan cosine similarity sebagai float.

~~~checks
memproyeksikan (3, 4) ke sumbu x menghasilkan (3, 0)
a dikurangi proyeksinya ortogonal terhadap b
memproyeksikan ke b atau 10 b menghasilkan titik yang sama
cosine bernilai 1 untuk arah yang sama, 0 untuk tegak lurus, -1 untuk berlawanan
~~~

<!-- hint: `a @ b` adalah hasil kali titik dua array 1-D; `np.linalg.norm(a)` adalah norma L2. -->
<!-- /exercise -->

<!-- exercise: power-iteration | Power iteration -->
Tulis `power_iteration(A, steps=200, seed=0)` untuk matriks simetris `A`. Mulai dari `np.random.default_rng(seed).normal(size=n)`, lalu ulangi: kalikan dengan `A`, bagi dengan normanya. Kembalikan `(eigenvalue, eigenvector)`, dengan nilai eigen berupa **Rayleigh quotient** $\lambda = \mathbf v^\top A \mathbf v$ untuk vektor satuan terakhir $\mathbf v$.

~~~checks
menemukan nilai eigen 3 dari [[2,1],[1,2]]
mengembalikan vektor satuan
sama dengan np.linalg.eigh pada matriks kovarians acak
A v sama dengan lambda v
~~~

<!-- hint: Normalkan dengan `v = v / np.linalg.norm(v)` setelah setiap perkalian, kalau tidak angkanya meledak atau menghilang. -->
<!-- hint: Untuk vektor satuan, `v @ A @ v` adalah Rayleigh quotient. -->
<!-- /exercise -->

<!-- quiz -->
1. Hasil kali titik dua vektor yang bukan nol bernilai 0. Apa artinya?
   - [ ] Salah satunya pasti vektor nol
   - [x] Keduanya ortogonal (tegak lurus)
   - [ ] Keduanya menunjuk ke arah yang sama
   > $\mathbf a^\top\mathbf b = \lVert\mathbf a\rVert\lVert\mathbf b\rVert\cos\theta$; dengan kedua norma positif, hasilnya 0 hanya jika $\cos\theta = 0$.
2. Mengapa lebih baik memakai `np.linalg.solve(A, b)` daripada `np.linalg.inv(A) @ b`?
   - [ ] `solve` bisa untuk matriks tidak persegi dan `inv` tidak
   - [x] Fungsi itu memfaktorkan A alih-alih membentuk inversnya, sehingga lebih cepat dan lebih akurat
   - [ ] Keduanya memberi jawaban berbeda dan hanya `solve` yang benar
   > Secara matematis keduanya memberi $A^{-1}\mathbf b$, tetapi membalik matriks secara eksplisit butuh kerja lebih banyak dan kehilangan presisi ketika $A$ hampir singular.
3. Satu fitur di datamu tepat dua kali fitur lain. Apa yang terjadi pada $X^\top X$?
   - [x] Menjadi singular (tidak punya invers), karena kolom-kolomnya bergantung linear
   - [ ] Tidak ada, informasi yang terduplikasi tidak berbahaya dalam aljabar linear
   - [ ] Semua nilai eigennya menjadi dua kali lipat
   > Kolom yang bergantung linear menurunkan rank $X$, dan $X^\top X$ mewarisi rank itu, jadi punya nilai eigen nol dan tidak punya invers.
4. Power iteration konvergen dengan lambat. Sifat matriks apa yang menyebabkannya?
   - [ ] Matriksnya simetris
   - [x] Dua nilai eigen terbesar ukurannya berdekatan
   - [ ] Vektor awalnya acak
   > Setiap langkah mengecilkan komponen kedua relatif terhadap yang pertama dengan rasio $|\lambda_2/\lambda_1|$. Jika rasio itu mendekati 1, dibutuhkan banyak langkah.
<!-- /quiz -->
