---
title: Principal component analysis
summary: Temukan arah tempat data paling bervariasi, proyeksikan ke beberapa di antaranya, lalu rekonstruksi. PCA lewat matriks kovarians dan lewat SVD, explained variance, dan kapan memakainya.
---

## Lebih sedikit dimensi, sebagian besar informasi

Data dengan banyak fitur sering hanya bervariasi di sepanjang beberapa arah: tinggi badan dan rentang lengan bergerak bersama, piksel-piksel wajah jauh dari independen. **PCA** menemukan himpunan arah ortonormal, yaitu **principal component**, yang diurutkan menurut seberapa banyak varians data berada di sepanjang masing-masing. Mempertahankan $k$ yang pertama memberi ringkasan linear $k$ dimensi terbaik dari data.

Kegunaannya: memampatkan fitur sebelum model lain, memvisualisasikan data berdimensi tinggi dalam 2-D, menghilangkan noise, dan menghilangkan korelasi antar fitur.

## Varians di sepanjang sebuah arah

Pusatkan datanya, $X_c = X - \bar{\mathbf x}$. Proyeksi data ke vektor satuan $\mathbf v$ punya varians $\mathbf v^\top S\mathbf v$, dengan $S$ matriks kovarians:

<!-- formula: Matriks kovarians -->
$$S = \frac{1}{n-1}X_c^\top X_c$$

Memaksimalkan $\mathbf v^\top S\mathbf v$ dengan syarat $\lVert\mathbf v\rVert = 1$ (dengan pengali Lagrange) menghasilkan $S\mathbf v = \lambda\mathbf v$: arah terbaik adalah [eigenvector](#/lesson/linear-algebra) teratas $S$, dan varians di sepanjangnya adalah nilai eigen $\lambda$. Komponen kedua adalah arah terbaik yang ortogonal terhadap yang pertama, dan seterusnya: komponen-komponennya adalah eigenvector $S$ yang diurutkan menurut nilai eigen.

<!-- viz: pca -->

## Lewat SVD

Dalam praktik PCA dihitung dari **singular value decomposition** data yang sudah dipusatkan, yang lebih akurat daripada membentuk $S$:

<!-- formula: SVD data yang dipusatkan -->
$$X_c = U\Sigma V^\top$$

Kolom-kolom $V$ adalah principal component, dan nilai eigen $S$ adalah $\lambda_j = \sigma_j^2/(n-1)$. Data hasil proyeksi (**skor**) adalah $X_cV_k = U_k\Sigma_k$.

## Proyeksi dan rekonstruksi

Dengan $k$ komponen pertama $V_k$ (shape $d\times k$):

<!-- formula: Proyeksi dan rekonstruksi PCA -->
$$Z = X_cV_k, \qquad \hat X = ZV_k^\top + \bar{\mathbf x}$$

Di antara semua aproksimasi berrank $k$, rekonstruksi ini punya squared error terkecil. Proporsi varians yang dipertahankan adalah **explained variance ratio**:

<!-- formula: Explained variance ratio -->
$$\frac{\sum_{j=1}^k\lambda_j}{\sum_{j=1}^d\lambda_j}$$

Pilihan yang umum adalah $k$ terkecil yang mempertahankan 90–95% varians, atau siku dari **scree plot** nilai eigen.

## Peringatan

- **Skala penting.** PCA mengejar varians, jadi fitur yang diukur dalam satuan besar mendominasi. Standarkan dulu kecuali satuannya sebanding.
- **Arah, bukan fitur.** Setiap komponen mencampur semua fitur asli, jadi lebih sulit ditafsirkan.
- **Hanya linear.** Data pada permukaan melengkung ("swiss roll") butuh [metode non-linear](#/lesson/manifold-learning).
- **Varians bukan relevansi.** Arah dengan varians terbesar tidak selalu yang memprediksi label; arah bervarians rendah bisa membawa sinyalnya.

<!-- exercise: pca-svd | PCA dengan SVD -->
Tulis class `PCA(k)` dengan `fit(X)` yang menyimpan `self.mean_`, `self.components_` (shape `(k, d)`, baris-barisnya adalah arah principal satuan, terurut menurut varians) dan `self.explained_variance_` (nilai eigen $k$ teratas $\sigma_j^2/(n-1)$), lalu `transform(X)` dan `inverse_transform(Z)`. Pakai `np.linalg.svd(Xc, full_matrices=False)`.

~~~checks
komponen berukuran (k, d) dan transform memberi (n, k)
komponen-komponennya ortonormal
explained variance adalah nilai eigen teratas matriks kovarians
2 komponen merekonstruksi data yang hampir 2-D ini hampir sempurna
koordinat hasil proyeksi tidak berkorelasi, dengan varians = explained_variance_
~~~

<!-- hint: Baris-baris `Vt` dari SVD data yang dipusatkan adalah arah principal, sudah terurut. -->
<!-- /exercise -->

<!-- exercise: choose-k | Berapa banyak komponen? -->
Tulis `components_for(X, threshold)` yang mengembalikan $k$ terkecil yang explained variance ratio kumulatifnya mencapai minimal `threshold` (misalnya 0.95). Hitung semua nilai eigen dari nilai singular data yang dipusatkan.

~~~checks
jawabannya adalah k pertama yang mencapai ambang
dua arah dominan memuat lebih dari 95% di sini
ambang 1.0 bisa membutuhkan setiap komponen
~~~

<!-- hint: `np.cumsum(s**2) / np.sum(s**2)` adalah rasio kumulatifnya; `np.searchsorted` menemukan posisi pertama yang mencapai ambang. -->
<!-- /exercise -->

<!-- quiz -->
1. Kamu menjalankan PCA pada fitur "pendapatan dalam rupiah" dan "usia dalam tahun" tanpa penskalaan. Apa komponen pertamanya?
   - [x] Hampir seluruhnya arah pendapatan, karena variansnya sangat besar dalam satuan itu
   - [ ] Campuran yang sama dari keduanya
   - [ ] Hampir seluruhnya usia
   > PCA memaksimalkan varians dalam satuan yang diberikan. Standarkan dulu agar setiap fitur mulai dengan varians 1.
2. Tiga komponen pertama menjelaskan 98% varians dari 50 fitur. Apa yang ditunjukkan hal itu?
   - [ ] Tiga fitur itulah yang penting
   - [x] Data berada dekat dengan subruang linear 3 dimensi
   - [ ] 47 fitur lainnya noise dan harus dihapus
   > Komponen adalah kombinasi dari semua fitur; rasio yang tinggi berarti tiga kombinasi menangkap hampir semua variasi.
3. Mengapa menghitung PCA dari SVD data alih-alih dari eigenvector $X^\top X$?
   - [ ] Keduanya memberi komponen yang berbeda
   - [x] Menghindari pengkuadratan matriks data, yang kehilangan presisi numerik
   - [ ] SVD satu-satunya metode yang memusatkan data
   > Membentuk $X^\top X$ mengkuadratkan condition number; SVD bekerja langsung pada $X$.
4. Untuk tugas klasifikasi, mengapa principal component teratas bisa menjadi pilihan fitur yang buruk?
   - [x] Arah dengan varians terbesar belum tentu yang memisahkan kelas-kelas
   - [ ] PCA tidak bisa dipakai sebelum klasifikasi
   - [ ] Komponen-komponennya saling berkorelasi
   > PCA mengabaikan label. Arah bervarians kecil bisa jadi yang paling berpengaruh.
<!-- /quiz -->
