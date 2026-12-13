---
title: Gaussian process
summary: Prior langsung atas fungsi, yang didefinisikan oleh kernel. Rata-rata dan varians posterior dalam bentuk tertutup, cara Cholesky untuk menghitungnya, dan menyetel kernel lewat marginal likelihood.
---

## Sebaran atas fungsi

**Gaussian process** (GP) adalah sebaran atas fungsi sehingga nilai-nilai di himpunan input berhingga mana pun bersama-sama berupa Gaussian. GP didefinisikan oleh fungsi rata-rata (biasanya 0) dan **kernel** $k(\mathbf x, \mathbf x')$ yang memberi kovarians antara nilai fungsi di dua input:

<!-- formula: Prior Gaussian process -->
$$f \sim \mathcal{GP}\big(0,\ k(\mathbf x, \mathbf x')\big) \quad\Longleftrightarrow\quad \big(f(\mathbf x_1),\dots,f(\mathbf x_n)\big) \sim \mathcal N(\mathbf 0, K),\ \ K_{ij} = k(\mathbf x_i, \mathbf x_j)$$

Kernel menyimpan asumsi tentang fungsinya. Kernel squared-exponential (RBF), yang sama dengan di [SVM](#/lesson/svm), menyatakan input yang berdekatan punya output yang mirip dan fungsinya sangat mulus:

<!-- formula: Kernel squared-exponential -->
$$k(\mathbf x, \mathbf x') = \sigma_f^2\exp\!\Big(-\frac{\lVert\mathbf x - \mathbf x'\rVert^2}{2\ell^2}\Big)$$

**Length-scale** $\ell$ menyatakan seberapa jauh kamu bergeser sebelum fungsinya berubah cukup besar; $\sigma_f^2$ menetapkan amplitudo khasnya. Kernel lain menyimpan kekasaran (Matérn), periodisitas, atau tren linear, dan kernel bisa dijumlahkan dan dikalikan untuk menggabungkan asumsi. GP adalah [regresi linear Bayesian](#/lesson/bayesian-regression) dengan fitur (yang mungkin tak hingga banyaknya) yang tersirat dari kernel.

## Posterior

Amati $\mathbf y = f(X) + \boldsymbol\varepsilon$ dengan varians noise $\sigma_n^2$. Output latih dan nilai fungsi di titik tes $X_*$ bersama-sama berupa Gaussian, dan pengondisian memberi posterior dalam bentuk tertutup:

<!-- formula: Rata-rata dan kovarians posterior GP -->
$$\boldsymbol\mu_* = K_*^\top(K + \sigma_n^2I)^{-1}\mathbf y, \qquad \Sigma_* = K_{**} - K_*^\top(K + \sigma_n^2I)^{-1}K_*$$

dengan $K = k(X, X)$, $K_* = k(X, X_*)$, dan $K_{**} = k(X_*, X_*)$. Rata-ratanya menginterpolasi data dengan mulus; variansnya kecil di dekat pengamatan dan kembali ke prior $\sigma_f^2$ jauh darinya. Tambahkan $\sigma_n^2$ untuk memprediksi pengamatan bernoise, bukan fungsinya sendiri.

<!-- viz: gp -->

## Menghitungnya dengan stabil

Jangan pernah membalik matriksnya. Faktorkan $K + \sigma_n^2 I = LL^\top$ dengan **dekomposisi Cholesky** lalu selesaikan sistem segitiga:

1. $\boldsymbol\alpha = L^\top\backslash(L\backslash\mathbf y)$, jadi $\boldsymbol\mu_* = K_*^\top\boldsymbol\alpha$.
2. $V = L\backslash K_*$, jadi varians prediktifnya $\operatorname{diag}(K_{**}) - \sum_{\text{baris}} V^2$.

"Jitter" kecil (misalnya $10^{-8}$) di diagonal mencegah faktorisasinya gagal di floating point.

## Mempelajari kernel

Parameter kernel dicocokkan dengan memaksimalkan **log marginal likelihood**:

<!-- formula: Log marginal likelihood GP -->
$$\log p(\mathbf y\mid X) = -\tfrac12\mathbf y^\top(K + \sigma_n^2I)^{-1}\mathbf y - \tfrac12\log\lvert K + \sigma_n^2I\rvert - \tfrac n2\log 2\pi$$

Suku pertama menghadiahi kecocokan dengan data, suku kedua menghukum kompleksitas (length-scale pendek membuat matriksnya lebih well-conditioned tetapi bisa "menjelaskan" data apa pun). Dengan faktor Cholesky, $\log\lvert K + \sigma_n^2 I\rvert = 2\sum_i\log L_{ii}$. Pisau cukur Occam bawaan ini adalah daya tarik utama GP: tidak perlu validation set untuk memilih $\ell$.

## Kekuatan dan batasan

GP memberi ketidakpastian yang terkalibrasi baik dari sedikit data, yang menjadikannya model standar di dalam **Bayesian optimisation**: menyetel hal-hal yang mahal (hyperparameter, eksperimen) dengan memilih setiap percobaan berikutnya di tempat GP memprediksi hasil yang bagus atau sangat tidak pasti. Biayanya $O(n^3)$ waktu dan $O(n^2)$ memori, jadi GP eksak cocok sampai beberapa ribu titik; aproksimasi sparse dan inducing point bisa lebih jauh.

<!-- exercise: gp-posterior | Regresi GP dengan Cholesky -->
Tulis `gp_posterior(X, y, X_star, kernel, noise)` yang mengembalikan `(mean, var)` dari fungsi laten di `X_star` (varians $f$, tidak termasuk noise), dihitung dengan `np.linalg.cholesky` dan `np.linalg.solve` (tanpa `inv`). `kernel(A, B)` mengembalikan matriks kernel; tambahkan `noise` (sebuah varians) ke diagonal data latih.

~~~checks
sama dengan rumus buku teks yang memakai invers eksplisit
dengan noise hampir nol, rata-ratanya melewati data dan variansnya di sana ~0
jauh dari data, rata-rata -> 0 dan varians -> sf2
varians posterior tidak negatif (sampai batas pembulatan)
~~~

<!-- hint: `L = np.linalg.cholesky(K)`; lalu `alpha = solve(L.T, solve(L, y))` dan `V = solve(L, Ks)`. -->
<!-- /exercise -->

<!-- exercise: gp-evidence | Memilih length-scale lewat marginal likelihood -->
Tulis `log_marginal_likelihood(X, y, ell, noise)` untuk kernel RBF dengan $\sigma_f^2 = 1$, memakai faktor Cholesky untuk suku kuadratik maupun log-determinan. Lalu `best_ell(X, y, ells, noise)` mengembalikan length-scale di `ells` dengan nilai tertinggi.

~~~checks
cocok dengan rumus yang memakai invers dan determinan eksplisit
memilih length-scale yang dekat dengan yang menghasilkan data
length-scale yang sangat pendek dan sangat panjang menjelaskan data lebih buruk
~~~

<!-- hint: $\log\lvert C\rvert = 2\sum_i\log L_{ii}$, jadi suku keduanya `-np.sum(np.log(np.diag(L)))`. -->
<!-- /exercise -->

<!-- quiz -->
1. Apa yang diatur length-scale $\ell$ sebuah GP?
   - [ ] Tingkat noise
   - [x] Seberapa jauh dua input harus berjarak sebelum nilai fungsinya hampir independen
   - [ ] Banyaknya titik latih
   > Length-scale pendek memberi fungsi yang bergelombang, yang panjang memberi fungsi mulus yang berubah perlahan.
2. Apa yang terjadi pada varians posterior GP di sebuah input latih ketika noise-nya sangat kecil?
   - [x] Turun hampir nol, karena nilai fungsi di sana sudah diketahui
   - [ ] Sama dengan varians prior
   - [ ] Menjadi negatif
   > Mengondisikan pada pengamatan yang hampir tanpa noise memastikan nilai fungsi di titik itu.
3. Mengapa GP eksak terbatas pada beberapa ribu titik latih?
   - [ ] Kernel tidak bisa dihitung untuk lebih banyak titik
   - [x] Memfaktorkan matriks kernel $n\times n$ berbiaya $O(n^3)$ waktu dan $O(n^2)$ memori
   - [ ] Marginal likelihood tidak terdefinisi untuk $n$ besar
   > Aproksimasi sparse dengan $m \ll n$ inducing point mengurangi biayanya menjadi $O(nm^2)$.
4. Mengapa GP cocok untuk Bayesian optimisation pada eksperimen yang mahal?
   - [x] GP memberi perkiraan ketidakpastian yang baik dari sedikit pengamatan, yang memandu ke mana mencoba berikutnya
   - [ ] GP model tercepat untuk dilatih pada data besar
   - [ ] GP tidak butuh kernel
   > Memilih titik yang menjanjikan atau tidak pasti butuh rentang error yang bisa diandalkan, persis yang diberikan GP.
<!-- /quiz -->
