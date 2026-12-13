---
title: Support vector machine
summary: Margin terlebar yang mungkin di antara kelas-kelas. Hinge loss dan soft margin, melatih SVM linear dengan sub-gradient descent, dan kernel yang menggambar batas melengkung tanpa pernah menghitung fitur baru.
---

## Jalan terlebar

Banyak garis memisahkan dua kelas yang terpisah secara linear. Support vector machine memilih garis dengan **margin** terbesar: jalan kosong terlebar di antara kelas-kelas. Hanya titik-titik di tepi jalan, yaitu **support vector**, yang menentukannya; memindahkan titik lain (tanpa menyeberangi jalan) tidak mengubah apa pun.

Dengan label $y_i\in\{-1, +1\}$ dan classifier $f(\mathbf x) = \mathbf w^\top\mathbf x + b$, skalakan $\mathbf w$ sehingga titik-titik terdekat memenuhi $y_i f(\mathbf x_i) = 1$. Lebar margin lalu menjadi $2/\lVert\mathbf w\rVert$, jadi memaksimalkannya berarti meminimalkan $\lVert\mathbf w\rVert$:

<!-- formula: SVM hard margin -->
$$\min_{\mathbf w, b}\ \tfrac12\lVert\mathbf w\rVert^2 \quad\text{s.t.}\quad y_i(\mathbf w^\top\mathbf x_i + b) \ge 1\ \ \forall i$$

<!-- viz: svm-margin -->

## Soft margin dan hinge loss

Data nyata saling tumpang tindih, jadi kita mengizinkan pelanggaran dan membayarnya. **Hinge loss** bernilai nol untuk titik yang aman di sisi yang benar ($y f \ge 1$) dan membesar secara linear jika tidak:

<!-- formula: Hinge loss -->
$$\ell_{\text{hinge}}(y, f) = \max\big(0,\ 1 - y\,f\big)$$

<!-- formula: Tujuan SVM soft margin -->
$$\min_{\mathbf w, b}\ \frac{\lambda}{2}\lVert\mathbf w\rVert^2 + \frac1n\sum_{i=1}^n \max\big(0,\ 1 - y_i(\mathbf w^\top\mathbf x_i + b)\big)$$

Ini lagi-lagi minimisasi risiko empiris dengan regularisasi, seperti [regresi logistik](#/lesson/logistic-regression) dengan L2: hanya loss-nya yang berbeda. Hinge loss mengabaikan titik yang sudah benar dengan margin, karena itulah hanya support vector yang berpengaruh. $\lambda$ kecil ($C = 1/(\lambda n)$ besar dalam notasi library) mencocokkan data latih dengan ketat; $\lambda$ besar lebih suka margin lebar dengan lebih banyak pelanggaran.

## Melatih dengan sub-gradient descent

Hinge loss punya tekukan di $yf = 1$, tetapi **sub-gradien** bekerja dengan baik. Untuk setiap contoh dengan $y_i f(\mathbf x_i) < 1$, loss menyumbang $-y_i\mathbf x_i$ (dan $-y_i$ untuk $b$); contoh lain tidak menyumbang apa pun:

<!-- formula: Sub-gradien SVM -->
$$\mathbf g_{\mathbf w} = \lambda\mathbf w - \frac1n\sum_{i:\,y_if_i<1} y_i\mathbf x_i, \qquad g_b = -\frac1n\sum_{i:\,y_if_i<1} y_i$$

Algoritma Pegasos melakukan ini dengan mini-batch dan ukuran langkah $\eta_t = 1/(\lambda t)$. Library klasik justru menyelesaikan masalah **dual**, sebuah quadratic program atas satu koefisien per contoh, yang memungkinkan kernel.

## Kernel

Dalam dual, data hanya muncul lewat hasil kali titik $\mathbf x_i^\top\mathbf x_j$, dan fungsi keputusannya menjadi $f(\mathbf x) = \sum_i \alpha_i y_i\, \mathbf x_i^\top\mathbf x + b$ dengan $\alpha_i > 0$ hanya untuk support vector. Mengganti setiap hasil kali titik dengan **kernel** $k(\mathbf x, \mathbf x')$ mencocokkan SVM linear di ruang fitur (yang mungkin berdimensi tak hingga) tanpa pernah menghitung fiturnya: **kernel trick**. Yang paling sering dipakai adalah **kernel RBF** Gaussian:

<!-- formula: Kernel RBF -->
$$k(\mathbf x, \mathbf x') = \exp\!\big(-\gamma\,\lVert\mathbf x - \mathbf x'\rVert^2\big)$$

$\gamma$ besar membuat pengaruh setiap titik bersifat lokal dan batasnya bergelombang (berisiko overfit); $\gamma$ kecil membuatnya halus. $\gamma$ dan $C$ disetel bersama dengan [cross-validation](#/lesson/cross-validation). Matriks Gram dari kernel yang valid, $K_{ij} = k(\mathbf x_i,\mathbf x_j)$, selalu simetris dan semi-definit positif. Kernel muncul lagi di [Gaussian process](#/lesson/gaussian-processes).

## Posisi SVM saat ini

SVM berkernel adalah yang terbaik untuk banyak tugas sebelum deep learning. Biayanya tumbuh minimal kuadratik terhadap $n$ (matriks Gram berukuran $n\times n$), jadi cocok untuk dataset kecil dan menengah. SVM linear tetap unggul untuk data sparse berdimensi tinggi seperti teks.

<!-- exercise: linear-svm | Melatih SVM linear -->
Tulis `fit_svm(X, y, lam=0.01, lr=0.1, steps=1000)` untuk label di $\{-1, +1\}$: mulai dari nol dan jalankan sub-gradient descent full-batch dengan rumus di atas. Kembalikan `(w, b)`. Tulis juga `hinge_objective(X, y, w, b, lam)` yang mengembalikan tujuan soft margin sebagai float.

~~~checks
di w = 0, b = 0 setiap suku hinge bernilai 1
memisahkan dua awan titik
pelatihan menurunkan nilai tujuan
lambda yang lebih besar memberi w yang lebih kecil (margin lebih lebar)
langkah pertama dari nol memakai setiap contoh (semua margin 0 < 1)
~~~

<!-- hint: `active = y * (X @ w + b) < 1` memilih contoh yang menyumbang ke sub-gradien. -->
<!-- hint: `y[active] @ X[active]` menjumlahkan $y_i\mathbf x_i$ atas contoh-contoh yang aktif. -->
<!-- /exercise -->

<!-- exercise: rbf | Matriks Gram RBF -->
Tulis `rbf_kernel(A, B, gamma)` yang mengembalikan matriks `(n, m)` berisi $\exp(-\gamma\lVert\mathbf a_i - \mathbf b_j\rVert^2)$ tanpa loop Python.

~~~checks
cocok dengan rumusnya entri demi entri
k(x, x) = 1
matriks Gram satu himpunan simetris dan semi-definit positif
gamma yang lebih besar membuat kemiripan di luar diagonal lebih kecil
~~~

<!-- hint: Pakai ulang jarak kuadrat yang dijabarkan dari pelajaran NumPy, lalu terapkan `np.exp(-gamma * d2)`. -->
<!-- /exercise -->

<!-- quiz -->
1. Kamu membuang titik latih yang terletak jauh dari margin, di sisi yang benar. Apa yang terjadi pada SVM yang sudah dicocokkan?
   - [x] Tidak ada; hanya support vector yang menentukan batasnya
   - [ ] Margin-nya menyempit
   - [ ] Model harus dilatih ulang dari nol dan berubah total
   > Titik dengan $y f(\mathbf x) > 1$ punya hinge loss nol dan gradien nol, jadi tidak memengaruhi solusinya.
2. Apa perbedaan utama SVM linear dan regresi logistik dengan regularisasi L2?
   - [ ] SVM non-linear
   - [x] Loss-nya: hinge alih-alih logistik, sehingga SVM mengabaikan titik yang sudah terklasifikasi baik dan tidak memberi probabilitas
   - [ ] SVM tidak punya regularisasi
   > Keduanya meminimalkan penalti ditambah rata-rata loss atas skor linear yang sama.
3. SVM RBF punya akurasi latih hampir sempurna dan akurasi validasi yang buruk. Perubahan mana yang paling mungkin membantu?
   - [ ] Naikkan $\gamma$
   - [x] Turunkan $\gamma$ dan/atau turunkan $C$ (regularisasi lebih kuat)
   - [ ] Buang kernelnya
   > $\gamma$ besar memberi setiap titik radius pengaruh yang sangat kecil, dan $C$ besar menghukum setiap error latih: keduanya membuat overfit.
4. Apa yang dihindari kernel trick?
   - [ ] Menghitung hasil kali titik
   - [x] Menghitung pemetaan fitur berdimensi tinggi secara eksplisit; hanya nilai kernel antar pasangan titik yang dibutuhkan
   - [ ] Kebutuhan memilih hyperparameter
   > Kernel RBF bersesuaian dengan ruang fitur berdimensi tak hingga yang tidak akan pernah bisa dihitung secara langsung.
<!-- /quiz -->
