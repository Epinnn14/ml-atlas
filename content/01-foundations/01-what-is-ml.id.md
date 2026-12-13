---
title: Apa itu machine learning
summary: Mempelajari fungsi dari contoh, empat bahan yang dimiliki setiap metode, dan mengapa kita selalu menguji pada data yang belum pernah dilihat model.
---

## Gagasannya

Program biasa adalah aturan yang ditulis manusia: *jika email berisi "uang gratis", tandai sebagai spam*. Machine learning membalik cara itu. Kita mengumpulkan contoh input beserta jawaban yang kita inginkan, lalu membiarkan algoritma menemukan aturannya.

Secara formal, kita punya dataset berisi $n$ contoh $\{(\mathbf{x}_i, y_i)\}_{i=1}^{n}$. Setiap $\mathbf{x}_i \in \mathbb{R}^d$ adalah vektor **fitur** (luas rumah, usianya, jaraknya ke kota) dan $y_i$ adalah **target** (harganya). Kita menginginkan fungsi $f$ sehingga $f(\mathbf{x}) \approx y$ untuk input yang **belum** pernah kita lihat.

Bagian terakhir itulah intinya. Menghafal contoh latih itu mudah; memprediksi contoh baru dengan baik disebut **generalisasi**.

## Tiga jenis belajar

| Jenis | Yang kamu punya | Yang kamu pelajari | Contoh |
|---|---|---|---|
| Supervised | input dan jawaban yang benar | pemetaan $\mathbf{x} \mapsto y$ | harga dari fitur rumah, spam atau bukan |
| Unsupervised | hanya input | struktur: kelompok, arah, kepadatan | segmen pelanggan, kompresi gambar |
| Reinforcement | lingkungan yang memberi hadiah | policy: aksi mana yang diambil | bermain game, mengendalikan robot |

Supervised learning terbagi lagi menurut jenis targetnya: **regresi** jika $y$ berupa angka, **klasifikasi** jika $y$ adalah salah satu dari beberapa kelas.

## Empat bahan

Hampir setiap metode di atlas ini adalah empat bagian yang sama yang disusun dengan cara berbeda:

1. **Data**: contoh-contohnya, dibagi menjadi bagian latih dan bagian tes.
2. **Model**: keluarga fungsi $f_{\boldsymbol\theta}$ dengan **parameter** yang bisa diatur $\boldsymbol\theta$. Garis $f(x) = wx + b$ punya parameter $w$ dan $b$.
3. **Loss**: angka yang menyatakan seberapa salah model pada data. Untuk regresi yang biasa dipakai adalah mean squared error.
4. **Optimizer**: prosedur yang mengubah $\boldsymbol\theta$ agar loss makin kecil.

<!-- formula: Mean squared error -->
$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} \left(y_i - \hat{y}_i\right)^2$$

Di sini $\hat{y}_i = f_{\boldsymbol\theta}(\mathbf{x}_i)$ adalah prediksinya. Pengkuadratan membuat setiap error positif dan menghukum error besar jauh lebih berat daripada error kecil.

Melatih berarti menyelesaikan

<!-- formula: Minimisasi risiko empiris -->
$$\hat{\boldsymbol\theta} = \arg\min_{\boldsymbol\theta} \; \frac{1}{n}\sum_{i=1}^{n} L\big(y_i, f_{\boldsymbol\theta}(\mathbf{x}_i)\big)$$

yang disebut **minimisasi risiko empiris** (empirical risk minimisation): kita meminimalkan rata-rata loss pada data yang kita punya, dengan harapan nilainya dekat dengan loss pada semua data yang akan pernah kita temui.

<!-- viz: learning-loop -->

## Selalu sisihkan test set

Jika kamu menilai model pada contoh yang sama dengan yang dipelajarinya, model yang menghafal segalanya akan tampak sempurna. Jadi sebelum melatih, sisihkan sebagian data, biasanya 20%. Latih pada sisanya. Laporkan skor hanya pada bagian yang disisihkan.

Dua kebiasaan yang penting sejak hari pertama:

- **Acak dulu sebelum membagi**, kecuali urutannya bermakna (deret waktu, lihat [time series](#/lesson/time-series)). File data sering terurut, dan 20% terakhir dari file terurut bukan sampel yang adil.
- **Bandingkan dengan baseline.** Memprediksi rata-rata target latih untuk semua orang adalah regressor paling sederhana. Model yang tidak bisa mengalahkannya belum mempelajari apa pun yang berguna.

<!-- exercise: mse | Mean squared error dan baseline rata-rata -->
Tulis `mse(y, y_hat)` yang mengembalikan mean squared error sebagai float Python, dan `mean_baseline(y_train, n)` yang mengembalikan array sepanjang `n` berisi rata-rata `y_train`.

Pakai NumPy dan tanpa loop.

~~~checks
mse([1,2,3], [1,2,5]) bernilai 4/3
prediksi yang sempurna punya error 0
mse mengembalikan float biasa
baseline mengulang rata-rata data latih
tidak ada konstanta lain yang MSE latihnya lebih rendah dari rata-rata
~~~

<!-- hint: `np.mean((y - y_hat) ** 2)` menghasilkan skalar NumPy; bungkus dengan `float(...)`. -->
<!-- hint: `np.full(n, value)` membuat array sepanjang n berisi value. -->
<!-- /exercise -->

<!-- exercise: split | Pembagian latih/tes yang diacak -->
Tulis `train_test_split(X, y, test_frac, seed)` yang mengacak baris dengan `np.random.default_rng(seed).permutation`, lalu memasukkan `round(test_frac * n)` baris pertama hasil acakan ke test set dan sisanya ke training set. Kembalikan `X_train, X_test, y_train, y_test`. Baris `X` dan `y` harus tetap berpasangan.

~~~checks
20 baris dengan test_frac=0.25 menghasilkan 15 baris latih dan 5 baris tes
setiap baris X tetap bersebelahan dengan y miliknya
latih dan tes bersama-sama memuat setiap baris tepat sekali
pembagiannya diacak, dan seed yang sama memberi pembagian yang sama
baris tes adalah baris pertama dari default_rng(seed).permutation(n)
~~~

<!-- hint: `order = np.random.default_rng(seed).permutation(n)` memberi indeks yang sudah diacak. -->
<!-- hint: Indeks kedua array dengan array indeks yang sama: `X[train], X[test], y[train], y[test]`. -->
<!-- /exercise -->

<!-- quiz -->
1. Sebuah model mendapat akurasi 99% pada data latihnya dan 61% pada test set yang disisihkan. Apa penjelasan yang paling mungkin?
   - [ ] Test set-nya terlalu kecil untuk dipercaya
   - [x] Model menghafal data latih alih-alih mempelajari pola yang bisa digeneralisasi
   - [ ] Model butuh lebih banyak parameter
   > Selisih besar antara skor latih dan tes adalah ciri khas overfitting. Lebih banyak parameter biasanya memperburuknya, bukan memperbaikinya.
2. Kamu ingin mengelompokkan pelanggan menurut kebiasaan belanjanya dan belum ada yang memberi label kelompok. Jenis belajar apa ini?
   - [ ] Klasifikasi supervised
   - [ ] Reinforcement learning
   - [x] Unsupervised learning
   > Tidak ada target $y$, hanya input. Menemukan kelompok dalam data tanpa label adalah clustering, salah satu bentuk unsupervised learning.
3. Mengapa mean squared error mengkuadratkan selisih alih-alih langsung menjumlahkannya?
   - [ ] Pengkuadratan membuat perhitungan lebih cepat
   - [x] Supaya error positif dan negatif tidak saling meniadakan, dan error besar dihitung lebih berat
   - [ ] Supaya loss selalu di antara 0 dan 1
   > Selisih mentah bisa saling meniadakan menjadi nol bahkan untuk model yang buruk. Pengkuadratan membuat setiap suku positif dan memberi bobot jauh lebih besar pada satu error besar daripada beberapa error kecil.
4. File data terurut menurut tanggal dan kamu memisahkan 20% baris terakhir sebagai test set tanpa mengacak. Untuk masalah biasa (bukan deret waktu), apa yang salah?
   - [x] Test set berasal dari periode yang berbeda dengan training set, jadi skornya bias
   - [ ] Tidak ada, urutan baris tidak pernah penting
   - [ ] Model akan berlatih lebih lambat
   > Data terurut menaruh semua contoh terakhir di test set. Kecuali kamu memang sedang meramal masa depan, acak dulu supaya kedua bagian menjadi sampel yang adil.
<!-- /quiz -->
