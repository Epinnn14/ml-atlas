---
title: Proyek mini: jaringan saraf dari nol
summary: Level 3 dirangkai menjadi satu. Bangun jaringan dua lapis dengan NumPy, turunkan gradiennya lalu periksa secara numerik, kemudian latih dengan Adam pada data yang tidak bisa dipisahkan oleh garis lurus.
---

## Tugasnya

Dua jenis titik berada dalam bentuk bulan sabit yang saling bertautan. Tidak ada garis lurus yang memisahkannya, jadi regresi logistik gagal, tetapi jaringan saraf kecil bisa membengkokkan batasnya mengelilingi titik-titik itu. Kamu akan menulis setiap bagiannya sendiri:

1. **Forward pass**: inisialisasi bobot dan hitung probabilitas prediksi jaringan.
2. **Backward pass**: gradien loss, diperiksa terhadap gradien numerik.
3. **Pelatihan**: Adam, mini-batch, dan kurva loss yang turun.

Jaringannya adalah $\mathbf h = \text{ReLU}(X W_1 + \mathbf b_1)$, $\hat{\mathbf p} = \sigma(\mathbf h W_2 + b_2)$, dilatih dengan rata-rata binary cross-entropy. Langkah berikutnya dimulai dari versi langkah sebelumnya yang sudah berfungsi.

<!-- exercise: forward | Langkah 1: inisialisasi dan jalankan forward -->
Tulis `init_params(d, hidden, seed=0)` yang mengembalikan dictionary berisi `"W1"` ber-shape `(d, hidden)` yang diambil dari sebaran normal dengan simpangan baku $\sqrt{2/d}$ (inisialisasi He, `rng = np.random.default_rng(seed)`, lalu `rng.normal(0, np.sqrt(2 / d), (d, hidden))`), `"b1"` berisi nol ber-shape `(hidden,)`, `"W2"` dari `rng.normal(0, np.sqrt(2 / hidden), (hidden,))`, dan `"b2"` sama dengan `0.0`.

Lalu tulis `forward(params, X)` yang mengembalikan `(p, cache)`, dengan `p` berisi satu probabilitas per baris dan `cache` dictionary yang minimal memuat `"X"`, `"z1"` (sebelum ReLU), dan `"h"` (sesudahnya).

~~~checks
bobot dan bias punya shape yang benar, bias dimulai dari 0
W1 diambil dengan simpangan baku sqrt(2 / d)
seed yang sama memberi bobot yang sama
forward menghitung sigmoid(relu(X W1 + b1) W2 + b2)
~~~

<!-- hint: `z1 = X @ W1 + b1`, `h = np.maximum(z1, 0)`, lalu `z2 = h @ W2 + b2` dan sigmoid-nya. -->
<!-- /exercise -->

## Gradiennya

Dengan $\hat p = \sigma(z_2)$ dan rata-rata cross-entropy atas $n$ baris, sigmoid dan log saling meniadakan dan sinyal error di output menjadi sekadar $\hat p - y$:

<!-- formula: Backpropagation melalui jaringan dua lapis -->
$$\delta_2 = \frac{\hat{\mathbf p} - \mathbf y}{n}, \quad \nabla W_2 = H^\top \delta_2, \quad \delta_1 = (\delta_2 W_2^\top) \odot \mathbb 1[Z_1 > 0], \quad \nabla W_1 = X^\top \delta_1$$

dan gradien setiap bias adalah jumlah $\delta$-nya atas baris-baris. Pemeriksaan numerik, yaitu menggeser satu bobot sebesar $\varepsilon$ kecil dan melihat loss-nya, menangkap hampir setiap kesalahan di sini.

<!-- exercise: backward | Langkah 2: backpropagation -->
Tulis `loss(p, y)`, rata-rata binary cross-entropy (potong `p` ke `[1e-12, 1 - 1e-12]` lebih dulu), dan `backward(params, cache, y)` yang mengembalikan dictionary gradien dengan kunci dan shape yang sama seperti `params`. `forward` dari langkah 1 ada di kode awal.

~~~checks
loss adalah rata-rata binary cross-entropy
probabilitas tepat 0 atau 1 tidak memberi inf
gradien punya kunci dan shape yang sama dengan parameter
setiap gradien cocok dengan perkiraan numerik
~~~

<!-- hint: `d2 = (p - y) / n` punya satu nilai per baris; `np.outer(d2, W2)` menyebarkannya kembali ke unit-unit tersembunyi. -->
<!-- hint: Kalikan dengan `(z1 > 0)` agar gradien hanya lewat di tempat ReLU aktif. -->
<!-- /exercise -->

## Melatih dengan Adam

Adam menyimpan rata-rata berjalan setiap gradien ($m$) dan kuadratnya ($v$), mengoreksi keduanya karena dimulai dari nol, dan menskalakan setiap langkah dengan $1/\sqrt{\hat v}$:

<!-- formula: Update Adam -->
$$m \leftarrow \beta_1 m + (1-\beta_1) g, \quad v \leftarrow \beta_2 v + (1-\beta_2) g^2, \quad \theta \leftarrow \theta - \eta \frac{m / (1-\beta_1^t)}{\sqrt{v / (1-\beta_2^t)} + \varepsilon}$$

<!-- exercise: train | Langkah 3: latih dengan Adam -->
Tulis `train(X, y, hidden=16, epochs=200, lr=0.01, batch_size=32, seed=0)` yang mengembalikan `(params, losses)`:

1. `params = init_params(X.shape[1], hidden, seed)` dan `rng = np.random.default_rng(seed)`; keadaan Adam `m` dan `v` dimulai dari nol untuk setiap parameter, dengan $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$, dan penghitung langkah `t` yang bertambah 1 per update.
2. Setiap epoch, acak dengan `rng.permutation(n)` lalu update pada mini-batch berurutan berukuran `batch_size`.
3. Setelah setiap epoch, tambahkan loss pada **seluruh** training set ke `losses`.

Langkah 1 dan 2 ada di kode awal.

~~~checks
satu loss per epoch, diukur pada seluruh training set
loss setelah pelatihan jauh di bawah loss setelah satu epoch
jaringan yang sudah dilatih mengklasifikasi titik-titik baru dari bulan sabit itu hampir sempurna
langkah Adam yang pertama menggeser setiap bobot sekitar lr berlawanan dengan tanda gradiennya
~~~

<!-- hint: Simpan `m` dan `v` sebagai dictionary dengan kunci yang sama seperti `params`, dan naikkan `t` sekali per mini-batch, sebelum koreksi bias. -->
<!-- hint: Catat loss dengan `loss(forward(params, X)[0], y)` setelah loop dalam, bukan per batch. -->
<!-- /exercise -->

## Yang sudah kamu bangun

Jaringan saraf tanpa library yang berpikir untukmu: forward pass, backpropagation yang diverifikasi terhadap gradien numerik, dan Adam. `loss.backward()` dan `optim.Adam` di PyTorch melakukan persis hal ini, untuk jaringan dengan miliaran bobot alih-alih beberapa puluh.

<!-- quiz -->
1. Mengapa error output menyederhana menjadi p̂ − y?
   - [x] Turunan cross-entropy dan turunan sigmoid saling meniadakan
   - [ ] Karena ReLU linear
   - [ ] Itu hanya perkiraan
   > Memasangkan output sigmoid dengan cross-entropy dipilih justru karena gradiennya menjadi sesederhana ini dan tidak menghilang ketika sigmoid jenuh.
2. Apa yang ditangkap pemeriksaan gradien numerik?
   - [x] Kesalahan dalam rumus gradien yang diturunkan, seperti transpos yang hilang atau mask ReLU yang terlupa
   - [ ] Learning rate yang terlalu besar
   - [ ] Overfitting
   > Pemeriksaan itu membandingkan gradien analitikmu dengan beda hingga loss; tidak mengatakan apa pun tentang jalannya pelatihan.
3. Mengapa Adam membagi dengan √v̂?
   - [x] Setiap bobot mendapat langkah yang diskalakan menurut ukuran gradien khasnya sendiri, sehingga arah curam dan datar bergerak dengan laju yang serupa
   - [ ] Untuk membuat loss lebih kecil
   - [ ] Untuk menambahkan noise
   > Bobot dengan gradien besar mengambil langkah yang relatif lebih kecil, dan bobot dengan gradien sangat kecil langkah yang relatif lebih besar.
<!-- /quiz -->
