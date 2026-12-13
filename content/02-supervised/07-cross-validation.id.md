---
title: Cross-validation dan pemilihan model
summary: Pakai setiap contoh untuk pelatihan sekaligus validasi dengan k-fold cross-validation, setel hyperparameter tanpa menipu diri sendiri, dan ketahui kapan fold biasa itu salah.
---

## Masalah dengan satu pembagian validasi

Satu validation set berisi 100 contoh memberi skor yang bernoise: pembagian acak lain bisa mengurutkan model-modelmu secara berbeda. Menyisihkan lebih banyak data untuk validasi menyisakan lebih sedikit untuk pelatihan. **k-fold cross-validation** menyelesaikan kedua masalah itu.

## k-fold cross-validation

1. Acak data lalu potong menjadi $k$ **fold** yang sama besar (biasanya $k = 5$ atau $10$).
2. Untuk setiap fold $j$: latih pada $k - 1$ fold lainnya, evaluasi pada fold $j$.
3. Laporkan rata-rata dari $k$ skor itu, dan simpangan bakunya sebagai ukuran seberapa stabil hasilnya.

<!-- formula: Perkiraan cross-validation -->
$$\text{CV}(k) = \frac1k\sum_{j=1}^{k} \text{skor}\big(\text{model yang dilatih tanpa fold } j,\ \text{fold } j\big)$$

Setiap contoh dipakai untuk validasi tepat sekali dan untuk pelatihan $k - 1$ kali. Biayanya melatih $k$ model. Dengan $k = n$ ini menjadi **leave-one-out**: hampir tidak bias, tetapi mahal dan variansnya tinggi.

<!-- viz: kfold -->

## Menyetel hyperparameter

Hyperparameter ($\lambda$ di [ridge](#/lesson/regularization), $k$ di [k-NN](#/lesson/knn), kedalaman pohon) dipilih dengan menghitung skor CV untuk setiap kandidat dan menyimpan yang terbaik, yaitu **grid search**. Lalu latih ulang pada seluruh data latih dengan nilai yang terpilih.

Jebakan halus: skor CV terbaik dari banyak kandidat itu terlalu optimis, karena kamu memilih yang paling beruntung. Angka akhir yang jujur harus berasal dari test set yang tidak ikut dalam pencarian. Jika kamu juga butuh perkiraan jujur dari seluruh prosedur penyetelan dengan data yang sedikit, pakai **nested cross-validation**: loop CV dalam memilih hyperparameter, loop luar mengukur seberapa baik pilihan itu tergeneralisasi.

## Setiap langkah di dalam fold

Apa pun yang dipelajari dari data harus berada di dalam loop: statistik penskalaan, nilai imputasi, pemilihan fitur, oversampling. Cocokkan semuanya hanya pada fold latih dan terapkan ke fold validasi. Memilih "20 fitur terbaik" pada seluruh dataset lalu melakukan cross-validation memberi skor yang sangat terlalu optimis, bahkan pada noise murni.

## Kapan fold biasa itu salah

Fold acak mengasumsikan contoh-contohnya independen. Asumsi itu tidak berlaku ketika:

- **Kelompok**: beberapa baris per pasien, pelanggan, atau sesi foto. Baris dari satu kelompok di latih dan validasi sekaligus membocorkan identitas. Pakai **group k-fold**: seluruh kelompok masuk ke satu fold.
- **Waktu**: hari esok tidak boleh dipakai untuk memprediksi hari ini. Pakai pembagian **forward-chaining**: latih pada semua sebelum titik potong, validasi pada periode sesudahnya, lalu geser titik potongnya maju ([deret waktu](#/lesson/time-series)).
- **Ketidakseimbangan**: sebuah fold bisa berakhir hampir tanpa positif. Fold **stratified** menjaga proporsi kelas tetap sama di setiap fold.

<!-- exercise: kfold | Indeks k-fold -->
Tulis `kfold_indices(n, k, seed=0)` yang mengacak `np.arange(n)` dengan `np.random.default_rng(seed).permutation(n)`, membagi urutan acak itu menjadi `k` fold yang hampir sama besar dengan `np.array_split`, dan mengembalikan list berisi `k` pasangan `(train_idx, val_idx)`, satu per fold.

~~~checks
mengembalikan k pasangan
fold validasi mencakup setiap indeks tepat sekali
latih dan validasi tidak pernah tumpang tindih dan bersama-sama memuat semua indeks
ukuran fold berbeda paling banyak satu
fold pertama bukan sekadar baris-baris pertama
~~~
<!-- /exercise -->

<!-- exercise: cv-ridge | Memilih lambda untuk ridge dengan cross-validation -->
Tulis `cv_mse(X, y, lam, k=5, seed=0)` yang mengembalikan rata-rata MSE validasi regresi ridge atas k fold, dan `choose_lambda(X, y, lams)` yang mengembalikan nilai di `lams` dengan MSE CV terendah. `ridge` dan `kfold_indices` sudah disediakan. Standardisasi tidak diperlukan di sini.

~~~checks
cv_mse mengembalikan float yang tidak negatif
merata-ratakan MSE validasi atas fold yang disediakan
lambda yang sangat kecil dan sangat besar sama-sama punya error CV lebih buruk daripada yang terpilih
~~~

<!-- hint: Telusuri `kfold_indices(len(y), k, seed)`, cocokkan pada `X[tr], y[tr]`, beri skor pada `X[va], y[va]`. -->
<!-- /exercise -->

<!-- quiz -->
1. Kamu memilih 50 fitur yang paling berkorelasi dengan memakai seluruh 1000 baris, lalu menjalankan CV 5-fold pada model yang memakai fitur-fitur itu. Apa yang salah?
   - [x] Pemilihan fitur sudah melihat fold validasi, jadi skor CV-nya bias terlalu optimis
   - [ ] Tidak ada, pemilihan fitur bukan pelatihan
   - [ ] 5 fold terlalu sedikit
   > Memilih fitur berarti belajar dari data. Lakukan di dalam setiap fold, hanya pada bagian latih.
2. Datasetmu punya 20 gambar rontgen per pasien. Bagaimana sebaiknya fold dibagi?
   - [ ] Acak per gambar
   - [x] Per pasien, sehingga semua gambar satu pasien jatuh di fold yang sama
   - [ ] Menurut tanggal gambar
   > Gambar dari pasien yang sama saling berkorelasi; pembagian acak membuat model mengenali pasien alih-alih penyakit.
3. Setelah memilih yang terbaik dari 30 pengaturan hyperparameter dengan CV, skor terbaiknya 0.91. Apakah 0.91 perkiraan yang adil untuk kinerja di masa depan?
   - [ ] Ya, cross-validation tidak bias
   - [x] Kemungkinan terlalu optimis, karena itu maksimum dari banyak perkiraan yang bernoise; pastikan dengan test set yang belum disentuh
   - [ ] Terlalu pesimis, karena setiap model melihat lebih sedikit data
   > Memilih yang terbaik dari banyak skor bernoise menguntungkan yang beruntung. Laporkan skor tes terpisah atau pakai nested CV.
4. Mengapa tidak memakai k-fold acak untuk memvalidasi model peramalan penjualan?
   - [ ] Fold acak terlalu lambat
   - [x] Model akan berlatih pada hari-hari mendatang dan memvalidasi pada hari-hari lampau, yang mustahil dalam praktik dan membocorkan informasi
   - [ ] Model peramalan tidak bisa di-cross-validate
   > Pakai pembagian forward-chaining yang selalu memvalidasi pada periode setelah data latih.
<!-- /quiz -->
