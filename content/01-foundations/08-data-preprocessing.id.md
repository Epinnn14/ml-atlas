---
title: Menyiapkan data
summary: Menskalakan angka, mengodekan kategori, mengisi celah, dan satu aturan yang mencegah sebagian besar bug diam-diam, yaitu mencocokkan setiap transformasi hanya pada data latih.
---

## Model hanya melihat angka

Tabel nyata mencampur angka dengan skala yang sangat berbeda, kategori teks, dan sel kosong. Sebelum model bisa belajar, setiap kolom harus menjadi angka yang rapi. Langkah-langkah di bawah ini rutin, tetapi masing-masing menyimpan jebakan.

## Menskalakan fitur numerik

Metode berbasis jarak ([k-NN](#/lesson/knn), [k-means](#/lesson/k-means), [SVM](#/lesson/svm)) dan apa pun yang dilatih dengan [gradient descent](#/lesson/gradient-descent) peduli pada skala: fitur bernilai ribuan menenggelamkan fitur yang bernilai antara 0 dan 1. Dua perbaikan yang umum:

<!-- formula: Standardisasi -->
$$z = \frac{x - \mu}{\sigma}$$

<!-- formula: Min-max scaling -->
$$x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$$

Standardisasi memberi rata-rata 0 dan simpangan baku 1 dan menjadi pilihan bawaan. Min-max memeras ke $[0, 1]$ tetapi satu outlier saja bisa menekan semua nilai lain. Pohon dan hutan sama sekali tidak butuh penskalaan: keduanya hanya membandingkan fitur dengan ambang.

<!-- viz: scaling -->

## Aturan emas: cocokkan hanya pada data latih

$\mu$ dan $\sigma$ **dipelajari** dari data, sama seperti bobot model. Hitung keduanya pada training set, lalu terapkan angka yang sama ke validation set, test set, dan data baru di produksi. Jika kamu menstandarkan seluruh dataset sebelum membaginya, informasi tentang test set bocor ke pelatihan, dan skor tesmu menjadi terlalu optimis. Ini disebut **data leakage**, dan merupakan salah satu alasan paling umum model yang tampak hebat gagal dalam praktik ([lebih lanjut di ML di produksi](#/lesson/ml-in-production)).

Jadi setiap transformer punya dua langkah: `fit` (mempelajari angka dari data latih) dan `transform` (menerapkannya ke data apa pun).

## Mengodekan kategori

Kolom seperti `city = {Jakarta, Bandung, Surabaya}` tidak bisa dimasukkan sebagai 0, 1, 2: itu sama dengan mengklaim Surabaya "dua kali" Bandung. **One-hot encoding** memberi setiap kategori kolom 0/1 sendiri:

| city | city=Bandung | city=Jakarta | city=Surabaya |
|---|---|---|---|
| Jakarta | 0 | 1 | 0 |
| Surabaya | 0 | 0 | 1 |

Hal yang perlu diperhatikan:

- Pelajari daftar kategori pada training set. Kategori yang baru muncul belakangan tetap harus ditangani, misalnya sebagai semua nol.
- Untuk model linear dengan intercept, kolom one-hot dari satu fitur selalu berjumlah 1, yang menduplikasi intercept. Buang satu kolom, atau pakai regularisasi.
- Dengan ribuan kategori (id pengguna, id produk) one-hot meledak; pakai statistik target, hashing, atau [embedding](#/lesson/word-embeddings) yang dipelajari sebagai gantinya.

## Nilai kosong

Pilihan, dari yang paling sederhana sampai yang paling hati-hati:

1. Buang baris yang punya nilai kosong: tidak apa-apa jika sedikit dan acak, bias jika tidak.
2. **Imputasi** dengan rata-rata atau median data latih (untuk kategori, nilai yang paling sering).
3. Imputasi dan tambahkan kolom penanda `was_missing`. Kekosongan itu sendiri sering informatif: kolom "pinjaman sebelumnya" yang kosong bisa berarti "tidak ada pinjaman sebelumnya".

Nilai imputasi juga parameter yang dicocokkan, jadi ikut aturan emas.

## Outlier dan kemiringan

Uang, jumlah, dan durasi biasanya miring: sebagian besar nilainya kecil, sedikit yang sangat besar. Transformasi log, $\log(1 + x)$, sering membuat fitur seperti itu jauh lebih mudah bagi model linear dan jaringan saraf. Periksa outlier sebelum menghapusnya; nilai yang "salah" kadang adalah baris terpenting dalam data.

<!-- exercise: scaler | Standard scaler dengan fit dan transform -->
Lengkapi class `StandardScaler` dengan `fit(X)` (simpan `self.mean_` dan `self.std_` per kolom, ganti simpangan nol dengan 1, lalu kembalikan `self`), `transform(X)`, dan `fit_transform(X)`.

~~~checks
fit mengembalikan scaler-nya, jadi pemanggilan bisa dirangkai
data tes diskalakan dengan rata-rata dan simpangan data latih
fit_transform pada data latih memberi rata-rata 0, std 1
kolom konstan tidak menghasilkan nan
menyimpan mean_ dan std_
~~~
<!-- /exercise -->

<!-- exercise: onehot | One-hot encoding dengan kategori yang belum pernah dilihat -->
Tulis class `OneHot` dengan `fit(values)` yang menyimpan kategori unik yang terurut di `self.categories_` (list Python) dan mengembalikan `self`, serta `transform(values)` yang mengembalikan array float `(n, k)` dengan angka 1 di kolom kategori setiap nilai. Nilai yang tidak terlihat saat `fit` mendapat baris berisi nol.

~~~checks
kategorinya adalah nilai unik yang terurut
setiap baris punya satu angka 1 di kolom kategorinya
kategori yang belum pernah dilihat menjadi baris berisi nol
nilai yang dikenal selalu berjumlah tepat satu per baris
~~~

<!-- hint: Dictionary dari kategori ke indeks kolom membuat `transform` menjadi loop sederhana. -->
<!-- /exercise -->

<!-- quiz -->
1. Kamu menstandarkan seluruh dataset, lalu membaginya menjadi training set dan test set. Apa yang salah?
   - [ ] Tidak ada, standardisasi adalah transformasi deterministik
   - [x] Rata-rata dan simpangannya memakai baris tes, jadi informasi tes bocor ke pelatihan
   - [ ] Standardisasi harus selalu dilakukan setelah pelatihan
   > Statistik penskalaan adalah parameter yang dipelajari. Cocokkan hanya pada baris latih dan pakai ulang untuk baris tes.
2. Model mana yang tidak butuh fiturnya diskalakan?
   - [ ] k tetangga terdekat
   - [ ] Regresi logistik yang dilatih dengan gradient descent
   - [x] Decision tree
   > Pohon membelah berdasarkan ambang satu fitur setiap kali, jadi mengubah skala fitur hanya memindahkan ambangnya tanpa mengubah hal lain.
3. Mengapa tidak mengodekan `city` sebagai Jakarta = 0, Bandung = 1, Surabaya = 2 untuk model linear?
   - [x] Model akan memperlakukan kode itu sebagai besaran, seolah Surabaya dua kali Bandung
   - [ ] Bilangan bulat tidak boleh dipakai sebagai fitur
   - [ ] Model akan berlatih terlalu lambat
   > Angka itu memaksakan urutan dan jarak yang tidak ada. Kolom one-hot membuat setiap kota punya bobotnya sendiri.
4. Formulir pinjaman membiarkan "pinjaman sebelumnya" kosong untuk banyak pemohon. Apa pendekatan awal yang masuk akal?
   - [ ] Hapus baris-baris itu
   - [x] Imputasi sebuah nilai dan tambahkan penanda `was_missing`, karena kekosongan itu sendiri bisa membawa informasi
   - [ ] Isi dengan angka acak
   > Menghapus bisa membuat data bias, dan fakta bahwa kolomnya kosong bisa memprediksi target, jadi simpan informasi itu sebagai fitur.
<!-- /quiz -->
