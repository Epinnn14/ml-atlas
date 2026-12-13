---
title: k tetangga terdekat
summary: Model yang sama sekali tidak berlatih. Prediksi dari k contoh yang paling mirip, pilih k dengan validasi, dan lihat mengapa jarak hampir kehilangan makna di dimensi tinggi.
---

## Memprediksi seperti tetanggamu

Untuk mengklasifikasi titik baru, cari $k$ contoh latih yang paling dekat dengannya lalu ambil suara mayoritas dari label mereka. Untuk regresi, rata-ratakan target mereka. Tidak ada langkah pelatihan: "model"-nya adalah data yang disimpan. Metode seperti ini disebut pembelajar **berbasis instans** atau **malas** (lazy).

<!-- formula: Regresi k-NN -->
$$\hat y(\mathbf x) = \frac1k\sum_{i\in N_k(\mathbf x)} y_i$$

dengan $N_k(\mathbf x)$ indeks dari $k$ titik latih terdekat, biasanya menurut jarak Euclid (dihitung untuk semua pasangan dengan [rumus yang dijabarkan](#/lesson/numpy-essentials)).

## Memilih k

$k$ mengatur [tarik-ulur bias–varians](#/lesson/bias-variance) secara langsung:

- $k = 1$: prediksinya menyalin satu contoh terdekat. Error latihnya nol dan batasnya bergerigi di sekitar setiap titik bernoise: varians tinggi.
- $k$ besar: prediksi merata-ratakan wilayah yang luas dan menjadi halus, akhirnya hanya kelas mayoritas keseluruhan: bias tinggi.

Pilih $k$ dengan [cross-validation](#/lesson/cross-validation). Untuk dua kelas, $k$ ganjil menghindari suara seri.

<!-- viz: knn -->

## Hal-hal praktis

- **Skalakan fiturnya.** Jarak menjumlahkan selisih kuadrat, jadi fitur yang diukur dalam ribuan mendominasi. [Standarkan](#/lesson/data-preprocessing) dulu.
- **Pembobotan.** Memberi tetangga yang lebih dekat suara lebih besar, misalnya bobot $1/\text{jarak}$, menghaluskan peralihan seiring $k$ membesar.
- **Biaya saat prediksi.** Setiap prediksi membandingkan dengan semua $n$ titik yang disimpan, $O(nd)$. Struktur pohon (k-d tree, ball tree) membantu di dimensi rendah; indeks approximate nearest-neighbour (dipakai di vector database untuk [embedding](#/lesson/word-embeddings) dan retrieval) membantu di dimensi tinggi.

## Kutukan dimensi

Di dimensi tinggi, intuisi tentang jarak runtuh. Sebarkan titik secara seragam di kubus $d$ dimensi: seiring $d$ membesar, tetangga terdekat dan terjauh sebuah titik berakhir pada jarak yang hampir sama.

<!-- formula: Kontras relatif jarak -->
$$\frac{\text{dist}_{\max} - \text{dist}_{\min}}{\text{dist}_{\min}} \;\xrightarrow{\;d\to\infty\;}\; 0$$

Ketika semuanya kira-kira sama jauhnya, "terdekat" hanya membawa sedikit informasi, dan kamu akan butuh data yang bertambah secara eksponensial untuk mengisi ruangnya. Karena itu k-NN bekerja paling baik di sedikit dimensi, atau pada representasi yang dipelajari tempat hal-hal yang mirip memang berdekatan.

<!-- exercise: knn-classify | Classifier k-NN -->
Tulis `knn_predict(X_train, y_train, X_test, k)` yang mengembalikan label bilangan bulat hasil prediksi untuk setiap baris tes dengan suara mayoritas di antara `k` baris latih terdekat (jarak Euclid). Jika seri, pilih label **terkecil** di antara yang suaranya terbanyak (`np.bincount(...).argmax()` melakukan persis itu).

~~~checks
label titik terdekat ketika k = 1
k = 3 mengalahkan suara satu titik dekat dari kelas lain
seri 1-1 memilih label yang lebih kecil
akurat pada dua gumpalan yang terpisah
dengan k = 1, memprediksi training set menghasilkan kembali labelnya
~~~

<!-- hint: Hitung semua jarak kuadrat dari tes ke latih sekaligus, lalu `np.argsort(d2, axis=1)[:, :k]` memberi tetangga setiap baris tes. -->
<!-- /exercise -->

<!-- exercise: curse | Melihat jarak-jarak memusat -->
Tulis `relative_contrast(d, n=500, seed=0)`: ambil `n` titik secara seragam di kubus satuan $[0,1]^d$ dengan `np.random.default_rng(seed).uniform(size=(n, d))`, jadikan titik pertama sebagai query, hitung jarak Euclid-nya ke `n - 1` titik lainnya, lalu kembalikan $(\max - \min)/\min$ sebagai float.

~~~checks
mengikuti resepnya dengan tepat
kontrasnya turun terus seiring dimensi bertambah
di 1000 dimensi, yang terdekat dan terjauh berjarak dalam sekitar 25% satu sama lain
~~~
<!-- /exercise -->

<!-- quiz -->
1. Dengan $k = 1$, berapa akurasi latih k-NN (tanpa titik duplikat)?
   - [x] 100%, karena tetangga terdekat setiap titik adalah dirinya sendiri
   - [ ] Sekitar 50%
   - [ ] Bergantung pada test set
   > Skor latih sempurna itu tidak mengatakan apa pun tentang generalisasi; itu ekstrem varians tinggi.
2. Satu fitur adalah pendapatan dalam rupiah (jutaan) dan fitur lain usia dalam tahun. Apa yang terjadi jika kamu menjalankan k-NN pada nilai mentahnya?
   - [ ] Tidak ada, k-NN tidak terpengaruh skala
   - [x] Jarak didominasi oleh pendapatan, sehingga usia praktis diabaikan
   - [ ] Model berlatih lebih lambat
   > Jarak Euclid menjumlahkan selisih kuadrat; fitur dengan angka sangat besar menenggelamkan yang lain. Standarkan dulu.
3. Apa efek menaikkan $k$?
   - [ ] Menaikkan varians
   - [x] Menghaluskan batas keputusan, menaikkan bias dan menurunkan varians
   - [ ] Tidak berpengaruh pada prediksi
   > Merata-ratakan lebih banyak tetangga mengabaikan noise lokal tetapi juga mengaburkan struktur lokal yang sebenarnya.
4. Mengapa k-NN kesulitan dengan 1000 fitur mentah?
   - [x] Jarak antar titik memusat, sehingga tetangga terdekat hampir tidak lebih dekat daripada yang lain
   - [ ] NumPy tidak bisa menghitung jarak di 1000 dimensi
   - [ ] k harus lebih besar daripada jumlah fitur
   > Inilah kutukan dimensi: "dekat" tidak lagi berarti "mirip" kecuali datanya berada di struktur berdimensi rendah.
<!-- /quiz -->
