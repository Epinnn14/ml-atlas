---
title: Clustering k-means
summary: Kelompokkan titik di sekitar k pusat dengan bergantian menjalankan dua langkah mudah. Mengapa selalu konvergen, mengapa bisa konvergen dengan buruk, bagaimana k-means++ memulainya dengan baik, dan cara memilih k.
---

## Clustering

Tanpa label, kita tetap bisa bertanya contoh mana yang saling cocok: segmen pelanggan, kelompok dokumen yang mirip, warna dalam sebuah gambar. **k-means** menggambarkan data dengan $k$ pusat (centroid) $\boldsymbol\mu_1, \dots, \boldsymbol\mu_k$ dan memasukkan setiap titik ke pusat terdekatnya. Ia mencari pusat-pusat yang membuat titik sedekat mungkin dengan pusatnya:

<!-- formula: Tujuan k-means (inertia) -->
$$J = \sum_{i=1}^n \min_{c}\ \lVert\mathbf x_i - \boldsymbol\mu_c\rVert^2$$

## Algoritma Lloyd

Mulai dengan $k$ pusat, lalu ulangi sampai tidak ada yang berubah:

1. **Tetapkan**: masukkan setiap titik ke cluster pusat terdekatnya.
2. **Perbarui**: pindahkan setiap pusat ke rata-rata titik yang ditetapkan kepadanya.

<!-- formula: Update k-means -->
$$\boldsymbol\mu_c = \frac{1}{|C_c|}\sum_{i\in C_c}\mathbf x_i$$

Setiap langkah hanya bisa menurunkan $J$: langkah penetapan memilih pusat terdekat untuk setiap titik, dan rata-rata adalah titik yang meminimalkan jumlah jarak kuadrat ke sebuah kelompok. Karena banyaknya cara menetapkan titik itu berhingga, algoritma berhenti setelah sejumlah langkah yang berhingga. Tetapi ia berhenti di minimum **lokal**, yang bergantung pada pusat awal.

<!-- viz: kmeans -->

## k-means++

Awal yang buruk (dua pusat di satu cluster sungguhan, tidak ada di cluster lain) memberi hasil buruk. **k-means++** menyebarkan pusat awal:

1. Pilih pusat pertama secara acak seragam dari data.
2. Pilih setiap pusat berikutnya dari data dengan probabilitas sebanding dengan $D(\mathbf x)^2$, jarak kuadrat ke pusat terdekat yang sudah dipilih.

Titik yang jauh kemungkinan besar terpilih, jadi pusat-pusat awal mencakup seluruh data. Library juga menjalankan k-means beberapa kali dari awal yang berbeda dan menyimpan hasil dengan $J$ terendah.

## Memilih k

$J$ selalu turun seiring $k$ membesar (dengan $k = n$ nilainya 0), jadi $J$ tidak bisa memilih $k$ sendiri. Pendekatan yang umum:

- **Siku (elbow)**: gambar $J$ terhadap $k$ dan cari tekukan setelah itu menambah cluster hanya sedikit membantu.
- **Skor silhouette**: untuk setiap titik, bandingkan rata-rata jarak ke cluster-nya sendiri ($a$) dengan rata-rata jarak ke cluster lain terdekat ($b$): $s = (b - a)/\max(a, b)$. Rata-rata $s$ mendekati 1 berarti cluster yang rapat dan terpisah.
- Kegunaannya: jika cluster dipakai untuk keputusan bisnis dengan lima tim pelanggan, $k = 5$ bisa jadi memang jawabannya.

## Batasan

k-means mengasumsikan cluster yang kira-kira bulat dan berukuran serupa, karena hanya memakai jarak ke pusat. Ia gagal pada cluster yang memanjang atau berbentuk cincin dan tertarik ke sana kemari oleh outlier. Skalakan fitur dulu. Untuk bentuk lain lihat [clustering hierarkis dan DBSCAN](#/lesson/hierarchical-dbscan); untuk cluster lunak berbentuk elips lihat [Gaussian mixture](#/lesson/gaussian-mixtures).

<!-- exercise: lloyd | Algoritma Lloyd -->
Tulis `kmeans(X, init_centres, max_iter=100)` yang menjalankan algoritma Lloyd dari pusat awal yang diberikan dan mengembalikan `(centres, labels)`. Berhenti lebih awal ketika label berhenti berubah. Jika sebuah cluster menjadi kosong, biarkan pusatnya di tempat. Jarak yang sama dimenangkan indeks pusat yang lebih kecil (`np.argmin` melakukan itu).

~~~checks
menemukan kembali pusat tiga gumpalan
setiap titik ditetapkan ke pusat akhir terdekatnya
setiap pusat adalah rata-rata titik-titiknya
iterasi yang lebih banyak tidak pernah memberi nilai tujuan yang lebih buruk
array pusat awal tidak diubah
~~~

<!-- hint: `((X[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)` memberi matriks `(n, k)` berisi jarak kuadrat. -->
<!-- /exercise -->

<!-- exercise: kmeanspp | Inisialisasi k-means++ -->
Tulis `kmeans_pp(X, k, seed=0)`. Dengan `rng = np.random.default_rng(seed)`, pilih pusat pertama sebagai `X[rng.integers(len(X))]`. Lalu, untuk setiap pusat berikutnya, hitung `D2`, jarak kuadrat setiap titik ke pusat terpilih terdekatnya, dan pilih indeks `rng.choice(len(X), p=D2 / D2.sum())`. Kembalikan array `(k, d)`.

~~~checks
mengembalikan k pusat yang diambil dari data
dengan gumpalan yang berjauhan, 4 pusat mendarat di 4 gumpalan berbeda (sebagian besar seed)
mengikuti resep pengambilan sampelnya dengan tepat
~~~

<!-- hint: `D2` adalah minimum atas pusat-pusat terpilih dari jarak kuadrat: hitung matriks `(n, c)` lalu ambil `.min(axis=1)`. -->
<!-- /exercise -->

<!-- quiz -->
1. Mengapa algoritma Lloyd selalu berhenti?
   - [x] Setiap langkah tidak bisa menaikkan nilai tujuan dan banyaknya penetapan yang mungkin berhingga
   - [ ] Ia berjalan sejumlah iterasi yang tetap
   - [ ] Pusat-pusatnya selalu bergerak ke optimum global
   > Nilai tujuan yang turun ketat tidak bisa kembali ke penetapan yang sama, dan banyaknya penetapan berhingga.
2. Inertia terus turun ketika kamu menaikkan k dari 2 ke 20. Apakah itu berarti k = 20 yang terbaik?
   - [ ] Ya, inertia yang lebih rendah selalu lebih baik
   - [x] Tidak, inertia selalu turun dengan lebih banyak cluster; pakai siku, silhouette, atau tujuan penggunaannya
   - [ ] Hanya jika cluster-clusternya berukuran sama
   > Dengan $k = n$ inertia-nya nol dan clustering-nya tidak berguna.
3. Datamu membentuk dua cincin konsentris. Apa yang akan dilakukan k-means dengan k = 2?
   - [ ] Memisahkan cincin dalam dan cincin luar
   - [x] Memotong kedua cincin menjadi dua dengan batas lurus
   - [ ] Gagal konvergen
   > Batas k-means adalah garis lurus di antara pusat; cluster berbentuk cincin butuh metode berbasis kepadatan atau keterhubungan.
4. Apa gunanya k-means++?
   - [ ] Membuat setiap iterasi lebih cepat
   - [x] Memulai dengan pusat yang tersebar baik, sehingga minimum lokal yang buruk jauh lebih kecil kemungkinannya
   - [ ] Memilih k secara otomatis
   > Memilih titik yang jauh sebagai pusat berikutnya mencakup semua cluster dengan probabilitas tinggi.
<!-- /quiz -->
