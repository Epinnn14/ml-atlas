---
title: Clustering hierarkis dan DBSCAN
summary: Dua alternatif untuk k-means. Clustering aglomeratif membangun pohon penggabungan yang bisa dipotong di tingkat mana pun; DBSCAN menemukan cluster berbentuk apa pun sebagai wilayah padat dan menandai sisanya sebagai noise.
---

## Clustering aglomeratif

Mulai dengan setiap titik sebagai cluster sendiri. Berulang kali gabungkan dua cluster terdekat sampai tersisa satu. Catatan penggabungannya berupa pohon, yaitu **dendrogram**; memotongnya pada suatu ketinggian memberi clustering datar, jadi kamu bisa melihat strukturnya sebelum memilih banyaknya cluster.

"Cluster terdekat" butuh aturan **linkage** untuk jarak antara dua kelompok $A$ dan $B$:

<!-- formula: Aturan linkage -->
$$d_{\text{single}} = \min_{a\in A,\,b\in B} d(a,b), \quad d_{\text{complete}} = \max_{a\in A,\,b\in B} d(a,b), \quad d_{\text{average}} = \frac{1}{|A||B|}\sum_{a,b} d(a,b)$$

- Linkage **single** mengikuti rantai titik-titik yang berdekatan: bisa menemukan cluster yang panjang dan tipis, tetapi satu jembatan titik bisa menggabungkan dua kelompok ("chaining").
- Linkage **complete** lebih suka cluster yang rapat dengan diameter serupa.
- Linkage **average** berada di antaranya. Linkage **Ward** menggabungkan pasangan yang paling sedikit menaikkan nilai tujuan k-means.

Algoritma naifnya butuh matriks jarak penuh $n\times n$, jadi cocok sampai beberapa puluh ribu titik.

## DBSCAN

DBSCAN (density-based spatial clustering of applications with noise) mendefinisikan cluster sebagai wilayah yang padat. Dua parameter: radius $\varepsilon$ dan hitungan `min_samples`.

- **Titik core** punya minimal `min_samples` titik (termasuk dirinya) dalam jarak $\varepsilon$.
- Titik-titik dalam jarak $\varepsilon$ dari titik core **bisa dijangkau secara kepadatan** (density-reachable) darinya. Cluster adalah himpunan maksimal titik yang terhubung melalui titik-titik core.
- **Titik border** berada di cluster tetapi bukan core. Titik yang tidak bisa dijangkau dari titik core mana pun adalah **noise**.

Algoritmanya menumbuhkan cluster dengan breadth-first search dari setiap titik core yang belum dikunjungi. Keunggulannya: tidak perlu memilih banyaknya cluster, bentuk apa pun (cincin, bulan sabit), dan outlier ditandai alih-alih merusak pusat. Kelemahannya: satu $\varepsilon$ untuk seluruh ruang kesulitan ketika cluster punya kepadatan yang sangat berbeda (HDBSCAN mengatasi ini), dan seperti semua metode berbasis jarak, ia menderita di dimensi tinggi.

Patokan untuk $\varepsilon$: gambar jarak setiap titik ke tetangga terdekat ke-`min_samples`-nya, diurutkan; lutut kurva itu adalah radius yang baik.

<!-- viz: dbscan -->

## Mana yang dipakai

| Metode | Bentuk cluster | Banyaknya cluster | Outlier |
|---|---|---|---|
| [k-means](#/lesson/k-means) | bulat, ukuran serupa | kamu pilih $k$ | dipaksa masuk cluster |
| Aglomeratif | bergantung linkage | potong dendrogram | dipaksa masuk cluster |
| DBSCAN | bentuk apa pun, kepadatan serupa | ditemukan otomatis | ditandai noise |
| [Gaussian mixture](#/lesson/gaussian-mixtures) | elips, keanggotaan lunak | kamu pilih $k$ | probabilitas rendah |

<!-- exercise: single-linkage | Clustering single-linkage -->
Tulis `single_linkage(X, n_clusters)` yang dimulai dari cluster beranggota tunggal dan berulang kali menggabungkan dua cluster dengan jarak single-linkage terkecil sampai tersisa `n_clusters`. Kembalikan array label `0..n_clusters-1`, dinomori menurut indeks titik terkecil di setiap cluster. Implementasi sederhana yang menghitung ulang jarak cluster dari matriks jarak titik yang sudah dihitung cukup untuk ukuran tes di sini.

~~~checks
dua kelompok yang terpisah jauh
single linkage mengikuti rantai yang akan dipotong k-means
mengembalikan tepat n_clusters label, dinomori menurut titik pertama
n_clusters = n membiarkan setiap titik sendirian
~~~

<!-- hint: `D[np.ix_(A, B)]` adalah blok jarak antara titik-titik cluster A dan B; minimumnya adalah jarak single-linkage. -->
<!-- hint: Setelah menggabungkan, urutkan cluster menurut anggota terkecilnya (`clusters.sort(key=min)`) sebelum menomorinya. -->
<!-- /exercise -->

<!-- exercise: dbscan | DBSCAN -->
Tulis `dbscan(X, eps, min_samples)` yang mengembalikan label: nomor cluster `0, 1, 2, ...` sesuai urutan cluster ditemukan ketika menelusuri titik menurut indeks, dan `-1` untuk noise. Sebuah titik adalah core jika minimal `min_samples` titik (termasuk dirinya) berada dalam jarak `<= eps`. Kembangkan setiap cluster baru dari titik core dengan breadth-first search, dengan menambahkan semua tetangga titik-titik core.

~~~checks
memisahkan dua cincin konsentris
titik yang terisolasi adalah noise
cluster dinomori sesuai urutan titik pertamanya muncul
titik border bergabung ke cluster tetapi tidak memperluasnya
~~~

<!-- hint: Hanya titik core yang menambahkan tetangganya ke antrean; titik border mendapat label tetapi menghentikan perluasan. -->
<!-- /exercise -->

<!-- quiz -->
1. Metode mana yang bisa menemukan dua cluster bulan sabit yang saling bertautan dan menandai outlier yang tersebar?
   - [ ] k-means
   - [x] DBSCAN
   - [ ] Clustering complete-linkage
   > DBSCAN mengikuti wilayah padat berbentuk apa pun dan menandai titik berkepadatan rendah sebagai noise.
2. Beberapa titik membentuk jembatan di antara dua kelompok yang padat. Linkage mana yang paling mungkin menggabungkan kelompok-kelompok itu lebih awal?
   - [x] Single linkage
   - [ ] Complete linkage
   - [ ] Ward linkage
   > Single linkage memakai pasangan terdekat, jadi rantai titik-titik yang berdekatan menghubungkan kelompok-kelompok itu ("chaining").
3. DBSCAN menemukan satu cluster besar dan banyak noise pada data dengan wilayah padat dan renggang. Apa penyebab yang mungkin?
   - [ ] Terlalu banyak titik
   - [x] Satu radius $\varepsilon$ tidak bisa cocok untuk cluster dengan kepadatan yang sangat berbeda
   - [ ] Datanya perlu diacak
   > Radius yang cocok untuk cluster renggang menggabungkan cluster-cluster padat, dan radius yang cocok untuk yang padat menandai cluster renggang sebagai noise. HDBSCAN menyesuaikan tingkat kepadatannya.
4. Untuk apa dendrogram berguna?
   - [x] Melihat seluruh hierarki penggabungan dan memilih di mana memotongnya
   - [ ] Menghitung pusat cluster
   - [ ] Mempercepat k-means
   > Dendrogram mencatat setiap penggabungan beserta ketinggiannya, jadi banyaknya cluster yang berbeda bisa dibaca dari satu kali jalan.
<!-- /quiz -->
