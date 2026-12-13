---
title: Manifold learning, t-SNE, dan UMAP
summary: Ketika data berada di permukaan melengkung, proyeksi linear gagal. MDS klasik dari jarak, gagasan di balik Isomap, dan bagaimana t-SNE dan UMAP membuat peta 2-D yang menjaga tetangga tetap berdekatan.
---

## Hipotesis manifold

Gambar wajah yang menoleh berada di ruang berisi jutaan piksel, tetapi hanya beberapa angka (sudut-sudutnya) yang benar-benar berubah. Data seperti itu berada dekat sebuah **manifold** berdimensi rendah: permukaan yang melengkung di dalam ruang berdimensi tinggi. [PCA](#/lesson/pca) menemukan subruang datar terbaik, yang gagal ketika permukaannya menggulung, seperti lembaran "swiss roll" tempat titik-titik yang berjauhan di sepanjang lembaran justru dekat menurut jarak garis lurus.

<!-- viz: swiss-roll -->

## MDS klasik

**Multidimensional scaling** dimulai dari matriks jarak berpasangan $D$ lalu mencari koordinat yang jaraknya cocok dengannya. Untuk jarak Euclid ada resep yang tepat. Kuadratkan jaraknya, lalu lakukan **pemusatan ganda**:

<!-- formula: Pemusatan ganda di MDS klasik -->
$$B = -\tfrac12\,J D^{(2)} J, \qquad J = I - \tfrac1n\mathbf 1\mathbf 1^\top$$

$B$ adalah matriks hasil kali dalam dari titik-titik yang sudah dipusatkan. $k$ eigenvector teratasnya $\mathbf v_j$ dengan nilai eigen $\lambda_j$ memberi koordinat $\mathbf v_j\sqrt{\lambda_j}$. Dengan jarak input Euclid, MDS klasik memberi hasil yang sama dengan PCA.

**Isomap** membuatnya non-linear: bangun graf tetangga terdekat, ganti setiap jarak dengan jalur terpendek melalui graf (aproksimasi jarak di sepanjang manifold), lalu jalankan MDS klasik pada jarak geodesik itu. Swiss roll-nya terbentang.

## t-SNE

t-SNE dibuat untuk **visualisasi**. Ia mengubah jarak menjadi probabilitas bertetangga di ruang asli, lalu berusaha mereproduksinya dalam 2-D.

Di ruang asli, probabilitas titik $j$ dipilih sebagai tetangga $i$ memakai Gaussian dengan lebar $\sigma_i$ yang disetel per titik:

<!-- formula: Afinitas input t-SNE -->
$$p_{j\mid i} = \frac{\exp(-\lVert\mathbf x_i - \mathbf x_j\rVert^2/2\sigma_i^2)}{\sum_{k\ne i}\exp(-\lVert\mathbf x_i - \mathbf x_k\rVert^2/2\sigma_i^2)}$$

Setiap $\sigma_i$ ditemukan dengan binary search sehingga sebarannya punya **perplexity** yang dipilih, kira-kira banyaknya tetangga efektif (biasanya 5–50):

<!-- formula: Perplexity -->
$$\text{Perp}(P_i) = 2^{H(P_i)}, \qquad H(P_i) = -\sum_j p_{j\mid i}\log_2 p_{j\mid i}$$

Wilayah padat mendapat $\sigma_i$ kecil, wilayah renggang mendapat yang besar. Di peta 2-D, kemiripan memakai kernel Student-t berekor tebal, $q_{ij} \propto (1 + \lVert\mathbf y_i - \mathbf y_j\rVert^2)^{-1}$, dan posisi $\mathbf y_i$ digeser dengan gradient descent untuk meminimalkan [divergensi KL](#/lesson/information-theory) $D_{\mathrm{KL}}(P\Vert Q)$. Ekor yang tebal membuat titik-titik yang cukup jauh bisa bergerak saling menjauh, yang mencegah semuanya berdesakan di tengah.

## UMAP

UMAP mengikuti rencana yang sama (graf tetangga berbobot di ruang asli, tata letak yang dioptimalkan agar cocok dengannya) dengan teori dan loss yang berbeda. UMAP jauh lebih cepat, sanggup menangani jutaan titik, mempertahankan lebih banyak susunan global, dan bisa menanamkan titik baru.

## Membaca peta ini dengan jujur

Plot t-SNE dan UMAP memikat dan mudah dibaca berlebihan:

- **Ukuran cluster tidak berarti apa-apa**: bandwidth per titik menyamakan kepadatan.
- **Jarak antar cluster hampir tidak berarti**, terutama di t-SNE.
- **Hasilnya bergantung pada perplexity (atau `n_neighbors`) dan seed acak.** Coba beberapa.
- **Noise acak bisa memperlihatkan "cluster"** pada perplexity rendah.

Pakai keduanya untuk menjelajah dan melihat kelompok berlabel, bukan sebagai bukti tersendiri. Untuk fitur yang akan dimasukkan ke model lain, lebih baik PCA atau representasi yang dipelajari ([autoencoder](#/lesson/autoencoders-vae)).

<!-- exercise: mds | MDS klasik -->
Tulis `classical_mds(D, k)` yang menerima matriks `(n, n)` berisi jarak Euclid dan mengembalikan koordinat `(n, k)` dengan pemusatan ganda dan $k$ pasangan eigen teratas dari $B$ (pakai `np.linalg.eigh`, yang mengembalikan nilai eigen secara menaik). Potong nilai eigen negatif menjadi 0 sebelum mengambil akar kuadrat.

~~~checks
mengembalikan (n, k)
titik 2-D ditemukan kembali sampai rotasi: jaraknya cocok dengan tepat
koordinatnya sudah dipusatkan
koordinat pertama membawa varians terbesar
~~~

<!-- hint: `J = np.eye(n) - np.ones((n, n)) / n`; lalu `B = -0.5 * J @ (D**2) @ J`. -->
<!-- /exercise -->

<!-- exercise: perplexity | Mengkalibrasi bandwidth t-SNE -->
Tulis `conditional_p(d2_row, beta)` yang mengembalikan sebaran $p_{j\mid i} \propto \exp(-\beta\, d^2_{ij})$ atas jarak kuadrat yang diberikan ke titik-titik **lain** (di sini $\beta = 1/2\sigma^2$; kurangi jarak minimum sebelum memangkatkan e demi stabilitas). Lalu `find_beta(d2_row, perplexity, tol=1e-5)` yang melakukan binary search pada $\beta$ sehingga $2^{H}$ (entropi dalam bit) cocok dengan target dalam batas `tol`, mulai dari interval $[10^{-10}, 10^{10}]$ dan mencari di ruang log (`beta = sqrt(lo * hi)`) paling banyak 200 langkah. Kembalikan `beta`.

~~~checks
conditional_p adalah sebaran probabilitas yang mengutamakan titik dekat
beta yang ditemukan memberi perplexity yang diminta
perplexity yang lebih besar butuh beta yang lebih kecil (Gaussian lebih lebar)
tidak ada nan ketika jaraknya besar
~~~

<!-- hint: Beta yang lebih tinggi berarti kernel lebih sempit dan perplexity lebih rendah. Jika perplexity terlalu tinggi, naikkan `lo` menjadi `beta`; jika tidak, turunkan `hi`. -->
<!-- /exercise -->

<!-- quiz -->
1. Dalam plot t-SNE, cluster A tampak tiga kali lebih besar daripada cluster B. Apa yang bisa kamu simpulkan?
   - [ ] A punya sebaran tiga kali lebih besar di ruang asli
   - [x] Hampir tidak ada: t-SNE menyesuaikan bandwidth per titik, jadi ukuran cluster di peta tidak bermakna
   - [ ] A punya tiga kali lebih banyak titik
   > Bandwidth per titik menyamakan kepadatan lokal, yang menghapus informasi tentang ukuran dan sebaran cluster.
2. Mengapa Isomap memakai jalur terpendek melalui graf tetangga?
   - [x] Untuk mengaproksimasi jarak yang diukur di sepanjang manifold yang melengkung, bukan menembus ruang secara lurus
   - [ ] Agar perhitungannya lebih cepat daripada PCA
   - [ ] Untuk membuang outlier
   > Pada swiss roll, jarak garis lurus antara dua lapisan kecil tetapi jarak di sepanjang lembaran besar.
3. Kira-kira apa yang diatur parameter perplexity di t-SNE?
   - [ ] Banyaknya dimensi output
   - [x] Banyaknya tetangga efektif yang dipertimbangkan setiap titik
   - [ ] Learning rate
   > Perplexity adalah $2^H$ dari sebaran tetangga setiap titik, kira-kira banyaknya tetangga yang dianggapnya dekat.
4. Kamu butuh 10 fitur ringkas untuk classifier berikutnya. Mana pilihan pertama yang lebih baik?
   - [x] PCA, proyeksi linear deterministik yang bisa diterapkan ke data baru
   - [ ] t-SNE dengan 10 dimensi output
   - [ ] Plot UMAP 2-D
   > t-SNE dirancang untuk visualisasi, bersifat stokastik, dan tidak bisa memproyeksikan titik baru secara langsung.
<!-- /quiz -->
