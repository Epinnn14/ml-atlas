---
title: Sistem rekomendasi
summary: Memprediksi apa yang akan disukai pengguna dari apa yang disukai semua orang. Collaborative filtering, faktorisasi matriks yang hanya dilatih pada rating yang diamati, implicit feedback, cold start, dan metrik peringkat seperti NDCG.
---

## Masalahnya

Sebuah toko punya pengguna dan item serta catatan interaksi yang jarang: rating, pembelian, klik, waktu tonton. Sebagian besar pasangan pengguna–item tidak pernah diamati. Sistem rekomendasi mengisi entri yang kosong cukup baik untuk mengurutkan, bagi setiap pengguna, item yang paling mungkin mereka inginkan.

- Metode **berbasis konten** memakai fitur item dan pengguna ("kamu suka thriller, ini thriller lainnya").
- **Collaborative filtering** hanya memakai pola interaksi: pengguna yang dulu sepakat cenderung sepakat lagi. Tidak butuh fitur dan menemukan selera yang tidak pernah diberi nama siapa pun.

## Faktorisasi matriks

Susun rating dalam matriks $R$ (pengguna × item), yang sebagian besar kosong. Modelkan setiap pengguna $u$ dan item $i$ dengan vektor berisi $k$ faktor laten, $\mathbf p_u$ dan $\mathbf q_i$, lalu prediksi rating dengan hasil kali titik keduanya ditambah bias:

<!-- formula: Prediksi faktorisasi matriks -->
$$\hat r_{ui} = \mu + b_u + b_i + \mathbf p_u^\top\mathbf q_i$$

$\mu$ adalah rata-rata global, $b_u$ kecenderungan seorang pengguna memberi rating tinggi atau rendah, $b_i$ popularitas umum sebuah item. Faktor-faktornya dipelajari hanya dari entri yang **diamati**, dengan [regularisasi](#/lesson/regularization) L2 karena setiap pengguna hanya punya sedikit rating:

<!-- formula: Tujuan faktorisasi matriks -->
$$\min_{P, Q, \mathbf b}\ \sum_{(u,i)\in\Omega}\big(r_{ui} - \hat r_{ui}\big)^2 + \lambda\big(\lVert\mathbf p_u\rVert^2 + \lVert\mathbf q_i\rVert^2 + b_u^2 + b_i^2\big)$$

dengan $\Omega$ himpunan pasangan yang diamati. Memperlakukan entri kosong sebagai nol akan mengajari model bahwa setiap item yang belum dilihat tidak disukai. Dua penyelesai standar:

- **SGD**: telusuri rating yang diamati; dengan error $e = r_{ui} - \hat r_{ui}$, perbarui $\mathbf p_u \mathrel{+}= \eta(e\,\mathbf q_i - \lambda\mathbf p_u)$ dan $\mathbf q_i \mathrel{+}= \eta(e\,\mathbf p_u - \lambda\mathbf q_i)$ (memakai $\mathbf p_u$ yang lama), dan serupa untuk bias.
- **Alternating least squares**: dengan $Q$ tetap, setiap $\mathbf p_u$ adalah [regresi ridge](#/lesson/regularization) kecil dengan bentuk tertutup; lakukan bergantian. Mudah diparalelkan.

Faktor yang dipelajari sering sejajar dengan sumbu yang bisa ditafsirkan (komedi lawan drama, populer lawan niche) dan pada dasarnya adalah [embedding](#/lesson/word-embeddings) item.

<!-- viz: matrix-factorization -->

## Implicit feedback

Sebagian besar data nyata bersifat implisit: klik atau pembelian, tidak pernah ketidaksukaan yang eksplisit. Tidak diamati tidak berarti negatif, hanya tidak diketahui. Pendekatannya memberi bobot interaksi yang diamati menurut keyakinan dan mengambil sampel item yang tidak diamati sebagai negatif lemah (seperti negative sampling di word2vec), atau mengoptimalkan loss peringkat seperti BPR yang hanya mensyaratkan item yang dilihat mendapat skor di atas item yang belum dilihat.

## Cold start, popularitas, dan putaran umpan balik

- **Cold start**: pengguna atau item baru belum punya interaksi. Kembali ke fitur konten, popularitas, atau ajukan beberapa pertanyaan saat pendaftaran.
- **Bias popularitas**: model terlalu sering merekomendasikan item yang sudah populer; ekor panjangnya tidak pernah ditampilkan.
- **Putaran umpan balik**: pengguna hanya bisa mengklik apa yang direkomendasikan, jadi model berikutnya dilatih pada pilihan model sebelumnya. Sedikit eksplorasi ([bandit](#/lesson/bandits)) menjaga data tetap informatif.

## Mengevaluasi peringkat

Yang penting adalah urutan beberapa rekomendasi teratas, bukan squared error setiap rating. Metrik yang umum pada interaksi yang disisihkan:

- **Precision@k / recall@k**: berapa banyak dari $k$ teratas yang relevan.
- **NDCG@k**: menghadiahi penempatan item relevan dekat puncak, dengan diskon menurut posisi:

<!-- formula: Discounted cumulative gain -->
$$\text{DCG@}k = \sum_{j=1}^{k}\frac{\text{rel}_j}{\log_2(j + 1)}, \qquad \text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}$$

dengan $\text{rel}_j$ relevansi item di posisi $j$ dan IDCG adalah DCG dari urutan terbaik yang mungkin. Sisihkan menurut waktu (interaksi terakhir setiap pengguna), bukan secara acak, dan validasi secara online dengan A/B test ([inferensi kausal](#/lesson/causal-inference)).

<!-- exercise: mf-sgd | Faktorisasi matriks dengan SGD -->
Tulis `train_mf(ratings, n_users, n_items, k=4, lr=0.02, lam=0.05, epochs=60, seed=0)` dengan `ratings` berupa list `(u, i, r)`. Inisialisasi `rng = np.random.default_rng(seed)`, `P = rng.normal(scale=0.1, size=(n_users, k))`, `Q = rng.normal(scale=0.1, size=(n_items, k))`, bias nol, dan `mu` sebagai rata-rata rating. Setiap epoch, kunjungi rating dalam urutan `rng.permutation(len(ratings))` dan terapkan update SGD di atas (bias: `bu += lr * (e - lam * bu)`, sama untuk `bi`). Kembalikan dict berisi `mu, bu, bi, P, Q`, dan tulis `predict(model, u, i)`.

~~~checks
error latihnya kecil
pada pasangan yang tidak diamati ia mengalahkan prediksi rata-rata global
predict memakai mu + bu + bi + p.q
tanpa epoch belum ada yang dipelajari: bias tetap nol
~~~

<!-- hint: Hitung error-nya sekali, lalu perbarui bias, lalu `P[u]` dan `Q[i]`, memakai salinan `P[u]` yang lama untuk update `Q[i]`. -->
<!-- /exercise -->

<!-- exercise: ndcg | NDCG pada k -->
Tulis `ndcg_at_k(relevances, k)` dengan `relevances` berisi relevansi item yang direkomendasikan sesuai urutan tampilnya (posisi 1 lebih dulu). Hitung DCG@k, bagi dengan DCG@k dari relevansi yang sama setelah diurutkan menurun, dan kembalikan 0.0 jika DCG idealnya 0.

~~~checks
urutan terbaik mendapat skor 1
cocok dengan rumusnya pada contoh kecil
hanya k posisi teratas yang dihitung
tidak ada item relevan memberi 0, bukan error pembagian
item relevan di posisi 1 mengalahkan yang di posisi 3
~~~
<!-- /exercise -->

<!-- quiz -->
1. Mengapa entri kosong tidak diperlakukan sebagai rating nol dalam faktorisasi matriks?
   - [x] Kosong berarti tidak diketahui, bukan tidak disukai; nol akan mengajari model bahwa setiap item yang belum dilihat itu buruk
   - [ ] Nol membuat matriksnya terlalu besar
   - [ ] Hasil kali titik tidak bisa menangani nol
   > Loss-nya hanya dijumlahkan atas pasangan yang diamati.
2. Sebuah item baru belum punya interaksi. Pendekatan mana yang paling membantu?
   - [ ] Collaborative filtering saja
   - [x] Memakai fitur kontennya (kategori, deskripsi) atau menampilkannya ke sebagian pengguna untuk mengumpulkan data
   - [ ] Menambah banyaknya faktor laten
   > Inilah masalah cold start: collaborative filtering tidak punya bahan sampai ada interaksi.
3. Mengapa NDCG lebih disukai daripada RMSE untuk mengevaluasi daftar "10 teratas untukmu"?
   - [ ] RMSE tidak bisa dihitung untuk rekomendasi
   - [x] Yang penting adalah menempatkan item relevan dekat puncak, yang dihadiahi NDCG dan diabaikan RMSE
   - [ ] NDCG lebih murah dihitung
   > Sebuah model bisa punya error rating yang rendah tetapi peringkat teratasnya buruk.
4. Apa itu putaran umpan balik dalam sistem rekomendasi?
   - [ ] Putaran update SGD
   - [x] Data latih berikutnya hanya memuat reaksi terhadap apa yang dipilih model saat ini untuk ditampilkan, memperkuat biasnya sendiri
   - [ ] Pengguna memberi rating item dua kali
   > Tanpa eksplorasi, model tidak pernah belajar tentang item yang tidak pernah ditampilkannya.
<!-- /quiz -->
