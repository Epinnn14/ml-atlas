---
title: Proyek mini: filter spam yang bisa dipercaya
summary: Level 2 dirangkai menjadi satu. Ubah pesan menjadi jumlah kata, latih classifier naive Bayes, lalu ukur dengan precision dan recall hasil cross-validation alih-alih satu pembagian yang kebetulan beruntung.
---

## Tugasnya

Sebuah forum komunitas kebanjiran spam. Para moderator punya beberapa ratus pesan yang diberi label spam (1) atau bukan (0) dan menginginkan filter. Menyembunyikan pesan asli secara keliru lebih mengganggu orang daripada meloloskan satu pesan spam, jadi mereka peduli pada **precision** sama besarnya dengan akurasi.

Kamu akan membangun seluruh pipeline dengan NumPy:

1. **Fitur**: ubah setiap pesan menjadi jumlah kata atas kosakata yang tetap.
2. **Model**: multinomial naive Bayes, dilatih dengan menghitung, memakai Laplace smoothing.
3. **Evaluasi**: k-fold cross-validation dengan precision, recall, dan F1, supaya skornya tidak bergantung pada satu pembagian.

Langkah berikutnya dimulai dari versi langkah sebelumnya yang sudah berfungsi.

<!-- exercise: bow | Langkah 1: bag of words -->
Tulis `bag_of_words(texts, vocab)` yang mengembalikan matriks bilangan bulat ber-shape `(len(texts), len(vocab))`, dengan entri `[i, j]` menghitung seberapa sering kata `vocab[j]` muncul di `texts[i]`. Pecah sebuah pesan menjadi kata dengan `re.findall(r"[a-z']+", text.lower())`; kata yang tidak ada di kosakata diabaikan.

~~~checks
menghitung setiap kata kosakata, mengabaikan huruf besar dan tanda baca
satu baris per pesan, satu kolom per kata, bilangan bulat
kata di luar kosakata diabaikan
~~~

<!-- hint: Bangun dictionary dari kata ke kolom sekali saja: `{w: j for j, w in enumerate(vocab)}`. -->
<!-- /exercise -->

## Naive Bayes

Untuk setiap kelas $c$, naive Bayes memperkirakan seberapa mungkin setiap kata muncul dalam pesan kelas itu, dengan $\alpha$ ditambahkan ke setiap hitungan agar kata yang tidak pernah terlihat tidak mendapat probabilitas 0:

<!-- formula: Multinomial naive Bayes dengan Laplace smoothing -->
$$\log P(c \mid \mathbf x) = \log \pi_c + \sum_j x_j \log \theta_{cj} + \text{konst}, \qquad \theta_{cj} = \frac{N_{cj} + \alpha}{\sum_k N_{ck} + \alpha V}$$

dengan $N_{cj}$ seberapa sering kata $j$ muncul di semua pesan latih kelas $c$, $V$ ukuran kosakata, dan $\pi_c$ porsi pesan di kelas $c$. Bekerja dengan log mengubah hasil kali banyak angka kecil menjadi jumlah yang tidak mengalami underflow.

<!-- exercise: nb | Langkah 2: latih dan prediksi -->
Tulis `train_nb(X, y, alpha=1.0)` yang mengembalikan `(log_prior, log_theta)` dengan shape `(2,)` dan `(2, V)` untuk kelas 0 dan 1, serta `predict_nb(X, log_prior, log_theta)` yang mengembalikan kelas dengan skor log lebih tinggi untuk setiap baris (0 jika seri).

~~~checks
prior adalah porsi setiap kelas
probabilitas kata memakai hitungan ditambah alpha, dan berjumlah 1 per kelas
kata yang tidak pernah terlihat di sebuah kelas tetap punya probabilitas di atas 0
memprediksi kelas dengan skor lebih tinggi
~~~

<!-- hint: `X[y == c].sum(axis=0)` memberi hitungan kata kelas `c`; tambahkan `alpha` sebelum menormalkan setiap baris. -->
<!-- hint: Skor semua baris sekaligus adalah `X @ log_theta.T + log_prior`, ber-shape `(n, 2)`. -->
<!-- /exercise -->

## Skor yang jujur

Satu pembagian latih/tes bisa kebetulan beruntung atau sial. **k-fold cross-validation** membagi data menjadi k bagian, melatih pada k − 1 bagian dan menguji pada satu yang tersisa, sebanyak k kali, sehingga setiap pesan diuji tepat sekali. Untuk spam, akurasi menyembunyikan apa yang penting, jadi laporkan

<!-- formula: Precision, recall, dan F1 -->
$$\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}, \qquad F_1 = \frac{2PR}{P + R}$$

dengan spam sebagai kelas positif.

<!-- exercise: cv | Langkah 3: precision dan recall hasil cross-validation -->
Tulis `cross_validate(X, y, k=5, seed=0)`:

1. `order = np.random.default_rng(seed).permutation(len(y))`; bagi menjadi `k` fold dengan `np.array_split(order, k)`.
2. Untuk setiap fold, latih pada fold-fold lain dan prediksi fold itu.
3. Kumpulkan semua prediksi (setiap pesan diprediksi sekali) lalu kembalikan dictionary berisi `"precision"`, `"recall"`, dan `"f1"` yang dihitung atas semuanya. Jika tidak ada prediksi positif, precision bernilai 0; jika precision dan recall sama-sama 0, F1 bernilai 0.

~~~checks
precision, recall, dan F1 atas k fold cocok dengan implementasi acuan
bekerja untuk k berapa pun
pada data ini filternya jelas lebih baik daripada kebetulan
tidak ada prediksi positif memberi precision 0 dan F1 0, bukan error pembagian
~~~

<!-- hint: Di dalam loop, `train = np.setdiff1d(order, fold)` memberi indeks fold-fold lainnya. -->
<!-- hint: Isi satu array `pred` sambil berjalan (`pred[fold] = ...`) lalu hitung TP, FP, dan FN sekali di akhir. -->
<!-- /exercise -->

## Yang sudah kamu bangun

Fitur, model, dan evaluasi yang bisa kamu pertanggungjawabkan: setiap pesan dinilai oleh model yang belum pernah melihatnya, dan skornya menyebut kesalahan yang dipedulikan para moderator. Mengganti naive Bayes dengan regresi logistik atau random forest hanya mengubah langkah 2.

<!-- quiz -->
1. Mengapa menambahkan α ke setiap hitungan kata?
   - [x] Kata yang tidak pernah terlihat di spam saat pelatihan akan membuat P(spam) tepat 0 untuk pesan apa pun yang memuatnya
   - [ ] Membuat pelatihan lebih cepat
   - [ ] Membuang kata-kata umum
   > Satu nol dalam hasil kali menghapus semua bukti lain; smoothing menjaga setiap probabilitas di atas 0.
2. Filternya terlalu sering menyembunyikan pesan asli. Angka mana yang memperlihatkan hal itu?
   - [ ] Recall
   - [x] Precision
   - [ ] Banyaknya fold
   > Pesan asli yang ditandai spam adalah false positive, dan precision turun seiring false positive bertambah.
3. Mengapa melakukan cross-validation alih-alih memakai satu pembagian 80/20?
   - [x] Setiap pesan diuji sekali, jadi skornya jauh kurang bergantung pada pesan mana yang kebetulan masuk test set
   - [ ] Melatih model yang lebih baik
   - [ ] Wajib untuk naive Bayes
   > Modelnya sama; perkiraan seberapa baik ia bekerja yang lebih bisa diandalkan.
<!-- /quiz -->
