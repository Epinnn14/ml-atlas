---
title: Naive Bayes
summary: Classifier generatif yang dibangun dari aturan Bayes dan satu asumsi yang berani. Gaussian naive Bayes untuk angka, multinomial naive Bayes dengan Laplace smoothing untuk teks.
---

## Generatif dan diskriminatif

[Regresi logistik](#/lesson/logistic-regression) memodelkan $P(y\mid\mathbf x)$ secara langsung: modelnya **diskriminatif**. Classifier **generatif** justru memodelkan bagaimana setiap kelas menghasilkan datanya, $p(\mathbf x\mid y)$, bersama frekuensi kelas $P(y)$, lalu mengklasifikasi dengan [aturan Bayes](#/lesson/probability):

<!-- formula: Classifier Bayes -->
$$\hat y = \arg\max_c\; P(y = c)\, p(\mathbf x\mid y = c)$$

Penyebut $p(\mathbf x)$ sama untuk setiap kelas, jadi bisa dibuang.

## Asumsi yang naif

Memodelkan $p(\mathbf x\mid y)$ untuk banyak fitur itu sulit. Naive Bayes mengasumsikan fitur-fiturnya **independen jika kelasnya diketahui**:

<!-- formula: Faktorisasi naive Bayes -->
$$p(\mathbf x\mid y = c) = \prod_{j=1}^{d} p(x_j\mid y = c)$$

Itu jarang benar (dalam email, "gratis" dan "uang" tidak independen), tetapi classifier-nya sering tetap bekerja baik: ia hanya perlu mengurutkan kelas dengan benar, bukan mendapatkan probabilitas yang tepat. Probabilitasnya biasanya terlalu yakin, jadi jangan percaya tanpa [kalibrasi](#/lesson/calibration-uncertainty).

Selalu bekerja dengan log: hasil kali ratusan probabilitas kecil mengalami underflow, jumlah log-nya tidak.

<!-- formula: Naive Bayes di ruang log -->
$$\hat y = \arg\max_c\Big[\log P(y=c) + \sum_j \log p(x_j\mid y=c)\Big]$$

## Gaussian naive Bayes

Untuk fitur numerik, modelkan setiap fitur, di dalam setiap kelas, sebagai Gaussian dengan rata-rata $\mu_{cj}$ dan varians $\sigma^2_{cj}$ sendiri, yang diperkirakan dengan [maximum likelihood](#/lesson/statistics-estimation) dari contoh latih kelas itu. Pelatihannya cukup satu lintasan menghitung rata-rata. Konstanta kecil biasanya ditambahkan ke varians agar fitur yang konstan tidak menyebabkan pembagian dengan nol.

## Multinomial naive Bayes untuk teks

Wakili dokumen dengan jumlah kata $x_j$ (**bag of words**). Untuk kelas $c$, perkirakan seberapa mungkin setiap kata, $\theta_{cj}$, dari jumlah totalnya di dokumen-dokumen kelas itu. Kata yang tidak pernah terlihat di sebuah kelas akan mendapat probabilitas 0 dan memveto kelas itu selamanya, jadi tambahkan pseudo-count $\alpha$ (biasanya 1) ke setiap kata, yaitu **Laplace smoothing**:

<!-- formula: Probabilitas kata dengan Laplace smoothing -->
$$\theta_{cj} = \frac{N_{cj} + \alpha}{\sum_{j'} N_{cj'} + \alpha V}$$

dengan $N_{cj}$ jumlah kata $j$ di kelas $c$ dan $V$ ukuran kosakata. Log-likelihood sebuah dokumen lalu menjadi $\sum_j x_j\log\theta_{cj}$, fungsi linear dari jumlah kata, jadi multinomial naive Bayes adalah classifier linear yang menyamar. Ia berlatih dalam satu lintasan, bekerja dengan dataset yang sangat kecil, dan menjadi baseline yang kuat untuk filter spam dan klasifikasi topik.

<!-- viz: naive-bayes -->

<!-- exercise: gaussian-nb | Gaussian naive Bayes -->
Lengkapi `GaussianNB`. `fit(X, y)` menyimpan, untuk setiap kelas di `self.classes_` (terurut), log prior, rata-rata per fitur, dan varians per fitur (MLE, ditambah `var_eps = 1e-9`). `predict_log_joint(X)` mengembalikan array `(n, C)` berisi $\log P(c) + \sum_j \log\mathcal N(x_j\mid\mu_{cj},\sigma^2_{cj})$. `predict(X)` mengembalikan kelas dengan nilai terbesar.

~~~checks
menyimpan rata-rata, varians, dan log prior per kelas
log joint berukuran (n, C) dan cocok dengan rumusnya untuk satu titik
mengklasifikasi gumpalan-gumpalan dengan baik
bekerja dengan label kelas yang bukan bilangan bulat
~~~

<!-- hint: Beri `X` shape `(n, 1, d)` dan rata-ratanya shape `(C, d)`; broadcasting menghasilkan `(n, C, d)`, dan menjumlahkan atas axis terakhir menghasilkan `(n, C)`. -->
<!-- /exercise -->

<!-- exercise: multinomial-nb | Filter spam dengan multinomial naive Bayes -->
Tulis `fit_mnb(counts, y, alpha=1.0)` untuk matriks jumlah kata per dokumen `counts` (shape `(n, V)`) dan label 0/1, yang mengembalikan `(log_prior, log_theta)` dengan shape `(2,)` dan `(2, V)` memakai Laplace smoothing. Lalu `predict_mnb(counts, log_prior, log_theta)` mengembalikan kelas dengan $\log P(c) + \sum_j x_j\log\theta_{cj}$ yang lebih besar.

~~~checks
log_prior berukuran (2,), log_theta berukuran (2, V)
probabilitas kata setiap kelas berjumlah satu
'meeting' tidak pernah muncul di spam tetapi tetap mendapat probabilitas (0 + 1) / (9 + 5)
mengklasifikasi dokumen baru yang mirip spam dan mirip urusan kerja
dokumen spam dengan satu kata 'meeting' tetap spam
~~~

<!-- hint: `N = np.array([counts[y == 0].sum(0), counts[y == 1].sum(0)])` memberi total kata per kelas. -->
<!-- hint: Prediksinya satu perkalian matriks: `counts @ log_theta.T + log_prior`. -->
<!-- /exercise -->

<!-- quiz -->
1. Apa yang dimaksud "naif" dalam naive Bayes?
   - [x] Mengasumsikan fitur-fitur saling independen jika kelasnya diketahui
   - [ ] Memakai prior seragam atas kelas-kelas
   - [ ] Mengabaikan frekuensi kelas
   > Faktorisasi $p(\mathbf x\mid c) = \prod_j p(x_j\mid c)$ adalah bagian yang naif; aturan Bayes sendiri tepat.
2. Tanpa smoothing, sebuah email tes memuat kata yang tidak pernah terlihat di email spam mana pun saat pelatihan. Apa yang terjadi?
   - [ ] Kata itu diabaikan
   - [x] Likelihood spam menjadi tepat nol, jadi email itu tidak akan pernah diklasifikasi sebagai spam
   - [ ] Modelnya crash
   > Satu faktor nol menghapus seluruh hasil kali. Laplace smoothing memberi setiap kata probabilitas kecil yang bukan nol.
3. Naive Bayes mengeluarkan $P(\text{spam}) = 0.99999$ untuk banyak email. Haruskah kamu memercayai probabilitas ini?
   - [ ] Ya, aturan Bayes membuatnya tepat
   - [x] Tidak tanpa kalibrasi; mengabaikan ketergantungan antar fitur menghitung bukti dua kali dan membuatnya terlalu yakin
   - [ ] Hanya jika datasetnya seimbang
   > Kata-kata yang berkorelasi dihitung sebagai bukti yang independen, mendorong probabilitas ke titik ekstrem bahkan ketika urutannya baik.
4. Mengapa menghitung $\log P(c) + \sum_j \log p(x_j\mid c)$ alih-alih hasil kali probabilitas?
   - [ ] Log memberi classifier yang berbeda dan lebih baik
   - [x] Hasil kali banyak angka kecil mengalami underflow menjadi nol, sedangkan jumlah log tetap bisa direpresentasikan
   - [ ] Log menghilangkan asumsi independensi
   > Argmax-nya tidak berubah karena log adalah fungsi naik.
<!-- /quiz -->
