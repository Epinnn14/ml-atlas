---
title: Gaussian mixture dan EM
summary: Clustering lunak dengan model probabilitas. Setiap cluster adalah Gaussian, setiap titik menjadi anggota setiap cluster dengan probabilitas tertentu, dan algoritma expectation–maximisation mencocokkan semuanya.
---

## Model generatif untuk cluster

**Gaussian mixture model** (GMM) mengasumsikan setiap titik dihasilkan dalam dua langkah: pilih komponen $c$ dengan probabilitas $\pi_c$, lalu ambil titik dari Gaussian komponen itu $\mathcal N(\boldsymbol\mu_c, \Sigma_c)$. Densitas sebuah titik adalah jumlah berbobotnya:

<!-- formula: Densitas Gaussian mixture -->
$$p(\mathbf x) = \sum_{c=1}^{K}\pi_c\,\mathcal N(\mathbf x\mid\boldsymbol\mu_c,\Sigma_c), \qquad \sum_c\pi_c = 1$$

Dibanding [k-means](#/lesson/k-means), cluster bisa berbentuk elips dan berukuran berbeda, dan keanggotaannya **lunak**: titik di antara dua cluster bisa 60% milik yang satu dan 40% milik yang lain. Bahkan, k-means adalah batas dari GMM dengan kovarians bulat yang sama yang menyusut ke nol.

## Responsibility

Dengan parameter yang diketahui, [aturan Bayes](#/lesson/probability) memberi tahu seberapa mungkin setiap komponen menghasilkan titik $i$. Inilah **responsibility**-nya:

<!-- formula: Responsibility -->
$$r_{ic} = \frac{\pi_c\,\mathcal N(\mathbf x_i\mid\boldsymbol\mu_c,\Sigma_c)}{\sum_{c'}\pi_{c'}\,\mathcal N(\mathbf x_i\mid\boldsymbol\mu_{c'},\Sigma_{c'})}$$

Hitung di ruang log dengan [log-sum-exp](#/lesson/probability): densitas di banyak dimensi sangat kecil.

## Algoritma EM

Memaksimalkan log-likelihood $\sum_i\log p(\mathbf x_i)$ secara langsung itu canggung karena ada jumlah di dalam log. **Expectation–maximisation** bergantian menjalankan dua langkah mudah:

- **E-step**: dengan parameter saat ini, hitung responsibility $r_{ic}$.
- **M-step**: perkirakan ulang parameternya sebagai versi berbobot responsibility dari rumus [MLE](#/lesson/statistics-estimation) biasa, dengan $N_c = \sum_i r_{ic}$:

<!-- formula: M-step EM untuk Gaussian mixture -->
$$\pi_c = \frac{N_c}{n}, \qquad \boldsymbol\mu_c = \frac{1}{N_c}\sum_i r_{ic}\,\mathbf x_i, \qquad \Sigma_c = \frac{1}{N_c}\sum_i r_{ic}\,(\mathbf x_i - \boldsymbol\mu_c)(\mathbf x_i - \boldsymbol\mu_c)^\top$$

Setiap iterasi EM tidak pernah menurunkan log-likelihood, jadi ia konvergen, tetapi ke maksimum lokal: jalankan dari beberapa titik awal (sering diinisialisasi dengan k-means). Waspadai komponen yang runtuh ke satu titik, ketika variansnya menuju nol dan likelihood-nya menuju tak hingga; menambahkan konstanta kecil ke diagonal kovarians mencegahnya.

EM adalah resep umum untuk model dengan variabel tersembunyi. Hidden Markov model, topic model, dan pelatihan [variational autoencoder](#/lesson/autoencoders-vae) semuanya memakai gagasan yang sama.

<!-- viz: gmm-1d -->

## Memilih K

Log-likelihood terus naik seiring $K$. Beri penalti pada kompleksitas dengan **Bayesian information criterion**:

<!-- formula: Bayesian information criterion -->
$$\text{BIC} = -2\log L + p\log n$$

dengan $p$ banyaknya parameter bebas. Pilih $K$ dengan BIC terendah. GMM juga memberi densitas, jadi titik dengan $p(\mathbf x)$ yang sangat rendah secara alami adalah [anomali](#/lesson/anomaly-detection).

<!-- exercise: em-1d | EM untuk mixture satu dimensi -->
Tulis `em_gmm_1d(x, K, means, n_iter=100)` untuk data 1-D. Inisialisasi `pi = 1/K` untuk setiap komponen, rata-rata dari list yang diberikan, dan setiap varians dengan `x.var()`. Setiap iterasi: E-step (responsibility, dihitung di ruang log), M-step (perbarui `pi`, `mu`, `var`; tambahkan `1e-6` ke setiap varians). Kembalikan `(pi, mu, var)` sebagai array, ditambah fungsi bantu `log_likelihood(x, pi, mu, var)` yang mengembalikan $\sum_i\log p(x_i)$.

~~~checks
menemukan bobot 0.3/0.7, rata-rata -2/3, dan varians 0.25/1
log_likelihood cocok dengan perhitungan langsung
iterasi EM yang lebih banyak tidak pernah menurunkan log-likelihood
bobot campuran membentuk sebaran
~~~

<!-- hint: Bangun matriks `(n, K)` berisi `log pi_c + log N(x_i | mu_c, var_c)`, normalkan setiap baris dengan log-sum-exp, lalu pangkatkan e untuk mendapat responsibility. -->
<!-- hint: Dengan `Nc = R.sum(0)`, rata-rata barunya `(R * x[:, None]).sum(0) / Nc`. -->
<!-- /exercise -->

<!-- exercise: resp-bic | Responsibility dan BIC -->
Tulis `responsibilities(x, pi, mu, var)` untuk data 1-D yang mengembalikan matriks `(n, K)` berisi $r_{ic}$, dihitung di ruang log sehingga titik yang jauh dari setiap komponen tidak menghasilkan `nan`. Lalu tulis `bic_1d(log_lik, K, n)` untuk mixture 1-D, yang punya $p = 3K - 1$ parameter bebas ($K$ rata-rata, $K$ varians, $K - 1$ bobot).

~~~checks
responsibility setiap titik berjumlah satu
titik di tengah-tengah dua komponen yang sama dibagi 50/50
sama dengan prior kali densitas, dinormalkan
titik yang jauh dari kedua komponen tetap mendapat responsibility yang valid
BIC = -2 log L + (3K - 1) log n
~~~

<!-- hint: Kurangi nilai log maksimum setiap baris sebelum memangkatkan e, lalu normalkan barisnya. -->
<!-- /exercise -->

<!-- quiz -->
1. Sebuah titik tepat di tengah-tengah dua komponen identik yang bobotnya sama. Berapa responsibility-nya?
   - [ ] 1 untuk satu komponen, 0 untuk yang lain
   - [x] 0.5 dan 0.5
   - [ ] Tidak bisa dihitung
   > Kedua komponen menjelaskan titik itu sama baiknya dan punya prior yang sama, jadi aturan Bayes membaginya rata.
2. Mengapa EM butuh beberapa kali mulai ulang secara acak?
   - [ ] Setiap iterasi bisa menurunkan likelihood
   - [x] EM konvergen ke maksimum lokal yang bergantung pada parameter awal
   - [ ] E-step-nya acak
   > EM dijamin tidak menurunkan likelihood, tetapi tidak dijamin menemukan maksimum global.
3. Selama EM, likelihood tiba-tiba menjadi sangat besar dan satu varians hampir nol. Apa yang terjadi?
   - [x] Sebuah komponen runtuh ke satu titik; tambahkan nilai kecil ke varians
   - [ ] Model menemukan cluster yang sebenarnya
   - [ ] Learning rate-nya terlalu tinggi
   > Gaussian yang berpusat pada satu titik dengan varians menuju nol punya densitas tak terbatas di titik itu, artefak yang dicegah oleh batas bawah varians.
4. Bagaimana hubungan GMM dengan k-means?
   - [ ] Tidak berhubungan
   - [x] k-means seperti GMM dengan kovarians bulat yang sama dan penetapan keras
   - [ ] GMM adalah k-means dengan $k = 1$
   > Mengecilkan varians bulat yang sama ke nol mengubah responsibility lunak menjadi penetapan keras ke pusat terdekat.
<!-- /quiz -->
