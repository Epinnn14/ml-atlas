---
title: Entropi, cross-entropy, dan KL
summary: Mengukur ketidakpastian dalam bit, mengapa cross-entropy menjadi loss setiap classifier, bagaimana divergensi KL membandingkan sebaran, dan mutual information sebagai pengetahuan bersama.
---

## Kejutan dan entropi

Kejadian dengan probabilitas $p$ membawa $-\log_2 p$ bit **kejutan**: koin adil yang jatuh angka bernilai 1 bit, kejadian 1 banding 1024 bernilai 10 bit. **Entropi** adalah rata-rata kejutan sebuah sebaran, yaitu ketidakpastian sebelum kamu melihat hasilnya:

<!-- formula: Entropi -->
$$H(p) = -\sum_x p(x)\log p(x)$$

Koin adil punya $H = 1$ bit, koin yang selalu jatuh angka punya $H = 0$. Di antara sebaran atas $K$ hasil, sebaran seragam punya entropi tertinggi, $\log K$. Menurut kesepakatan $0 \log 0 = 0$: hasil yang mustahil tidak menambah apa pun. Dengan log natural satuannya adalah **nat**; kode ML hampir selalu memakai log natural.

## Cross-entropy

Misalkan hasil sebenarnya mengikuti $p$ tetapi kamu memakai model $q$ untuk memprediksinya. Rata-rata kejutan yang kamu alami adalah **cross-entropy**:

<!-- formula: Cross-entropy -->
$$H(p, q) = -\sum_x p(x)\log q(x)$$

Nilainya tidak pernah lebih kecil dari $H(p)$, dan sama dengannya hanya jika $q = p$. Untuk classifier dengan label one-hot, $p$ menaruh seluruh massanya pada kelas yang benar $y$, jadi jumlahnya runtuh menjadi $-\log q(y)$: **negative log-likelihood** dari kelas yang benar. Dirata-ratakan atas dataset, inilah **cross-entropy loss** yang dipakai oleh [regresi logistik](#/lesson/logistic-regression), [regresi softmax](#/lesson/softmax-regression), dan hampir setiap classifier jaringan saraf.

Log membuat kesalahan yang yakin sangat mahal: memprediksi kelas yang benar dengan $q = 0.01$ berbiaya $-\ln 0.01 \approx 4.6$ nat, sedangkan $q = 0.5$ hanya $0.69$.

## Divergensi KL

Biaya tambahan karena memakai $q$ alih-alih kebenaran $p$ adalah **divergensi Kullback–Leibler**:

<!-- formula: Divergensi KL -->
$$D_{\mathrm{KL}}(p\,\Vert\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)} = H(p, q) - H(p)$$

Sifat-sifatnya: $D_{\mathrm{KL}} \ge 0$, bernilai 0 tepat ketika $p = q$, dan **tidak simetris**, $D_{\mathrm{KL}}(p\Vert q) \ne D_{\mathrm{KL}}(q\Vert p)$ secara umum. Jika $q(x) = 0$ di tempat $p(x) > 0$, nilainya tak hingga: model menyebut mustahil sesuatu yang ternyata terjadi. Karena $H(p)$ tidak bergantung pada model, meminimalkan cross-entropy dan meminimalkan KL terhadap sebaran data adalah hal yang sama. KL juga muncul di dalam [variational autoencoder](#/lesson/autoencoders-vae) dan dalam fine-tuning model bahasa dengan penalti agar tidak menyimpang dari model aslinya.

<!-- viz: entropy -->

## Mutual information

Seberapa besar mengetahui $Y$ mengurangi ketidakpastian tentang $X$? Itulah **mutual information**:

<!-- formula: Mutual information -->
$$I(X; Y) = \sum_{x,y} p(x,y)\log\frac{p(x,y)}{p(x)\,p(y)} = H(X) - H(X\mid Y)$$

Nilainya adalah divergensi KL antara sebaran bersama dan hasil kali marginal-marginalnya, jadi bernilai 0 tepat ketika $X$ dan $Y$ independen. Berbeda dengan korelasi, mutual information menangkap ketergantungan jenis apa pun, bukan hanya yang linear. [Decision tree](#/lesson/decision-trees) memilih split menurut **information gain**, yaitu mutual information antara split dan label.

<!-- exercise: entropies | Entropi, cross-entropy, dan KL -->
Tulis `entropy(p)`, `cross_entropy(p, q)`, dan `kl(p, q)` untuk array probabilitas 1-D, dalam nat (log natural), yang mengembalikan float. Perlakukan $0\log 0$ sebagai 0: jumlahkan hanya entri dengan `p > 0`.

~~~checks
koin adil punya entropi log 2
hasil yang pasti punya entropi 0 (tidak ada nan dari 0 log 0)
sebaran seragam atas 4 hasil punya entropi log 4
dengan p one-hot, cross-entropy adalah -log q[kelas benar]
KL bernilai 0 untuk sebaran yang sama, positif jika tidak, dan tidak simetris
~~~

<!-- hint: `nz = p > 0` lalu `p[nz] * np.log(q[nz])` melewati suku dengan probabilitas nol. -->
<!-- /exercise -->

<!-- exercise: mutual-info | Mutual information dari tabel -->
Tulis `mutual_information(joint)` dengan `joint` berupa array 2-D berisi probabilitas $p(x, y)$ (baris adalah $x$, kolom adalah $y$, semua entri berjumlah 1). Hitung marginal dengan menjumlahkan baris dan kolom, lalu kembalikan $I(X;Y)$ dalam nat, dengan melewati sel yang $p(x,y) = 0$.

~~~checks
Y yang sama dengan X (satu bit adil) berbagi log 2 nat
variabel independen punya mutual information nol
I(X;Y) tidak negatif dan sama dengan I(Y;X)
I(X;Y) = H(X) + H(Y) - H(X,Y)
~~~

<!-- hint: Dengan `keepdims=True` marginalnya ber-shape `(rows, 1)` dan `(1, cols)`, jadi `px * py` (atau `px @ py`) adalah tabel hasil kalinya. -->
<!-- /exercise -->

<!-- quiz -->
1. Sebuah classifier memberi probabilitas 0.001 pada kelas yang ternyata benar. Kira-kira berapa yang ditambahkan contoh itu ke cross-entropy loss?
   - [ ] 0.001
   - [x] sekitar 6,9 nat
   - [ ] 1
   > Loss-nya $-\ln 0.001 \approx 6.9$. Prediksi yang yakin tetapi salah mendominasi loss, yang mendorong model ke arah probabilitas yang terkalibrasi.
2. Pernyataan mana tentang divergensi KL yang benar?
   - [ ] Itu adalah jarak, jadi $D(p\Vert q) = D(q\Vert p)$
   - [x] Bernilai nol hanya jika kedua sebaran sama dan positif jika tidak
   - [ ] Bisa negatif jika q adalah model yang lebih baik daripada p
   > KL tidak negatif dan nol hanya untuk sebaran yang identik, tetapi tidak simetris, jadi KL adalah divergensi, bukan jarak.
3. Mengapa meminimalkan cross-entropy sama dengan meminimalkan $D_{\mathrm{KL}}(p_{\text{data}}\,\Vert\,q_{\text{model}})$?
   - [x] Keduanya berbeda sebesar entropi data, yang tidak bergantung pada model
   - [ ] Cross-entropy dan KL adalah dua nama untuk rumus yang sama
   - [ ] Hanya untuk klasifikasi biner
   > $H(p, q) = H(p) + D_{\mathrm{KL}}(p\Vert q)$, dan $H(p)$ konstan terhadap parameter model.
4. Dua variabel punya korelasi nol tetapi mutual information 1,2 nat. Apakah itu mungkin?
   - [x] Ya, keduanya bisa saling bergantung secara non-linear, misalnya $Y = X^2$
   - [ ] Tidak, korelasi nol berarti independen
   - [ ] Hanya jika variabelnya diskret
   > Korelasi hanya mengukur ketergantungan linear. Mutual information bernilai nol hanya untuk variabel yang benar-benar independen.
<!-- /quiz -->
