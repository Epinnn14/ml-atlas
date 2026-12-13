---
title: Deteksi anomali
summary: Menemukan contoh yang langka dan aneh: penipuan, mesin yang mulai rusak, sensor yang bermasalah. Robust z-score, densitas Gaussian dan jarak Mahalanobis, isolation forest, dan cara mengevaluasi dengan hampir tanpa label.
---

## Situasinya

Anomali itu langka dan beragam: setiap penipuan tampak berbeda dari yang sebelumnya. Biasanya hanya ada sedikit atau tidak ada anomali berlabel, jadi alih-alih mempelajari "seperti apa penipuan", kita mempelajari **seperti apa yang normal** lalu menandai yang tidak cocok. Setiap metode di bawah menghasilkan **skor anomali**; sebuah ambang mengubahnya menjadi alarm.

## Skor satu variabel dan mengapa harus robust

Aturan klasiknya menandai nilai yang jauh dari rata-rata dalam satuan simpangan baku, $z = (x - \bar x)/s$, dengan $|z| > 3$ sebagai alarm. Tetapi rata-rata dan simpangan baku itu sendiri tertarik oleh outlier yang sedang kamu cari, dan beberapa nilai yang sangat besar bisa saling menyembunyikan (**masking**). Statistik robust memperbaikinya dengan median dan **median absolute deviation**:

<!-- formula: Robust z-score -->
$$z_i = \frac{x_i - \operatorname{median}(x)}{1.4826\cdot\operatorname{MAD}}, \qquad \operatorname{MAD} = \operatorname{median}\big(|x_i - \operatorname{median}(x)|\big)$$

Faktor 1.4826 membuat MAD sama dengan simpangan baku untuk data Gaussian. Setengah data harus rusak sebelum median dan MAD ikut kacau.

## Densitas dan jarak Mahalanobis

Dengan beberapa fitur, cocokkan densitas ke data normal lalu tandai titik berdensitas rendah. Untuk Gaussian multivariat dengan rata-rata $\boldsymbol\mu$ dan kovarians $\Sigma$, densitas rendah setara dengan **jarak Mahalanobis** yang besar:

<!-- formula: Jarak Mahalanobis -->
$$d_M(\mathbf x) = \sqrt{(\mathbf x - \boldsymbol\mu)^\top\Sigma^{-1}(\mathbf x - \boldsymbol\mu)}$$

Jarak ini mengukur dalam satuan sebaran dan korelasi data itu sendiri: sebuah titik bisa biasa saja di setiap fitur secara terpisah tetapi tetap anomali dalam kombinasinya (tinggi **dan** sangat ringan). Untuk data Gaussian, $d_M^2$ mengikuti sebaran $\chi^2$ dengan $d$ derajat kebebasan, yang memberi ambang yang berprinsip. Data normal yang bergerombol butuh densitas [Gaussian mixture](#/lesson/gaussian-mixtures) sebagai gantinya.

<!-- viz: anomalies -->

## Isolation forest

Gagasan yang elegan: anomali **mudah diisolasi**. Bangun pohon acak yang membelah pada fitur acak di nilai acak antara minimum dan maksimumnya, sampai setiap titik sendirian. Titik normal berada di wilayah padat dan butuh banyak split; anomali sudah terpisah setelah beberapa potongan. Rata-rata panjang jalur atas banyak pohon, setelah dinormalkan, menjadi skor anomali. Metode ini cepat, tidak butuh jarak, dan menangani banyak fitur.

Keluarga lain: jarak ke tetangga terdekat ke-$k$, **local outlier factor** (kepadatan dibandingkan dengan kepadatan tetangga), one-class SVM, dan error rekonstruksi dari [autoencoder](#/lesson/autoencoders-vae) yang dilatih pada data normal.

## Mengevaluasi dengan sedikit label

- Jika ada beberapa anomali yang sudah dikonfirmasi, urutkan semua titik menurut skor dan ukur **precision at k** (berapa banyak dari $k$ alarm teratas yang benar) serta luas di bawah [kurva precision–recall](#/lesson/evaluation-metrics). Akurasi tidak berarti pada tingkat dasar 0,1%.
- Tetapkan ambang dari kapasitas penyelidikan: jika analis bisa memeriksa 50 kasus per hari, beri alarm untuk 50 teratas.
- Perilaku normal bergeser (produk baru, musim), jadi cocokkan ulang secara rutin dan pantau tingkat alarmnya ([ML di produksi](#/lesson/ml-in-production)).

<!-- exercise: robust-z | Robust z-score -->
Tulis `robust_z(x)` yang mengembalikan robust z-score setiap nilai, dan `zscore(x)` yang mengembalikan z-score biasa (dengan `np.std`). Jika MAD bernilai 0, pakai 1 sebagai gantinya.

~~~checks
pada data Gaussian yang bersih, robust z-score dan z-score biasa kira-kira sama
20 outlier besar membengkakkan std sehingga z-score biasa melewatkannya; yang robust tidak
cocok dengan rumusnya
kolom yang sebagian besar konstan tidak membagi dengan nol
~~~
<!-- /exercise -->

<!-- exercise: mahalanobis | Skor anomali Mahalanobis -->
Tulis `fit_gaussian(X)` yang mengembalikan `(mu, cov)` dengan `np.cov(X, rowvar=False)`, dan `mahalanobis(X, mu, cov)` yang mengembalikan $d_M$ untuk setiap baris, tanpa membalik `cov` secara eksplisit: selesaikan dengan `np.linalg.solve`.

~~~checks
dengan kovarians identitas, hasilnya jarak Euclid
(2, -2) melanggar korelasinya dan skornya jauh lebih tinggi daripada (2, 2), meskipun keduanya sama jauh secara Euclid
untuk data Gaussian, rata-rata d^2 kira-kira sama dengan banyaknya fitur
fit_gaussian mengembalikan rata-rata dan kovarians sampel
~~~

<!-- hint: Selesaikan `cov @ S = diff.T` untuk semua baris sekaligus; lalu jarak kuadrat setiap baris adalah `sum(diff * S.T, axis=1)`. -->
<!-- /exercise -->

<!-- quiz -->
1. Mengapa memakai median dan MAD alih-alih rata-rata dan simpangan baku untuk menandai outlier?
   - [ ] Lebih cepat dihitung
   - [x] Outlier sendiri membengkakkan rata-rata dan simpangan baku dan bisa saling menyembunyikan; median dan MAD hampir tidak bergeser
   - [ ] Hanya bekerja pada data Gaussian
   > Statistik robust punya breakdown point yang tinggi, jadi segelintir nilai ekstrem tidak bisa merusak acuannya.
2. Seseorang bertinggi 190 cm dan berbobot 50 kg. Setiap nilai sendirian berada dalam rentang normal. Skor mana yang bisa menandainya?
   - [ ] Z-score per fitur
   - [x] Jarak Mahalanobis, yang memperhitungkan korelasi antara tinggi dan berat badan
   - [ ] Tidak keduanya
   > Kombinasinya tidak biasa mengingat bagaimana kedua fitur itu biasanya bergerak bersama.
3. Mengapa isolation forest memberi anomali jalur yang pendek?
   - [x] Split acak memisahkan titik-titik di wilayah renggang hanya setelah beberapa potongan
   - [ ] Anomali hanya punya nilai fitur yang ekstrem
   - [ ] Pohonnya dilatih pada anomali berlabel
   > Titik di wilayah padat butuh banyak split acak untuk dipisahkan dari tetangganya.
4. Anomali adalah 0,05% dari transaksi. Evaluasi mana yang paling berguna?
   - [ ] Akurasi
   - [x] Precision di antara alarm berperingkat teratas, atau average precision
   - [ ] Mean squared error
   > Dengan positif yang sangat sedikit, akurasi mendekati 100% untuk model apa pun. Yang penting adalah berapa banyak kasus yang kamu selidiki benar-benar anomali.
<!-- /quiz -->
