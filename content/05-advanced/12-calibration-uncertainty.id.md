---
title: Kalibrasi dan ketidakpastian
summary: Ketika model berkata 80%, apakah ia benar 80% dari waktu? Reliability diagram dan expected calibration error, memperbaiki rasa terlalu yakin dengan temperature scaling, dua jenis ketidakpastian, dan jaminan conformal prediction yang bebas sebaran.
---

## Probabilitas yang terkalibrasi

Sebuah classifier **terkalibrasi** jika, di antara semua kasus ketika ia memprediksi probabilitas 0.8, sekitar 80% positif. Metrik peringkat seperti [AUC](#/lesson/evaluation-metrics) mengabaikan hal ini, tetapi setiap keputusan yang menimbang probabilitas terhadap biaya (setujui pinjaman jika risiko gagal bayar di bawah 5%, panggil dokter jika risiko sepsis di atas 30%) bergantung padanya.

Jaringan saraf modern sering **terlalu yakin**: dilatih untuk menurunkan cross-entropy, ia mendorong probabilitas ke 0 dan 1. [Naive Bayes](#/lesson/naive-bayes) juga terkenal terlalu yakin; regresi logistik yang diregularisasi dengan baik biasanya hampir terkalibrasi.

## Reliability diagram dan ECE

Kelompokkan prediksi ke dalam bin menurut tingkat keyakinan (0–0.1, 0.1–0.2, …). Di setiap bin, bandingkan rata-rata keyakinan dengan akurasi sebenarnya. **Reliability diagram** menggambar yang satu terhadap yang lain; model yang terkalibrasi berada di diagonal. **Expected calibration error** meringkas selisih-selisihnya, diberi bobot menurut berapa banyak prediksi yang jatuh di setiap bin:

<!-- formula: Expected calibration error -->
$$\text{ECE} = \sum_{b=1}^{B}\frac{|B_b|}{n}\,\big|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\big|$$

Untuk model banyak kelas, keyakinan adalah probabilitas prediksi teratas dan akurasi adalah apakah kelas teratas itu benar. ECE bergantung pada pembagian bin, jadi bandingkan model dengan bin yang sama. **Brier score**, mean squared error dari probabilitas, mengukur kalibrasi dan ketajaman sekaligus.

## Temperature scaling

Perbaikan efektif yang paling sederhana: bagi semua logit dengan satu skalar $T > 0$ sebelum softmax, dengan $T$ dipilih untuk meminimalkan negative log-likelihood pada set kalibrasi yang **disisihkan**:

<!-- formula: Temperature scaling -->
$$\hat p = \operatorname{softmax}(\mathbf z / T)$$

$T > 1$ melunakkan prediksi yang terlalu yakin. Karena membagi dengan konstanta positif tidak pernah mengubah logit mana yang terbesar, akurasinya tidak tersentuh; hanya keyakinannya yang bergeser. Platt scaling (regresi logistik pada skor) dan regresi isotonik (fungsi tangga monoton) adalah alternatif klasik untuk skor biner.

<!-- viz: reliability -->

## Dua jenis ketidakpastian

- **Aleatorik**: noise yang melekat pada data, seperti dua foto rontgen yang tampak identik dengan diagnosis berbeda. Data tambahan tidak menguranginya.
- **Epistemik**: ketidaktahuan model, tinggi jauh dari data latih. Data tambahan menguranginya.

[Regresi Bayesian](#/lesson/bayesian-regression) dan [Gaussian process](#/lesson/gaussian-processes) memisahkan keduanya dalam bentuk tertutup. Untuk jaringan saraf, **deep ensemble** (latih beberapa jaringan dari titik awal acak yang berbeda dan lihat ketidaksepakatan mereka) adalah metode praktis yang paling bisa diandalkan; MC dropout adalah aproksimasi yang lebih murah. Waspadai **pergeseran sebaran**: pada data yang tidak mirip training set, bahkan model yang terkalibrasi bisa salah dengan yakin.

## Conformal prediction

Conformal prediction membungkus model apa pun dan mengubah output-nya menjadi himpunan atau interval prediksi dengan cakupan yang dijamin, tanpa asumsi tentang sebaran selain exchangeability (data kalibrasi dan tes berasal dari sumber yang sama). **Split conformal** untuk regresi:

1. Cocokkan model pada data latih.
2. Pada set kalibrasi terpisah berukuran $n$, hitung skor $s_i = |y_i - \hat f(\mathbf x_i)|$.
3. Ambil $\hat q$, skor terkecil ke-$\lceil(n+1)(1-\alpha)\rceil$.
4. Untuk input baru, prediksi interval $[\hat f(\mathbf x) - \hat q,\ \hat f(\mathbf x) + \hat q]$.

<!-- formula: Jaminan cakupan conformal -->
$$P\big(y_{\text{baru}} \in \hat C(\mathbf x_{\text{baru}})\big) \ge 1 - \alpha$$

Jaminan ini berlaku untuk model apa pun, baik atau buruk; model yang lebih baik hanya memberi interval yang lebih sempit. Untuk klasifikasi, himpunannya memuat setiap kelas yang skornya melewati ambang, jadi input yang tidak pasti mendapat himpunan yang lebih besar.

<!-- exercise: ece | Expected calibration error -->
Tulis `ece(confidence, correct, n_bins=10)` untuk array keyakinan kelas teratas di $[0, 1]$ dan kebenaran 0/1. Pakai bin berlebar sama: keyakinan $c$ masuk ke bin `min(int(c * n_bins), n_bins - 1)`. Lewati bin yang kosong.

~~~checks
keyakinan 0.75 dengan 3 dari 4 benar memberi ECE 0
selalu yakin 0.9 tetapi benar setengah dari waktu memberi ECE 0.4
bin diberi bobot menurut porsi prediksinya
keyakinan tepat 1.0 jatuh di bin terakhir
label yang diambil dengan probabilitas yang dinyatakan memberi ECE kecil
~~~
<!-- /exercise -->

<!-- exercise: conformal | Interval split conformal -->
Tulis `conformal_quantile(residuals, alpha)` yang mengembalikan residual mutlak terkecil ke-$\lceil(n+1)(1-\alpha)\rceil$ (atau `np.inf` jika peringkat itu melebihi $n$), dan `conformal_interval(pred, q)` yang mengembalikan `(pred - q, pred + q)`.

~~~checks
dengan 9 residual dan alpha = 0.2, yang terkecil ke-8 yang dipakai
memakai residual mutlak
data kalibrasi yang terlalu sedikit untuk levelnya memberi interval tak hingga
model yang sengaja dibuat buruk tetap mendapat cakupan sekitar 90% pada data baru
~~~

<!-- hint: Urutkan residual mutlaknya; peringkatnya `ceil((n + 1) * (1 - alpha))`, berbasis 1. -->
<!-- /exercise -->

<!-- quiz -->
1. Prediksi sebuah model dengan keyakinan sekitar 0.9 hanya benar 70% dari waktu. Apa yang salah, dan apa perbaikan yang murah?
   - [x] Terlalu yakin; cocokkan temperature $T > 1$ pada data yang disisihkan
   - [ ] Kurang yakin; tetapkan $T < 1$
   - [ ] Akurasinya terlalu rendah; latih ulang dari nol
   > Temperature scaling melunakkan probabilitas tanpa mengubah kelas mana yang diprediksi.
2. Mengapa temperature scaling tidak mengubah akurasi?
   - [ ] Diterapkan setelah prediksi dibuat
   - [x] Membagi semua logit dengan bilangan positif yang sama mempertahankan urutannya, jadi kelas teratas tidak berubah
   - [ ] Hanya mengubah loss latih
   > Hanya bentuk sebaran probabilitasnya yang berubah, bukan argmax-nya.
3. Ketidakpastian mana yang akan berkurang dengan data latih tambahan di dekat titik query?
   - [ ] Aleatorik
   - [x] Epistemik
   - [ ] Tidak keduanya
   > Ketidakpastian epistemik adalah kurangnya pengetahuan; aleatorik adalah noise dalam data itu sendiri.
4. Apa yang dijamin oleh split conformal prediction?
   - [ ] Interval sempit untuk model apa pun
   - [x] Cakupan minimal $1-\alpha$ pada data baru dari sebaran yang sama, apa pun modelnya
   - [ ] Bahwa modelnya terkalibrasi
   > Jaminannya berasal dari peringkat skor yang exchangeable; model yang lebih baik hanya membuat intervalnya lebih rapat.
<!-- /quiz -->
