---
title: Peramalan deret waktu
summary: Data yang urutannya penting. Tren dan musim, autokorelasi, model autoregresif, baseline naif yang harus dikalahkan setiap ramalan, backtesting tanpa mengintip masa depan, dan ramalan kuantil.
---

## Apa yang membuat deret waktu berbeda

Pengamatan $y_1, y_2, \dots$ datang berurutan dan bergantung pada masa lalunya. Asumsi biasa tentang contoh yang independen tidak berlaku, begitu pula fold [cross-validation](#/lesson/cross-validation) acak: model tidak boleh dilatih pada masa depan dari periode yang dievaluasi.

Struktur yang umum:

- **Tren**: pertumbuhan atau penurunan jangka panjang.
- **Musim**: pola yang berulang dengan periode tetap: jam dalam sehari, hari dalam seminggu, bulan, atau hari libur yang berpindah setiap tahun.
- **Autokorelasi**: hari ini mirip dengan kemarin.
- **Noise dan guncangan**: kejadian sekali saja, gangguan layanan, promosi.

## Autokorelasi

**Autokorelasi** pada lag $k$ adalah korelasi antara deret dan dirinya sendiri yang digeser $k$ langkah:

<!-- formula: Fungsi autokorelasi -->
$$\rho_k = \frac{\sum_{t=k+1}^{n}(y_t - \bar y)(y_{t-k} - \bar y)}{\sum_{t=1}^{n}(y_t - \bar y)^2}$$

Grafik $\rho_k$ terhadap $k$ memperlihatkan ingatan deret, dan puncak di kelipatan periode musim (lag 7 untuk data harian dengan pola mingguan). Deret yang sifat statistiknya tidak berubah dari waktu ke waktu disebut **stasioner**; differencing ($y_t - y_{t-1}$, atau $y_t - y_{t-7}$ untuk musim mingguan) sering membuat deret lebih mendekati stasioner.

<!-- viz: seasonal -->

## Model autoregresif

Model **AR(p)** memprediksi nilai berikutnya sebagai kombinasi linear dari $p$ nilai terakhir:

<!-- formula: Model autoregresif AR(p) -->
$$y_t = c + \phi_1y_{t-1} + \phi_2y_{t-2} + \dots + \phi_py_{t-p} + \varepsilon_t$$

Ini hanyalah [regresi linear](#/lesson/linear-regression) pada salinan deret yang digeser, dicocokkan dengan least squares. Untuk meramal beberapa langkah ke depan, masukkan setiap prediksi kembali sebagai input (peramalan **rekursif**), yang membuat error menumpuk. ARIMA menambahkan differencing dan suku moving-average; exponential smoothing (ETS) memodelkan level, tren, dan musim secara eksplisit.

Praktik modern sering memperlakukan peramalan sebagai [boosting](#/lesson/boosting) tabular pada fitur lag, fitur kalender (hari dalam seminggu, hari libur, hari gajian), dan input masa depan yang sudah diketahui (promosi yang direncanakan), atau memakai model dalam yang dilatih pada banyak deret terkait sekaligus.

## Baseline dulu

Dua ramalan tidak berbiaya apa pun dan ternyata sulit dikalahkan:

- **Naif**: besok sama dengan hari ini, $\hat y_{t+h} = y_t$.
- **Naif musiman**: hari yang sama minggu lalu, $\hat y_{t+h} = y_{t+h-m}$ untuk panjang musim $m$.

**Mean absolute scaled error** membandingkan sebuah ramalan dengan error naif musiman dalam sampel, jadi tidak bersatuan dan bisa dibandingkan antar deret:

<!-- formula: Mean absolute scaled error -->
$$\text{MASE} = \frac{\frac1H\sum_{h=1}^H|y_{T+h} - \hat y_{T+h}|}{\frac{1}{n-m}\sum_{t=m+1}^{n}|y_t - y_{t-m}|}$$

Di bawah 1 berarti mengalahkan aturan naif musiman; di atas 1 berarti kalah darinya.

## Backtesting

Evaluasi seperti kamu akan meramal: pilih titik potong, latih pada semua sebelum titik itu, ramal horizon berikutnya, catat error-nya, geser titik potong maju lalu ulangi (evaluasi **rolling-origin**). Rata-ratakan atas banyak titik potong, dan sengaja masukkan periode yang tidak biasa (hari libur).

## Ketidakpastian ramalan: kuantil

Keputusan seperti berapa banyak stok yang dibeli butuh lebih dari satu angka: butuh "berapa level atas 90% dari permintaan?". **Ramalan kuantil** untuk level $\tau$ dilatih dengan **pinball loss**, yang mengenakan biaya tidak simetris untuk prediksi yang terlalu rendah dan terlalu tinggi:

<!-- formula: Pinball loss (kuantil) -->
$$L_\tau(y, \hat q) = \begin{cases}\tau\,(y - \hat q) & \text{jika } y \ge \hat q\\ (1-\tau)\,(\hat q - y) & \text{jika } y < \hat q\end{cases}$$

Peminimalnya adalah kuantil-$\tau$ dari sebarannya. Dengan $\tau = 0.5$ nilainya setengah error mutlak, memberi median. Sekumpulan kuantil (10%, 50%, 90%) membentuk interval prediksi yang **cakupan** (coverage)-nya seharusnya sesuai dengan level nominalnya.

<!-- exercise: ar | Mencocokkan dan meramal dengan model AR(p) -->
Tulis `fit_ar(y, p)` yang mengembalikan `(c, phi)` dengan least squares, dengan baris $t$ dari matriks desain berisi 1 dan $y_{t-1}, \dots, y_{t-p}$ (dalam urutan itu) untuk $t = p, \dots, n-1$. Lalu `forecast_ar(y, c, phi, h)` mengembalikan `h` nilai berikutnya secara rekursif, dengan memasukkan prediksi kembali.

~~~checks
menemukan kembali c = 1, phi = (0.6, -0.3)
phi[0] mengalikan nilai yang paling baru
ramalannya dimasukkan kembali
ramalan AR yang stasioner konvergen ke c / (1 - sum(phi))
~~~

<!-- hint: Untuk lag `k`, kolomnya `y[p - k : n - k]`, sejajar dengan target `y[p:]`. -->
<!-- /exercise -->

<!-- exercise: pinball-mase | Pinball loss dan MASE -->
Tulis `pinball(y, q, tau)` yang mengembalikan rata-rata pinball loss, dan `mase(y_train, y_test, y_pred, m)` yang mengembalikan MASE dengan panjang musim `m`.

~~~checks
prediksi terlalu rendah berbiaya tau per satuan, terlalu tinggi 1 - tau
tau = 0.5 memberi setengah mean absolute error
konstanta yang meminimalkan pinball loss pada tau adalah kuantil-tau
ramalan yang sama baiknya dengan naif musiman dalam sampel mendapat skor 1
~~~

<!-- hint: `np.maximum(tau * d, (tau - 1) * d)` dengan `d = y - q` menangani kedua kasus sekaligus. -->
<!-- /exercise -->

<!-- quiz -->
1. Mengapa k-fold cross-validation acak salah untuk mengevaluasi model peramalan penjualan?
   - [x] Fold-nya akan membuat model berlatih pada hari-hari setelah hari yang diujinya, yang mustahil saat dipakai
   - [ ] Deret waktu punya terlalu sedikit titik
   - [ ] Model peramalan tidak bisa dilatih ulang
   > Pakai backtest rolling-origin yang selalu menguji pada periode setelah data latih.
2. Penjualan harian punya pola mingguan yang kuat. Apa baseline pertama yang paling masuk akal?
   - [ ] Rata-rata keseluruhan
   - [x] Naif musiman: nilai pada hari yang sama minggu lalu
   - [ ] Nilai kemarin
   > Naif musiman menangkap siklus mingguan tanpa biaya; model apa pun harus mengalahkannya.
3. MASE sebuah model bernilai 1.4. Apa artinya?
   - [ ] 40% lebih baik daripada baseline
   - [x] Error-nya 40% lebih besar daripada error naif musiman dalam sampel
   - [ ] 1,4 kali lebih akurat daripada sempurna
   > MASE di atas 1 berarti aturan musiman yang sederhana lebih baik.
4. Untuk memutuskan berapa stok yang disimpan agar kehabisan hanya 1 dari 10 kali, ramalan mana yang kamu butuhkan?
   - [ ] Rata-rata
   - [ ] Median
   - [x] Kuantil 90% dari permintaan
   > Stok di kuantil 90% mencukupi permintaan sembilan dari sepuluh kali; latih dengan pinball loss pada $\tau = 0.9$.
<!-- /quiz -->
