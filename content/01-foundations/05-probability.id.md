---
title: Probabilitas
summary: Variabel acak, sebaran, ekspektasi dan varians, probabilitas bersyarat dan aturan Bayes, serta trik log-sum-exp yang mencegah probabilitas mengalami underflow.
---

## Variabel acak dan sebaran

**Variabel acak** adalah besaran yang nilainya tidak pasti: penjualan besok, apakah sebuah email spam. **Sebaran** (distribusi)-nya menyatakan seberapa mungkin setiap nilai.

- Variabel diskret punya **fungsi massa probabilitas** $p(x) = P(X = x)$, dengan $\sum_x p(x) = 1$.
- Variabel kontinu punya **densitas** $p(x)$; probabilitas berupa luas, $P(a \le X \le b) = \int_a^b p(x)\,dx$, dan $\int p(x)\,dx = 1$. Densitas bisa lebih besar dari 1; hanya luas yang merupakan probabilitas.

Sebaran yang akan kamu temui di hampir setiap pelajaran:

| Sebaran | Nilai | Parameter | Dipakai untuk |
|---|---|---|---|
| Bernoulli | 0 atau 1 | $p$ | satu hasil ya/tidak, [regresi logistik](#/lesson/logistic-regression) |
| Kategorikal | salah satu dari $K$ kelas | $p_1..p_K$ | klasifikasi, [softmax](#/lesson/softmax-regression) |
| Binomial | $0..n$ | $n, p$ | banyaknya keberhasilan |
| Poisson | $0, 1, 2, \dots$ | laju $\lambda$ | jumlah kejadian per jendela waktu |
| Gaussian (normal) | bilangan real | $\mu, \sigma^2$ | noise, pengukuran, hampir semuanya |

<!-- formula: Densitas Gaussian -->
$$\mathcal N(x \mid \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

## Ekspektasi dan varians

**Ekspektasi** adalah nilai rata-rata yang diberi bobot probabilitas; **varians** adalah ekspektasi jarak kuadrat darinya:

<!-- formula: Ekspektasi dan varians -->
$$\mathbb E[X] = \sum_x x\,p(x), \qquad \operatorname{Var}[X] = \mathbb E\big[(X - \mathbb E[X])^2\big] = \mathbb E[X^2] - \mathbb E[X]^2$$

Ekspektasi bersifat linear: $\mathbb E[aX + bY] = a\,\mathbb E[X] + b\,\mathbb E[Y]$ selalu berlaku. Varians bisa dijumlahkan, $\operatorname{Var}[X + Y] = \operatorname{Var}[X] + \operatorname{Var}[Y]$, hanya jika $X$ dan $Y$ independen (lebih tepatnya, tidak berkorelasi).

## Bersama, marginal, dan bersyarat

Untuk dua variabel, $p(x, y)$ adalah sebaran bersama (joint). Menjumlahkan habis salah satu variabel menghasilkan **marginal**, $p(x) = \sum_y p(x, y)$. Sebaran **bersyarat** adalah sebaran bersama yang dibatasi pada satu nilai yang diketahui lalu dinormalkan ulang:

<!-- formula: Probabilitas bersyarat dan aturan perkalian -->
$$p(y \mid x) = \frac{p(x, y)}{p(x)}, \qquad p(x, y) = p(y\mid x)\,p(x)$$

$X$ dan $Y$ **independen** jika $p(x, y) = p(x)\,p(y)$: mengetahui yang satu tidak memberi tahu apa pun tentang yang lain.

## Aturan Bayes

Menulis aturan perkalian dari dua arah lalu membaginya menghasilkan aturan Bayes, yang mengubah "seberapa mungkin bukti ini jika hipotesisnya benar" menjadi "seberapa mungkin hipotesisnya jika bukti ini ada":

<!-- formula: Aturan Bayes -->
$$p(h \mid e) = \frac{p(e \mid h)\, p(h)}{p(e)} = \frac{p(e \mid h)\, p(h)}{\sum_{h'} p(e \mid h')\, p(h')}$$

$p(h)$ adalah **prior**, $p(e\mid h)$ adalah **likelihood**, $p(h\mid e)$ adalah **posterior**. Kejutan klasiknya: tes yang 99% akurat untuk penyakit yang diderita 1 dari 1000 orang tetap memberi sebagian besar alarm palsu, karena jumlah orang sehat jauh melebihi orang sakit.

<!-- viz: bayes-grid -->

## Bekerja di ruang log

Probabilitas barisan yang panjang adalah hasil kali banyak angka di bawah 1, yang mengalami underflow menjadi tepat 0 di floating point. Karena itu model bekerja dengan **log probabilitas**, yang dijumlahkan alih-alih dikalikan. Satu operasi yang canggung adalah menjumlahkan probabilitas yang disimpan sebagai log, $\log\sum_i e^{a_i}$. Menghitung $e^{a_i}$ secara langsung bisa overflow atau underflow, jadi kurangi dulu nilai maksimumnya:

<!-- formula: Log-sum-exp -->
$$\log\sum_i e^{a_i} = m + \log\sum_i e^{a_i - m}, \qquad m = \max_i a_i$$

Sekarang suku terbesarnya $e^0 = 1$, tidak ada yang overflow, dan minimal satu suku tidak hilang. Kamu akan melihat ini di dalam [softmax](#/lesson/softmax-regression), [model mixture](#/lesson/gaussian-mixtures), dan model bahasa.

<!-- exercise: bayes | Tes medis dan aturan Bayes -->
Tulis `posterior(prior, sensitivity, specificity)` yang mengembalikan $P(\text{sakit} \mid \text{tes positif})$.

- `prior` adalah $P(\text{sakit})$
- `sensitivity` adalah $P(\text{positif} \mid \text{sakit})$
- `specificity` adalah $P(\text{negatif} \mid \text{sehat})$, jadi orang sehat mendapat hasil positif dengan probabilitas `1 - specificity`

~~~checks
tes 99% akurat untuk penyakit 1 dari 1000 memberi posterior sekitar 9%
tes yang sempurna memberi kepastian
tes yang positif untuk semua orang tidak mengubah prior
posterior-nya adalah probabilitas
~~~

<!-- hint: Penyebutnya adalah total probabilitas hasil tes positif, dari orang sakit dan orang sehat bersama-sama. -->
<!-- /exercise -->

<!-- exercise: logsumexp | Log-sum-exp yang stabil -->
Tulis `logsumexp(a)` untuk array 1-D yang menghitung $\log\sum_i e^{a_i}$ tanpa overflow, dan `log_gaussian(x, mu, sigma2)` yang mengembalikan **log** dari densitas Gaussian, per elemen untuk array `x`.

~~~checks
sama dengan rumus langsung ketika tidak ada yang overflow
tidak overflow untuk input besar
tidak underflow menjadi -inf untuk input yang sangat negatif
log densitas N(0, 1) di 0 adalah -0.5 log(2 pi), dan bekerja pada array
~~~

<!-- hint: Kurangi `m = np.max(a)` sebelum memangkatkan e, lalu tambahkan kembali di luar log. -->
<!-- hint: Ambil log dari rumus densitas dengan tangan: eksponensialnya hilang. -->
<!-- /exercise -->

<!-- quiz -->
1. Sebuah fungsi densitas bernilai 2,5 di suatu titik. Apakah ada yang salah?
   - [ ] Ya, probabilitas tidak bisa melebihi 1
   - [x] Tidak, densitas boleh melebihi 1; hanya luas di bawahnya yang harus sama dengan 1
   - [ ] Hanya jika variabelnya diskret
   > Gaussian yang sempit dengan $\sigma$ kecil punya puncak tinggi di atas 1. Probabilitas didapat dengan mengintegralkan densitas pada suatu interval.
2. Dalam aturan Bayes, apa itu prior?
   - [x] Keyakinanmu tentang hipotesis sebelum melihat bukti
   - [ ] Probabilitas bukti jika hipotesisnya benar
   - [ ] Konstanta normalisasi $p(e)$
   > Prior $p(h)$ diperbarui oleh likelihood $p(e\mid h)$ menjadi posterior $p(h\mid e)$.
3. $X$ dan $Y$ independen dengan varians 4 dan 9. Berapa $\operatorname{Var}[X - Y]$?
   - [ ] 5
   - [ ] -5
   - [x] 13
   > $\operatorname{Var}[X - Y] = \operatorname{Var}[X] + (-1)^2\operatorname{Var}[Y] = 4 + 9$. Varians variabel independen tetap dijumlahkan bahkan ketika variabelnya dikurangkan.
4. Mengapa model biasanya memaksimalkan log-likelihood, bukan likelihood?
   - [ ] Log-likelihood punya maksimum yang berbeda
   - [x] Hasil kali banyak probabilitas kecil mengalami underflow, sedangkan jumlah log-nya stabil dan lebih mudah diturunkan
   - [ ] Logaritma membuat model lebih akurat
   > Logaritma adalah fungsi naik, jadi titik maksimumnya sama, dan hasil kali menjadi jumlah.
<!-- /quiz -->
