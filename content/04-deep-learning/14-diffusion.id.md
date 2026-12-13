---
title: Model diffusion
summary: Membangkitkan data dengan belajar membatalkan noise. Proses maju yang menghancurkan gambar langkah demi langkah, bentuk tertutupnya, loss prediksi noise yang sederhana, dan putaran pengambilan sampel mundur DDPM.
---

## Hancurkan, lalu belajar memperbaiki

Ambil sebuah gambar dan tambahkan sedikit noise Gaussian, lalu sedikit lagi, selama $T$ langkah (biasanya 1000), sampai hanya noise yang tersisa. **Proses maju** itu tidak butuh pembelajaran. **Model diffusion** mempelajari kebalikannya: jika diberi gambar bernoise dan nomor langkahnya, prediksi cara membuatnya sedikit kurang bernoise. Memulai dari noise murni dan mengulang langkah mundur sebanyak $T$ kali menghasilkan gambar baru.

## Proses maju

Setiap langkah mencampurkan noise dengan varians kecil $\beta_t$ dari **jadwal noise** yang tetap (misalnya linear dari $10^{-4}$ sampai $0.02$):

<!-- formula: Langkah maju diffusion -->
$$q(\mathbf x_t\mid\mathbf x_{t-1}) = \mathcal N\big(\sqrt{1-\beta_t}\,\mathbf x_{t-1},\ \beta_t I\big)$$

Karena Gaussian bisa dikomposisikan, kita bisa melompat langsung ke langkah mana pun. Dengan $\alpha_t = 1 - \beta_t$ dan hasil kali kumulatif $\bar\alpha_t = \prod_{s=1}^t\alpha_s$:

<!-- formula: Penambahan noise bentuk tertutup -->
$$\mathbf x_t = \sqrt{\bar\alpha_t}\,\mathbf x_0 + \sqrt{1 - \bar\alpha_t}\;\boldsymbol\epsilon, \qquad \boldsymbol\epsilon\sim\mathcal N(\mathbf 0, I)$$

$\bar\alpha_t$ turun dari hampir 1 ke hampir 0: sinyal memudar dan noise mengambil alih, sementara total varians tetap sekitar 1. Rasio $\bar\alpha_t/(1-\bar\alpha_t)$ adalah rasio sinyal terhadap noise di langkah $t$.

<!-- viz: diffusion -->

## Pelatihan: prediksi noise-nya

Sebuah jaringan $\boldsymbol\epsilon_\theta(\mathbf x_t, t)$, biasanya U-Net atau Transformer, diberi input bernoise dan langkahnya, lalu diminta memprediksi noise yang ditambahkan. Pelatihannya luar biasa sederhana:

1. Ambil contoh asli $\mathbf x_0$, langkah acak $t$, dan noise $\boldsymbol\epsilon$.
2. Bangun $\mathbf x_t$ dengan bentuk tertutup.
3. Minimalkan squared error prediksi noise-nya:

<!-- formula: Loss pelatihan diffusion -->
$$\mathcal L = \mathbb E_{\mathbf x_0, t, \boldsymbol\epsilon}\Big[\big\lVert\boldsymbol\epsilon - \boldsymbol\epsilon_\theta\big(\sqrt{\bar\alpha_t}\mathbf x_0 + \sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,\ t\big)\big\rVert^2\Big]$$

Tanpa lawan, tanpa collapse: ini regresi biasa, karena itulah diffusion jauh lebih stabil daripada [GAN](#/lesson/gans). Loss ini adalah bentuk yang disederhanakan dan dibobot ulang dari batas variasional seperti [ELBO pada VAE](#/lesson/autoencoders-vae), dan setara dengan mempelajari **score** $\nabla_{\mathbf x}\log p(\mathbf x_t)$, yaitu arah menuju data yang lebih mungkin.

## Pengambilan sampel

Dengan noise yang diprediksi, perkiraan gambar bersihnya adalah $\hat{\mathbf x}_0 = (\mathbf x_t - \sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon_\theta)/\sqrt{\bar\alpha_t}$. DDPM mengambil satu langkah kecil mundur ke arahnya dan menambahkan sedikit noise baru:

<!-- formula: Langkah mundur DDPM -->
$$\mathbf x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(\mathbf x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\boldsymbol\epsilon_\theta(\mathbf x_t, t)\Big) + \sigma_t\mathbf z, \qquad \mathbf z\sim\mathcal N(\mathbf 0, I)$$

dengan $\sigma_t^2 = \beta_t$ dan tanpa noise di langkah terakhir. Seribu evaluasi jaringan per sampel itu lambat, jadi sampler praktis (DDIM, DPM-Solver) mengambil 20–50 langkah deterministik yang lebih besar, dan distilasi menguranginya menjadi segelintir.

## Pengondisian dan guidance

Untuk membangkitkan dari prompt teks, jaringan juga menerima embedding prompt (melalui [cross-attention](#/lesson/attention)). **Classifier-free guidance** melatih jaringan yang sama dengan dan tanpa kondisi, lalu mendorong sampel lebih jauh ke arah yang disarankan kondisi: $\tilde{\boldsymbol\epsilon} = \boldsymbol\epsilon_\theta(\mathbf x_t, \varnothing) + w\,(\boldsymbol\epsilon_\theta(\mathbf x_t, c) - \boldsymbol\epsilon_\theta(\mathbf x_t, \varnothing))$ dengan $w > 1$, menukar keragaman dengan kesetiaan pada prompt. **Latent diffusion** menjalankan seluruh proses pada kode autoencoder yang dimampatkan alih-alih piksel, membuat pembangkitan beresolusi tinggi terjangkau. Model **flow matching** yang berkerabat dekat mempelajari medan kecepatan yang memindahkan noise ke data di sepanjang jalur yang hampir lurus.

<!-- exercise: schedule | Jadwal noise dan penambahan noise bentuk tertutup -->
Tulis `linear_schedule(T, beta_start=1e-4, beta_end=0.02)` yang mengembalikan `(betas, alphas, alpha_bars)` sebagai array sepanjang `T` (pakai `np.linspace` dan `np.cumprod`), dan `q_sample(x0, t, alpha_bars, eps)` yang mengembalikan $\mathbf x_t$ dengan bentuk tertutup untuk indeks langkah **berbasis 0** `t`.

~~~checks
betas naik secara linear, alpha_bar turun dari ~1 ke ~0
melompat ke langkah t sama dengan menerapkan t+1 langkah tunggal dengan total varians noise yang sama
x_t = sqrt(ab) x0 + sqrt(1 - ab) eps
data bervarians satu tetap bervarians satu di setiap langkah
~~~
<!-- /exercise -->

<!-- exercise: ddpm-step | Satu langkah mundur -->
Tulis `ddpm_step(x_t, t, eps_pred, betas, alphas, alpha_bars, z)` yang mengembalikan $\mathbf x_{t-1}$ dengan rumus DDPM, dengan $\sigma_t = \sqrt{\beta_t}$ dan noise `z`, kecuali di `t == 0` tidak ada noise yang ditambahkan. Tulis juga `predict_x0(x_t, t, eps_pred, alpha_bars)` yang mengembalikan perkiraan bersih $\hat{\mathbf x}_0$.

~~~checks
dengan noise yang sebenarnya, predict_x0 menemukan kembali x0 dengan tepat
cocok dengan update DDPM
tidak ada noise yang ditambahkan di t = 0
dengan prediktor noise sempurna untuk massa titik di 1.5, pengambilan sampel berakhir dekat 1.5
~~~
<!-- /exercise -->

<!-- quiz -->
1. Mengapa pelatihan diffusion bisa memilih langkah acak $t$ untuk setiap contoh tanpa mensimulasikan semua langkah sebelumnya?
   - [x] Proses majunya punya bentuk tertutup: $\mathbf x_t = \sqrt{\bar\alpha_t}\mathbf x_0 + \sqrt{1-\bar\alpha_t}\boldsymbol\epsilon$
   - [ ] Jaringannya mengabaikan $t$
   - [ ] Setiap langkah menambahkan noise yang sama
   > Mengomposisikan langkah-langkah Gaussian menghasilkan Gaussian lain, jadi langkah mana pun bisa diambil sampelnya secara langsung.
2. Apa yang dipelajari jaringan dalam DDPM standar untuk diprediksi?
   - [ ] Label kelas gambar
   - [x] Noise yang ditambahkan untuk menghasilkan $\mathbf x_t$
   - [ ] Apakah input-nya asli atau palsu
   > Loss-nya adalah squared error antara noise sebenarnya dan noise yang diprediksi, regresi biasa.
3. Mengapa model diffusion lebih mudah dilatih daripada GAN?
   - [ ] Parameternya lebih sedikit
   - [x] Pelatihannya satu tujuan regresi tanpa permainan adversarial, jadi tidak ada osilasi atau mode collapse
   - [ ] Tidak butuh data
   > Loss yang stabil dan hanya bisa turun jauh lebih mudah dioptimalkan daripada permainan dua pemain.
4. Apa yang dilakukan bobot classifier-free guidance $w > 1$?
   - [x] Mendorong sampel lebih kuat ke arah kondisi, memperbaiki kesetiaan pada prompt dengan mengorbankan keragaman
   - [ ] Mempercepat pengambilan sampel
   - [ ] Menghilangkan kebutuhan akan jadwal noise
   > Ia mengekstrapolasi dari prediksi tak bersyarat ke prediksi bersyarat.
<!-- /quiz -->
