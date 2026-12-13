---
title: Autoencoder dan VAE
summary: Pelajari kode ringkas dengan merekonstruksi input melalui leher botol, lalu jadikan ruang kodenya sebaran probabilitas yang bisa diambil sampelnya. ELBO, trik reparameterisasi, dan suku KL dalam bentuk tertutup.
---

## Autoencoder

**Autoencoder** punya dua bagian: encoder $\mathbf z = e(\mathbf x)$ yang memampatkan input menjadi kode pendek, dan decoder $\hat{\mathbf x} = g(\mathbf z)$ yang merekonstruksinya. Ia dilatih hanya untuk menghasilkan kembali input-nya:

<!-- formula: Loss autoencoder -->
$$\mathcal L = \frac1n\sum_i\lVert\mathbf x_i - g(e(\mathbf x_i))\rVert^2$$

**Leher botol** (bottleneck, kode yang jauh lebih kecil daripada input) memaksa jaringan mempertahankan struktur terpenting. Autoencoder linear dengan squared error mempelajari subruang yang sama dengan [PCA](#/lesson/pca); encoder dan decoder non-linear mempelajari struktur yang melengkung.

Variannya: autoencoder **denoising** merekonstruksi input bersih dari input yang dirusak, yang memaksa fitur yang kokoh; autoencoder **sparse** memberi penalti pada unit kode yang aktif. Kegunaannya meliputi kompresi, pretraining, dan [deteksi anomali](#/lesson/anomaly-detection): autoencoder yang dilatih pada data normal merekonstruksi anomali dengan buruk.

## Mengapa autoencoder biasa tidak bisa membangkitkan

Untuk membuat gambar baru, kita ingin memilih kode acak lalu mendekodenya. Tetapi tidak ada yang memaksa kode gambar asli mengisi wilayah yang diketahui: kode-kode itu bisa berada di pulau-pulau yang tersebar, dan kode acak di antaranya didekode menjadi sampah.

## Variational autoencoder

**VAE** membuat kodenya probabilistik dan membentuk ruang kodenya. Encoder mengeluarkan sebaran, biasanya Gaussian diagonal $q(\mathbf z\mid\mathbf x) = \mathcal N(\boldsymbol\mu(\mathbf x), \operatorname{diag}\boldsymbol\sigma^2(\mathbf x))$, dan prior $p(\mathbf z) = \mathcal N(\mathbf 0, I)$ menyatakan di mana kode seharusnya berada. Pelatihan memaksimalkan **evidence lower bound** pada $\log p(\mathbf x)$:

<!-- formula: Evidence lower bound (ELBO) -->
$$\log p(\mathbf x) \ge \underbrace{\mathbb E_{q(\mathbf z\mid\mathbf x)}\big[\log p(\mathbf x\mid\mathbf z)\big]}_{\text{rekonstruksi}} - \underbrace{D_{\mathrm{KL}}\big(q(\mathbf z\mid\mathbf x)\,\Vert\,p(\mathbf z)\big)}_{\text{tetap dekat dengan prior}}$$

Suku rekonstruksi menginginkan kode yang informatif; [suku KL](#/lesson/information-theory) menarik setiap sebaran kode ke arah normal standar, sehingga kode-kode saling tumpang tindih dan mengisi ruang dengan mulus. Sesudahnya, mengambil sampel $\mathbf z\sim\mathcal N(0, I)$ lalu mendekodenya menghasilkan data baru.

Untuk dua Gaussian diagonal, suku KL punya bentuk tertutup:

<!-- formula: KL dari Gaussian diagonal ke normal standar -->
$$D_{\mathrm{KL}}\big(\mathcal N(\boldsymbol\mu,\operatorname{diag}\boldsymbol\sigma^2)\,\Vert\,\mathcal N(\mathbf 0, I)\big) = \frac12\sum_j\Big(\mu_j^2 + \sigma_j^2 - \log\sigma_j^2 - 1\Big)$$

Encoder mengeluarkan $\log\sigma^2$ alih-alih $\sigma$, sehingga variansnya selalu positif.

<!-- viz: latent -->

## Trik reparameterisasi

Suku rekonstruksi adalah ekspektasi atas $\mathbf z$ yang acak; kita tidak bisa melakukan backpropagation melalui "ambil sebuah sampel". Tulis ulang sampelnya sebagai fungsi deterministik dari parameter dan noise yang independen:

<!-- formula: Trik reparameterisasi -->
$$\mathbf z = \boldsymbol\mu + \boldsymbol\sigma\odot\boldsymbol\epsilon, \qquad \boldsymbol\epsilon\sim\mathcal N(\mathbf 0, I)$$

Sekarang $\mathbf z$ bergantung secara mulus pada $\boldsymbol\mu$ dan $\boldsymbol\sigma$, dan gradien mengalir melaluinya. Satu sampel per contoh biasanya sudah cukup.

## Tarik-ulur dan keturunannya

Sampel VAE cenderung kabur, sebagian karena likelihood Gaussian merata-ratakan detail-detail yang masuk akal. [GAN](#/lesson/gans) memberi sampel yang lebih tajam tetapi lebih sulit dilatih; [model diffusion](#/lesson/diffusion) kini memberi yang terbaik dari keduanya. VAE tetap penting sebagai tahap kompresi model latent diffusion, yang menjalankan diffusion yang mahal di ruang kode VAE yang kecil alih-alih pada piksel.

<!-- exercise: kl-gauss | Suku KL -->
Tulis `kl_standard_normal(mu, logvar)` untuk array ber-shape `(n, k)` yang mengembalikan divergensi KL dari Gaussian diagonal setiap baris terhadap $\mathcal N(0, I)$, ber-shape `(n,)`, memakai bentuk tertutup dengan $\sigma^2 = e^{\text{logvar}}$.

~~~checks
normal standar sendiri punya KL 0
menggeser rata-rata sebesar m di satu dimensi berbiaya m^2 / 2
KL tidak negatif
sama dengan perkiraan Monte Carlo dari E_q[log q - log p]
~~~
<!-- /exercise -->

<!-- exercise: elbo | Reparameterisasi dan menghitung loss -->
Tulis `reparameterise(mu, logvar, rng)` yang mengembalikan `mu + exp(0.5 * logvar) * eps` dengan `eps = rng.normal(size=mu.shape)`, dan `vae_loss(x, x_logits, mu, logvar)` yang mengembalikan rata-rata atas batch dari (loss rekonstruksi Bernoulli + KL), dengan loss rekonstruksi per contoh berupa binary cross-entropy yang dijumlahkan atas piksel, dihitung secara stabil dari logit sebagai $\sum_j[\log(1 + e^{\ell_j}) - x_j\ell_j]$. Fungsi bantu `kl_standard_normal` sudah disediakan.

~~~checks
z = mu + sigma * eps dengan eps dari rng.normal
sampelnya punya rata-rata dan simpangan baku yang benar
rekonstruksi + KL, dirata-ratakan atas batch
logit yang sangat besar tidak menghasilkan inf atau nan
~~~

<!-- hint: `np.logaddexp(0, l)` menghitung $\log(1 + e^{l})$ tanpa overflow. -->
<!-- /exercise -->

<!-- quiz -->
1. Apa yang memaksa autoencoder biasa mempelajari fitur yang berguna alih-alih menyalin input-nya?
   - [x] Leher botol: kodenya terlalu kecil untuk menyimpan semuanya, jadi hanya struktur utama yang bertahan
   - [ ] Suku KL
   - [ ] Noise acak di decoder
   > Tanpa leher botol atau batasan lain, autoencoder bisa mempelajari fungsi identitas.
2. Apa yang dilakukan suku KL dalam tujuan VAE?
   - [ ] Memperbaiki ketajaman rekonstruksi
   - [x] Menarik setiap sebaran kode ke arah prior, sehingga kode mengisi wilayah yang diketahui dan sampel acak didekode dengan masuk akal
   - [ ] Membuat encoder deterministik
   > Suku itu meregularisasi ruang laten agar mengambil sampel dari $\mathcal N(0, I)$ berhasil.
3. Mengapa trik reparameterisasi dibutuhkan?
   - [ ] Agar pengambilan sampel lebih cepat
   - [x] Pengambilan sampel tidak bisa diturunkan; menulis $\mathbf z = \boldsymbol\mu + \boldsymbol\sigma\odot\boldsymbol\epsilon$ memindahkan keacakan ke $\boldsymbol\epsilon$ sehingga gradien sampai ke $\boldsymbol\mu$ dan $\boldsymbol\sigma$
   - [ ] Untuk menjaga varians tetap positif
   > Noise-nya independen dari parameter, jadi aturan rantai berlaku melalui $\boldsymbol\mu$ dan $\boldsymbol\sigma$.
4. Mengapa encoder VAE biasanya mengeluarkan $\log\sigma^2$ alih-alih $\sigma$?
   - [x] Bilangan real apa pun adalah log-varians yang valid, jadi tidak perlu batasan untuk menjaga varians tetap positif
   - [ ] Membuat suku KL menjadi nol
   - [ ] Log lebih cepat dihitung
   > Output jaringan bisa berupa bilangan real apa pun; memangkatkannya dengan e menjamin varians yang positif.
<!-- /quiz -->
