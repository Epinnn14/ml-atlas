---
title: Generative adversarial network
summary: Dua jaringan dalam sebuah permainan: generator yang memalsukan sampel dan diskriminator yang mengenali pemalsuan. Tujuan minimax, diskriminator optimal, loss non-saturating yang dipakai dalam praktik, dan mengapa pelatihan GAN terkenal tidak stabil.
---

## Pemalsu dan detektif

**Generator** $G$ mengubah noise acak $\mathbf z\sim p(\mathbf z)$ menjadi sampel $G(\mathbf z)$, misalnya gambar. **Diskriminator** $D$ mengeluarkan probabilitas bahwa input-nya asli, bukan hasil pembangkitan. Keduanya dilatih saling melawan: $D$ untuk membedakan yang asli dari yang palsu, $G$ untuk mengecoh $D$. Keduanya tidak butuh likelihood: generator hanya belajar dari gradien diskriminator.

## Permainan minimax

<!-- formula: Tujuan GAN -->
$$\min_G\max_D\; V(D, G) = \mathbb E_{\mathbf x\sim p_{\text{data}}}\big[\log D(\mathbf x)\big] + \mathbb E_{\mathbf z\sim p(\mathbf z)}\big[\log\big(1 - D(G(\mathbf z))\big)\big]$$

Bagi diskriminator, ini hanyalah binary cross-entropy dengan label 1 untuk yang asli dan 0 untuk yang palsu. Pelatihannya bergantian: beberapa langkah gradient ascent pada $V$ untuk $D$, lalu satu langkah descent untuk $G$.

## Diskriminator optimal

Untuk generator tetap dengan densitas sampel $p_g$, memaksimalkan $V$ titik demi titik menghasilkan

<!-- formula: Diskriminator optimal -->
$$D^*(\mathbf x) = \frac{p_{\text{data}}(\mathbf x)}{p_{\text{data}}(\mathbf x) + p_g(\mathbf x)}$$

Memasukkannya kembali memperlihatkan bahwa generator lalu meminimalkan **divergensi Jensen–Shannon** antara data dan sebarannya sendiri:

<!-- formula: Divergensi Jensen–Shannon -->
$$\operatorname{JSD}(p\,\Vert\,q) = \tfrac12 D_{\mathrm{KL}}(p\,\Vert\,m) + \tfrac12 D_{\mathrm{KL}}(q\,\Vert\,m), \qquad m = \tfrac12(p + q)$$

dengan $V(D^*, G) = -\log 4 + 2\,\operatorname{JSD}(p_{\text{data}}\Vert p_g)$. Optimum globalnya adalah $p_g = p_{\text{data}}$, tempat $D^* = \tfrac12$ di mana-mana: detektifnya hanya bisa menebak.

<!-- viz: gan-1d -->

## Loss non-saturating

Di awal pelatihan generator masih buruk, $D(G(\mathbf z)) \approx 0$, dan $\log(1 - D(G(\mathbf z)))$ hampir datar di sana: generator hampir tidak mendapat gradien. Dalam praktik generator justru **memaksimalkan** $\log D(G(\mathbf z))$, titik tetap yang sama dengan gradien yang kuat ketika ia kalah:

<!-- formula: Loss generator non-saturating -->
$$\mathcal L_G = -\,\mathbb E_{\mathbf z}\big[\log D(G(\mathbf z))\big]$$

Dengan logit $s = \text{logit}(D)$, kedua loss adalah cross-entropy dari logit: $\mathcal L_D = \text{softplus}(-s_{\text{real}}) + \text{softplus}(s_{\text{fake}})$ dan $\mathcal L_G = \text{softplus}(-s_{\text{fake}})$, dengan $\text{softplus}(u) = \log(1 + e^u)$.

## Mengapa GAN sulit dilatih

- **Tidak konvergen**: ini permainan, bukan minimisasi; kedua pemain bisa berosilasi.
- **Mode collapse**: generator menemukan beberapa output yang mengecoh $D$ dan hanya menghasilkan itu, mengabaikan keragaman data.
- **Sinyal menghilang**: jika $D$ menjadi terlalu bagus, gradien generator menjadi tidak berguna.

Obatnya meliputi Wasserstein GAN dengan gradient penalty, spectral normalisation pada $D$, arsitektur dan learning rate yang hati-hati. GAN menghasilkan wajah fotorealistis pertama (StyleGAN) dan tetap cepat dalam mengambil sampel, tetapi [model diffusion](#/lesson/diffusion) sebagian besar sudah menggantikannya untuk pembangkitan gambar karena jauh lebih mudah dilatih dan mencakup sebaran data dengan lebih baik.

<!-- exercise: gan-losses | Loss diskriminator dan generator dari logit -->
Tulis `d_loss(real_logits, fake_logits)` dan `g_loss(fake_logits)` yang mengembalikan rata-rata loss di atas sebagai float, dihitung secara stabil dengan `np.logaddexp(0, u)` untuk softplus.

~~~checks
sama dengan -mean log D(real) - mean log(1 - D(fake))
sama dengan -mean log D(fake)
logit 0 di mana-mana memberi d_loss = 2 log 2 dan g_loss = log 2
generator yang tidak berdaya (logit palsu -500) tetap mendapat loss yang berhingga
~~~
<!-- /exercise -->

<!-- exercise: optimal-d | Diskriminator optimal dan JSD -->
Untuk dua sebaran diskret `p_data` dan `p_g` atas hasil yang sama, tulis `optimal_d(p_data, p_g)` yang mengembalikan $D^*$ untuk setiap hasil, dan `jsd(p, q)` yang mengembalikan divergensi Jensen–Shannon dalam nat (lewati suku nol di dalam setiap KL). Lalu tesnya memeriksa bahwa $V(D^*, G) = -\log 4 + 2\,\text{JSD}$.

~~~checks
ketika generator cocok dengan data, D* = 1/2 dan JSD = 0
D* mengikuti rasio densitas
JSD simetris dan paling besar log 2
V(D*, G) = -log 4 + 2 JSD(p_data, p_g)
~~~
<!-- /exercise -->

<!-- quiz -->
1. Di optimum teoretis permainan GAN, apa output diskriminator?
   - [ ] 1 untuk yang asli dan 0 untuk yang palsu
   - [x] 0.5 di mana-mana, karena data hasil pembangkitan dan data asli punya sebaran yang sama
   - [ ] Nilai acak
   > Dengan $p_g = p_{\text{data}}$, $D^* = p/(p + p) = 1/2$.
2. Mengapa praktisi memakai loss generator non-saturating $-\log D(G(\mathbf z))$?
   - [x] Ketika generator masih buruk, $\log(1 - D(G(\mathbf z)))$ datar dan hampir tidak memberi gradien
   - [ ] Mengubah optimum permainannya
   - [ ] Menghilangkan kebutuhan akan diskriminator
   > Kedua versi berbagi titik tetap yang sama, tetapi yang non-saturating memberi gradien yang kuat di awal.
3. GAN-mu menghasilkan beberapa wajah yang sama apa pun noise input-nya. Apa nama gejala ini?
   - [ ] Overfitting
   - [x] Mode collapse
   - [ ] Gradien yang menghilang
   > Generator sudah menemukan sekumpulan kecil output yang mengecoh diskriminator dan berhenti mencakup sisa data.
4. Divergensi mana yang diminimalkan tujuan GAN asli ketika diskriminatornya optimal?
   - [ ] Divergensi KL dari data ke model
   - [x] Divergensi Jensen–Shannon
   - [ ] Jarak Euclid antar gambar
   > Mensubstitusi $D^*$ menghasilkan $-\log 4 + 2\,\operatorname{JSD}(p_{\text{data}}\Vert p_g)$.
<!-- /quiz -->
