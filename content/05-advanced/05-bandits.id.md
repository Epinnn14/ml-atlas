---
title: Multi-armed bandit
summary: Belajar sambil memutuskan. Dilema jelajah–manfaatkan, regret, epsilon-greedy, optimisme UCB, dan Thompson sampling, situasi paling sederhana dari reinforcement learning dan mesin di balik eksperimen adaptif.
---

## Dilemanya

Sebuah mesin slot dengan beberapa lengan memberi hadiah dengan probabilitas yang tidak diketahui. Setiap tarikan, kamu memilih satu lengan dan hanya melihat hadiah lengan itu. Tarik lengan yang sejauh ini tampak terbaik (**manfaatkan**, exploit) dan kamu mungkin tidak pernah menemukan yang lebih baik; coba lengan lain (**jelajahi**, explore) dan kamu mengorbankan hadiah sekarang. Struktur yang sama muncul ketika memilih judul, harga, iklan, atau rekomendasi mana yang ditampilkan, dan dalam uji klinis.

Secara formal, lengan $a$ punya rata-rata hadiah yang tidak diketahui $\mu_a$; yang terbaik $\mu^* = \max_a\mu_a$. Sebuah strategi dinilai dari **regret**-nya setelah $T$ putaran, yaitu hadiah yang hilang dibanding selalu menarik lengan terbaik:

<!-- formula: Regret -->
$$R_T = T\mu^* - \mathbb E\Big[\sum_{t=1}^{T} r_t\Big]$$

Selalu memanfaatkan atau selalu menjelajah sama-sama memberi regret yang tumbuh linear terhadap $T$. Strategi yang baik mencapai regret **logaritmik**: biaya belajar tumbuh makin lambat.

## ε-greedy

Dengan probabilitas $\varepsilon$ pilih lengan acak, selain itu lengan dengan rata-rata hadiah tertinggi sejauh ini. Sederhana dan kokoh, tetapi terus menjelajahi lengan yang jelas buruk dengan laju yang sama selamanya. Menurunkan $\varepsilon$ seiring waktu membantu.

## UCB: optimis di tengah ketidakpastian

Beri setiap lengan bonus yang besar ketika jarang dicoba, lalu pilih lengan dengan **upper confidence bound** tertinggi:

<!-- formula: UCB1 -->
$$a_t = \arg\max_a\ \Big[\hat\mu_a + \sqrt{\frac{2\ln t}{n_a}}\Big]$$

$\hat\mu_a$ adalah rata-rata hadiah lengan itu dan $n_a$ seberapa sering ia ditarik. Sebuah lengan dipilih karena tampak bagus atau karena kita hanya tahu sedikit tentangnya. Seiring $n_a$ bertambah bonusnya mengecil; seiring $t$ bertambah perlahan, lengan yang jarang dicoba sesekali dikunjungi lagi. UCB1 mencapai regret logaritmik tanpa penyetelan. Tarik setiap lengan sekali di awal agar $n_a > 0$.

## Thompson sampling

Simpan [posterior Bayesian](#/lesson/statistics-estimation) atas rata-rata setiap lengan, ambil satu sampel dari setiap posterior, lalu tarik lengan yang sampelnya tertinggi. Untuk hadiah 0/1 dengan prior Beta(1, 1), posterior setelah $s$ keberhasilan dan $f$ kegagalan adalah Beta$(1 + s, 1 + f)$:

<!-- formula: Thompson sampling untuk lengan Bernoulli -->
$$\theta_a \sim \text{Beta}(1 + s_a,\ 1 + f_a), \qquad a_t = \arg\max_a\ \theta_a$$

Setiap lengan dipilih dengan probabilitas bahwa ia yang terbaik, mengingat buktinya. Thompson sampling menjelajahi lengan yang tidak pasti secara alami, menyamai jaminan UCB, sering lebih baik dalam praktik, dan mudah diperluas ke penundaan dan batch.

<!-- viz: bandits -->

## Contextual bandit dan selanjutnya

Ketika setiap putaran datang bersama konteks (penggunanya, waktunya), **contextual bandit** mempelajari model hadiah jika diketahui konteks dan aksi, misalnya [model linear Bayesian](#/lesson/bayesian-regression) per lengan dengan Thompson sampling (LinTS) atau confidence bound (LinUCB). Bandit berbeda dari [reinforcement learning](#/lesson/q-learning) penuh dalam satu hal: aksi tidak mengubah keadaan di masa depan. Dibanding A/B test tetap, bandit menyia-nyiakan lebih sedikit lalu lintas pada varian yang kalah, dengan biaya inferensi statistik yang lebih rumit ([inferensi kausal](#/lesson/causal-inference)).

<!-- exercise: ucb | Memilih lengan dengan UCB1 -->
Tulis `ucb1_choose(counts, sums, t)` yang mengembalikan lengan yang ditarik di putaran `t` (total banyaknya tarikan sejauh ini ditambah satu, berbasis 1). Lengan mana pun dengan `count == 0` dipilih lebih dulu (indeks terkecil). Selain itu kembalikan lengan dengan $\hat\mu_a + \sqrt{2\ln t / n_a}$ terbesar; jika seri, indeks terkecil yang menang.

~~~checks
lengan yang belum pernah ditarik dipilih lebih dulu
lengan yang jarang ditarik dengan rata-rata lebih rendah bisa menang berkat bonusnya
dengan hitungan yang sama, rata-rata yang lebih tinggi menang
selama 3000 putaran sebagian besar tarikan jatuh ke lengan terbaik
~~~
<!-- /exercise -->

<!-- exercise: thompson | Thompson sampling -->
Tulis `thompson(p_true, T, seed=0)` yang mensimulasikan Thompson sampling untuk lengan Bernoulli dengan probabilitas keberhasilan sebenarnya `p_true`. Dengan `rng = np.random.default_rng(seed)`, setiap putaran ambil `theta = rng.beta(1 + s, 1 + f)` (vektor atas lengan), tarik `argmax(theta)`, lalu ambil hadiahnya sebagai `rng.uniform() < p_true[a]` dan perbarui `s` atau `f`. Kembalikan array berisi hitungan tarikan per lengan.

~~~checks
mengembalikan hitungan tarikan yang berjumlah T
lengan terbaik mendapat sebagian besar tarikan
mengikuti urutan pengambilan sampel: ambil beta, lalu ambil hadiah uniform
lengan yang identik semuanya dicoba
~~~

<!-- hint: `rng.beta(1 + s, 1 + f)` mengambil satu sampel per lengan sekaligus ketika `s` dan `f` berupa array. -->
<!-- /exercise -->

<!-- quiz -->
1. Apa yang diukur regret?
   - [ ] Berapa kali lengan terburuk ditarik
   - [x] Hadiah yang hilang dibanding selalu menarik lengan terbaik
   - [ ] Varians hadiah
   > Regret menangkap total harga dari tidak mengetahui lengan terbaik sejak awal.
2. Mengapa UCB1 kadang memilih lengan yang rata-rata hadiahnya bukan yang tertinggi?
   - [x] Bonus keyakinannya besar karena baru dicoba beberapa kali
   - [ ] Ia memilih secara acak dengan probabilitas epsilon
   - [ ] Karena ada bug di rumusnya
   > Optimis di tengah ketidakpastian: sebuah lengan tetap menarik sampai cukup bukti memperlihatkan ia lebih buruk.
3. Dalam Thompson sampling, dengan probabilitas berapa setiap lengan dipilih?
   - [ ] Acak seragam
   - [x] Dengan probabilitas posterior bahwa ia lengan terbaik
   - [ ] Sebanding dengan rata-rata hadiahnya
   > Mengambil satu nilai per posterior dan memilih maksimumnya melakukan persis itu.
4. Bagaimana bandit berbeda dari masalah reinforcement learning penuh?
   - [x] Dalam bandit, aksi tidak mengubah keadaan lingkungan di masa depan
   - [ ] Bandit tidak punya hadiah
   - [ ] Bandit tidak bisa menjelajah
   > RL harus memperhitungkan bagaimana sebuah aksi memengaruhi situasi berikutnya; bandit menghadapi pilihan yang sama setiap putaran.
<!-- /quiz -->
