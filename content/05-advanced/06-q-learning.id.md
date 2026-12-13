---
title: MDP, value iteration, dan Q-learning
summary: Reinforcement learning tempat aksi membentuk masa depan. Markov decision process, persamaan Bellman, menyelesaikan MDP yang diketahui dengan value iteration, dan belajar hanya dari pengalaman dengan Q-learning.
---

## Markov decision process

Seorang agen mengamati **keadaan** (state) $s$, mengambil **aksi** $a$, menerima **hadiah** (reward) $r$, dan mendarat di keadaan baru $s'$. **Markov decision process** (MDP) menggambarkan hal ini dengan probabilitas transisi $P(s'\mid s, a)$, fungsi hadiah $R(s, a)$, dan **faktor diskon** $\gamma\in[0,1)$. "Markov" berarti keadaan berikutnya hanya bergantung pada keadaan dan aksi saat ini, bukan pada riwayatnya.

Agen menginginkan **policy** $\pi(a\mid s)$ yang memaksimalkan ekspektasi **return**, yaitu jumlah hadiah masa depan yang didiskon:

<!-- formula: Return yang didiskon -->
$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty}\gamma^k r_{t+k+1}$$

$\gamma$ yang mendekati 0 membuat agen berpandangan pendek; mendekati 1, berpandangan jauh. Diskon juga menjaga jumlah tak hingga tetap berhingga.

## Fungsi nilai dan persamaan Bellman

**Nilai aksi** $Q^\pi(s, a)$ adalah ekspektasi return dari mengambil $a$ di $s$ lalu mengikuti $\pi$ sesudahnya. Nilai optimal memenuhi **persamaan optimalitas Bellman**: nilai bertindak sekarang sama dengan hadiah langsung ditambah nilai bertindak optimal yang didiskon dari tempat mana pun kamu mendarat:

<!-- formula: Persamaan optimalitas Bellman -->
$$Q^*(s, a) = R(s, a) + \gamma\sum_{s'}P(s'\mid s, a)\,\max_{a'}Q^*(s', a')$$

dan $V^*(s) = \max_aQ^*(s, a)$. Setelah $Q^*$ diketahui, policy optimalnya greedy: di setiap keadaan, ambil aksi dengan $Q^*$ tertinggi.

## Value iteration: merencanakan dengan model yang diketahui

Jika $P$ dan $R$ diketahui, ubah persamaan Bellman menjadi update lalu ulangi sampai tidak ada yang berubah:

<!-- formula: Value iteration -->
$$V_{k+1}(s) = \max_a\Big[R(s, a) + \gamma\sum_{s'}P(s'\mid s, a)\,V_k(s')\Big]$$

Update ini adalah **kontraksi**: setiap sapuan mengecilkan error dengan faktor $\gamma$, jadi konvergen ke $V^*$ dari titik awal mana pun. Inilah dynamic programming.

## Q-learning: belajar dari pengalaman

Biasanya modelnya tidak diketahui: kamu hanya bisa bertindak dan mengamati. **Q-learning** menyimpan tabel $Q(s, a)$ dan, setelah setiap transisi yang diamati $(s, a, r, s')$, menggeser perkiraannya ke arah target Bellman yang diambil dari sampel:

<!-- formula: Update Q-learning -->
$$Q(s, a) \leftarrow Q(s, a) + \alpha\Big[r + \gamma\max_{a'}Q(s', a') - Q(s, a)\Big]$$

Isi kurung itu adalah **temporal-difference error**: kejutan antara apa yang diprediksi dan apa yang disarankan satu langkah pengalaman. Di keadaan terminal targetnya hanya $r$. Q-learning bersifat **off-policy**: ia mempelajari nilai policy greedy sambil berperilaku dengan policy yang menjelajah, biasanya ε-greedy ([bandit](#/lesson/bandits)). Dengan setiap pasangan keadaan–aksi dikunjungi tak hingga kali dan $\alpha$ yang turun dengan tepat, ia konvergen ke $Q^*$.

<!-- viz: grid-world -->

## Deep Q-network

Dengan gambar atau ruang keadaan yang sangat besar, tabel mustahil dipakai, jadi jaringan saraf mengaproksimasi $Q(s, a)$. DQN (2015, game Atari dari piksel) membuatnya stabil dengan buffer **experience replay** (berlatih pada transisi masa lalu yang acak, memutus korelasi) dan **target network** yang diperbarui perlahan untuk suku $\max_{a'}$. Perkiraan berlebih akibat memaksimalkan atas perkiraan bernoise dikurangi oleh Double DQN. Untuk aksi kontinu dan policy stokastik, [metode policy gradient](#/lesson/policy-gradients) adalah alternatifnya.

<!-- exercise: value-iteration | Value iteration -->
Tulis `value_iteration(P, R, gamma, tol=1e-10)` dengan `P` ber-shape `(S, A, S)` (probabilitas transisi) dan `R` ber-shape `(S, A)`. Mulai dari `V = 0` dan terapkan update sampai perubahan terbesar di bawah `tol`. Kembalikan `(V, policy)` dengan `policy[s]` aksi greedy di bawah nilai akhir (indeks terkecil jika seri).

~~~checks
policy optimal berjalan ke kanan di mana-mana
keadaan terakhir mendapat 1 selamanya: V = 1 / (1 - gamma); keadaan sebelumnya didiskon
V memenuhi persamaan optimalitas Bellman
~~~

<!-- hint: `P @ V` ber-shape `(S, A)`: ekspektasi nilai keadaan berikutnya untuk setiap keadaan dan aksi. -->
<!-- /exercise -->

<!-- exercise: q-learning | Q-learning di koridor -->
Tulis `q_update(Q, s, a, r, s_next, done, alpha, gamma)` yang menerapkan update Q-learning di tempat (target hanya `r` ketika `done`). Lalu `train_corridor(episodes, seed=0)` mempelajari koridor di bawah: keadaan 0..4, mulai di 0, aksi 1 bergerak ke kanan dan 0 ke kiri (dinding menahanmu di tempat), mencapai keadaan 4 memberi hadiah 1 dan mengakhiri episode (paling banyak 50 langkah per episode). Pakai ε-greedy dengan `eps = 0.2`: dengan `rng = np.random.default_rng(seed)`, jika `rng.uniform() < eps` ambil `rng.integers(2)`, selain itu `argmax(Q[s])`. Pakai `alpha = 0.5`, `gamma = 0.9`. Kembalikan `Q`.

~~~checks
satu update menggeser Q ke arah r + gamma max Q(s')
pada transisi terminal targetnya hanya r
setelah pelatihan, policy greedy bergerak ke kanan di keadaan 0..3
Q(s, kanan) mendekati gamma^(3 - s) untuk keadaan-keadaan sebelum tujuan
~~~

<!-- hint: Ambil `rng.uniform()` lebih dulu; hanya jika di bawah 0.2 ambil `rng.integers(2)` untuk aksi acak. -->
<!-- /exercise -->

<!-- quiz -->
1. Apa yang diatur faktor diskon $\gamma$?
   - [x] Seberapa besar agen menghargai hadiah di masa depan dibanding hadiah langsung
   - [ ] Learning rate
   - [ ] Probabilitas menjelajah
   > Hadiah $k$ langkah ke depan diberi bobot $\gamma^k$.
2. Mengapa value iteration konvergen dari nilai awal mana pun?
   - [ ] Karena hadiahnya positif
   - [x] Update Bellman adalah kontraksi yang mengecilkan error dengan faktor $\gamma$ setiap sapuan
   - [ ] Karena policy-nya tetap
   > Pemetaan kontraksi punya titik tetap yang unik, yang dicapai dari titik awal mana pun.
3. Apa yang membuat Q-learning "off-policy"?
   - [x] Ia mempelajari nilai policy greedy sambil bertindak dengan policy lain yang menjelajah
   - [ ] Tidak butuh policy sama sekali
   - [ ] Memakai probabilitas transisi secara langsung
   > $\max_{a'}$ di target mengevaluasi pilihan greedy terlepas dari apa yang benar-benar dilakukan.
4. Mengapa DQN memperkenalkan experience replay?
   - [ ] Untuk mengurangi pemakaian memori
   - [x] Transisi yang berurutan sangat berkorelasi; mengambil sampel transisi masa lalu secara acak membuat pelatihan jauh lebih stabil
   - [ ] Untuk menghindari pemakaian jaringan saraf
   > Melatih jaringan pada data yang sangat berkorelasi dan tidak stasioner secara berurutan itu tidak stabil.
<!-- /quiz -->
