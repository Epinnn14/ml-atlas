---
title: Policy gradient dan PPO
summary: Optimalkan policy secara langsung dengan gradient ascent pada ekspektasi return. Trik log-derivative di balik REINFORCE, baseline dan advantage untuk menjinakkan varians, metode actor–critic, dan tujuan PPO yang dipotong yang dipakai untuk fine-tuning model bahasa.
---

## Mempelajari policy itu sendiri

[Q-learning](#/lesson/q-learning) mempelajari nilai dan bertindak secara greedy. Metode **policy gradient** justru memparameterisasi policy secara langsung, $\pi_\theta(a\mid s)$, misalnya jaringan dengan softmax atas aksi-aksi, lalu menyesuaikan $\theta$ agar perilaku yang memberi return tinggi menjadi lebih mungkin. Metode ini menangani aksi kontinu dan policy stokastik secara alami, dan menjadi dasar reinforcement learning dari umpan balik manusia untuk model bahasa.

## Trik log-derivative

Kita ingin memaksimalkan $J(\theta) = \mathbb E_{\tau\sim\pi_\theta}[R(\tau)]$, ekspektasi return atas trajektori. Return tidak bergantung pada $\theta$ secara langsung; hanya probabilitas setiap trajektori yang bergantung. Dengan memakai $\nabla_\theta p = p\,\nabla_\theta\log p$:

<!-- formula: Teorema policy gradient -->
$$\nabla_\theta J(\theta) = \mathbb E_{\pi_\theta}\Big[\sum_{t}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\;G_t\Big]$$

dengan $G_t$ adalah **reward-to-go**, return yang didiskon dari langkah $t$ seterusnya (aksi tidak bisa memengaruhi hadiah yang datang sebelumnya). Dinamika lingkungan hilang sepenuhnya: kita tidak pernah perlu menurunkan melalui dunia.

**REINFORCE**: jalankan policy-nya, hitung $G_t$ untuk setiap langkah, lalu ambil satu langkah gradient **ascent** pada $\sum_t\log\pi_\theta(a_t\mid s_t)\,G_t$. Aksi yang diikuti return tinggi menjadi lebih mungkin.

## Mengurangi varians: baseline dan advantage

Perkiraan mentahnya sangat bernoise. Mengurangkan **baseline** $b(s_t)$ yang tidak bergantung pada aksi menjaga gradien tetap tidak bias (karena $\mathbb E[\nabla\log\pi] = 0$) sambil mengurangi variansnya. Pilihan umum terbaik adalah nilai keadaan $V(s_t)$, yang mengubah bobotnya menjadi **advantage**:

<!-- formula: Advantage -->
$$A(s_t, a_t) = G_t - V(s_t)$$

"Apakah aksi ini lebih baik atau lebih buruk daripada yang biasanya kudapat dari sini?" Metode **actor–critic** melatih jaringan kedua, yaitu critic, untuk memperkirakan $V$, dan memakainya sebagai baseline sekaligus untuk bootstrap return. Generalised advantage estimation (GAE) mencampur return beberapa langkah untuk menukar bias dengan varians.

<!-- viz: policy-gradient -->

## PPO

Update policy yang besar itu merusak: satu langkah buruk bisa meruntuhkan kinerja, dan data yang dikumpulkan di bawah policy lama tidak lagi menggambarkan policy yang baru. **Proximal policy optimisation** membatasi seberapa jauh policy bisa bergeser per update. Dengan rasio probabilitas $\rho_t = \pi_\theta(a_t\mid s_t)/\pi_{\theta_{\text{old}}}(a_t\mid s_t)$, PPO memaksimalkan

<!-- formula: Tujuan PPO yang dipotong -->
$$L^{\text{CLIP}}(\theta) = \mathbb E_t\Big[\min\big(\rho_tA_t,\ \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,A_t\big)\Big]$$

dengan $\epsilon \approx 0.2$. Untuk aksi yang baik ($A > 0$) keuntungannya berhenti bertambah begitu $\rho_t > 1 + \epsilon$; untuk aksi yang buruk ($A < 0$) penaltinya berhenti mengecil di bawah $1 - \epsilon$. Mengambil minimum membuat tujuannya menjadi batas pesimis, jadi optimizer tidak punya alasan mendorong rasionya jauh dari 1. PPO lalu bisa memakai ulang setiap batch pengalaman untuk beberapa epoch update minibatch.

## RL dari umpan balik manusia

Untuk menyelaraskan model bahasa, manusia membandingkan pasangan jawaban, **reward model** dilatih untuk memprediksi preferensi mereka, dan model bahasanya (policy, yang aksinya berupa token) di-fine-tune dengan PPO untuk memaksimalkan hadiah itu dikurangi [penalti KL](#/lesson/information-theory) terhadap model aslinya, yang mencegahnya hanyut menjadi omong kosong yang mengecoh reward model. Metode optimisasi preferensi yang lebih sederhana seperti DPO melewatkan reward model eksplisit dan putaran RL-nya.

<!-- exercise: returns | Reward-to-go -->
Tulis `rewards_to_go(rewards, gamma)` yang mengembalikan $G_t = \sum_{k\ge 0}\gamma^k r_{t+k}$ untuk setiap langkah satu episode, dihitung dalam satu lintasan mundur.

~~~checks
[1, 0, 2] dengan gamma 0.5 memberi [1.5, 1, 2]
gamma = 1 memberi jumlah akhiran
sama dengan jumlah langsung pada episode acak
~~~
<!-- /exercise -->

<!-- exercise: ppo-clip | Tujuan PPO yang dipotong -->
Tulis `ppo_objective(logp_new, logp_old, adv, eps=0.2)` yang mengembalikan rata-rata tujuan surrogate yang dipotong (untuk dimaksimalkan) dari log-probabilitas per langkah di bawah policy baru dan lama serta advantage-nya.

~~~checks
dengan policy yang sama, tujuannya adalah rata-rata advantage
untuk A > 0, menaikkan rasio di atas 1 + eps tidak memberi keuntungan apa pun
untuk A < 0, menurunkan rasio di bawah 1 - eps tidak memberi keuntungan apa pun, tetapi menaikkannya dihukum penuh
~~~

<!-- hint: Rasionya `exp(logp_new - logp_old)`; ambil minimum per elemen dari suku yang tidak dipotong dan yang dipotong, lalu rata-ratanya. -->
<!-- /exercise -->

<!-- quiz -->
1. Mengapa policy gradient tidak butuh model dinamika lingkungan?
   - [x] Trik log-derivative memindahkan gradien ke $\log\pi_\theta$, dan probabilitas transisi tidak bergantung pada $\theta$
   - [ ] Karena hadiah selalu diketahui sebelumnya
   - [ ] Ia memang butuh dinamikanya
   > $\nabla\log p(\tau)$ adalah jumlah suku $\nabla\log\pi_\theta$; suku-suku lingkungan menghilang.
2. Mengapa mengurangkan baseline dari return?
   - [ ] Agar gradien bias ke arah aksi yang baik
   - [x] Mengurangi varians perkiraan gradien tanpa mengubah nilai harapannya
   - [ ] Agar semua hadiah negatif
   > Baseline yang tidak bergantung pada aksi tidak mengubah ekspektasinya.
3. Apa yang dicegah pemotongan di PPO?
   - [ ] Eksplorasi
   - [x] Update policy yang bergeser terlalu jauh dari policy yang mengumpulkan datanya
   - [ ] Advantage yang negatif
   > Begitu rasio keluar dari $[1-\epsilon, 1+\epsilon]$ ke arah yang menguntungkan, tujuannya berhenti menghadiahi perubahan lebih lanjut.
4. Dalam RLHF, mengapa penalti KL terhadap model asli ditambahkan?
   - [x] Untuk menjaga model yang di-fine-tune agar tidak hanyut ke output yang mengeksploitasi reward model
   - [ ] Agar pelatihan lebih cepat
   - [ ] Untuk menaikkan hadiah
   > Reward model tidak sempurna; tetap dekat dengan model asli menjaga output tetap lancar dan masuk akal.
<!-- /quiz -->
