---
title: Optimizer: dari momentum sampai Adam
summary: SGD biasa kesulitan dengan jurang sempit, noise, dan parameter yang skalanya buruk. Momentum menghaluskan jalurnya, RMSProp dan Adam menyesuaikan langkah per parameter, dan jadwal membentuk learning rate sepanjang pelatihan.
---

## Apa yang salah dengan SGD biasa

[Gradient descent](#/lesson/gradient-descent) memakai satu learning rate untuk setiap parameter. Dua masalah mengikutinya. Di lembah yang panjang dan sempit, ia berzig-zag melintasi dinding yang curam sambil merayap di sepanjang dasar. Dan dengan gradien mini-batch yang bernoise, setiap langkah bergetar ke arah acak.

## Momentum

Simpan **kecepatan** berjalan yang mengumpulkan gradien-gradien sebelumnya, seperti bola yang menggelinding menuruni bukit:

<!-- formula: SGD dengan momentum -->
$$\mathbf v_t = \beta\,\mathbf v_{t-1} + \mathbf g_t, \qquad \boldsymbol\theta_t = \boldsymbol\theta_{t-1} - \eta\,\mathbf v_t$$

dengan $\beta \approx 0.9$. Komponen yang tandanya tetap saling menjumlah dan melaju di sepanjang dasar lembah; komponen yang berganti tanda setiap langkah saling meniadakan, meredam zig-zag. Langkah efektif di sepanjang arah yang konsisten tumbuh menjadi sekitar $\eta/(1-\beta)$, sepuluh kali lebih besar untuk $\beta = 0.9$. **Momentum Nesterov** mengevaluasi gradien di titik pandang-ke-depan $\boldsymbol\theta - \eta\beta\mathbf v$ dan mengoreksi sedikit lebih awal.

## Learning rate adaptif

Parameter yang menerima gradien besar sebaiknya mengambil langkah lebih kecil, dan parameter yang jarang diperbarui mengambil langkah lebih besar. **RMSProp** membagi setiap komponen dengan root-mean-square berjalan dari gradiennya:

<!-- formula: RMSProp -->
$$\mathbf s_t = \rho\,\mathbf s_{t-1} + (1-\rho)\,\mathbf g_t^2, \qquad \boldsymbol\theta_t = \boldsymbol\theta_{t-1} - \frac{\eta\,\mathbf g_t}{\sqrt{\mathbf s_t} + \epsilon}$$

(kuadrat dan akar per elemen). AdaGrad sama tetapi dengan jumlah alih-alih rata-rata bergerak; cocok untuk fitur sparse tetapi langkahnya mengecil terus selamanya.

## Adam

Adam menggabungkan momentum (momen pertama $\mathbf m$) dengan RMSProp (momen kedua $\mathbf v$), dan mengoreksi keduanya karena dimulai dari nol:

<!-- formula: Adam -->
$$\begin{aligned}
\mathbf m_t &= \beta_1\mathbf m_{t-1} + (1-\beta_1)\mathbf g_t, & \mathbf v_t &= \beta_2\mathbf v_{t-1} + (1-\beta_2)\mathbf g_t^2\\
\hat{\mathbf m}_t &= \frac{\mathbf m_t}{1-\beta_1^t}, & \hat{\mathbf v}_t &= \frac{\mathbf v_t}{1-\beta_2^t}\\
\boldsymbol\theta_t &= \boldsymbol\theta_{t-1} - \frac{\eta\,\hat{\mathbf m}_t}{\sqrt{\hat{\mathbf v}_t} + \epsilon}
\end{aligned}$$

Nilai bawaan: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\eta$ sekitar $10^{-3}$ (lebih kecil untuk Transformer besar). Tanpa koreksi bias, langkah-langkah pertama akan sangat kecil karena $\mathbf m$ dan $\mathbf v$ dimulai dari nol. Karena langkahnya kira-kira $\eta$ kali rasio berorde satu, Adam pemaaf terhadap skala gradien, karena itulah ia menjadi pilihan bawaan untuk sebagian besar deep learning.

**AdamW** menerapkan weight decay langsung pada bobot ($\boldsymbol\theta \leftarrow \boldsymbol\theta - \eta\lambda\boldsymbol\theta$) alih-alih menambahkannya ke gradien, tempat penskalaan Adam akan merusaknya ([regularisasi](#/lesson/regularization-dl)).

<!-- viz: optimizers -->

## Jadwal learning rate

Learning rate terbaik berubah selama pelatihan:

- **Warmup**: mulai dekat nol dan naikkan secara linear selama beberapa ratus atau ribu langkah pertama. Gradien awal besar dan perkiraan momen kedua Adam belum bisa diandalkan; warmup mencegah ledakan di awal, dan Transformer bergantung padanya.
- **Decay**: turunkan laju belakangan agar iterasi yang bernoise menjadi tenang. Step decay, exponential decay, atau jadwal **kosinus** yang populer:

<!-- formula: Decay kosinus -->
$$\eta_t = \eta_{\min} + \tfrac12(\eta_{\max} - \eta_{\min})\Big(1 + \cos\frac{\pi t}{T}\Big)$$

**Clipping** gradien (menskalakan ulang gradien ketika normanya melewati batas) adalah jaring pengaman standar lainnya, terutama untuk [jaringan rekuren](#/lesson/rnn-lstm).

<!-- exercise: adam | Satu langkah Adam -->
Tulis `adam_step(theta, g, state, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8)`. `state` adalah dict berisi `m`, `v` (array) dan `t` (int, banyaknya langkah yang sudah dilakukan). Naikkan `t`, perbarui `m` dan `v`, terapkan koreksi bias, lalu kembalikan `theta` yang baru (jangan mengubah array input di tempat). Perbarui `state` di tempat.

~~~checks
langkah pertama setelah koreksi bias menggeser setiap parameter sekitar lr * sign(g)
t bertambah dan momen-momennya disimpan
mengembalikan array baru
mencapai minimum f = 100 x^2 + 0.01 y^2 dari (1, 1)
~~~
<!-- /exercise -->

<!-- exercise: schedule | Warmup lalu decay kosinus -->
Tulis `lr_at(step, max_lr, warmup, total, min_lr=0.0)`: untuk `step < warmup` lajunya naik secara linear sebagai `max_lr * (step + 1) / warmup`, mencapai `max_lr` di langkah `warmup - 1`; setelah itu, decay kosinus dari `max_lr` di `step = warmup` ke `min_lr` di `step = total`, dengan $t = \text{step} - \text{warmup}$ dan $T = \text{total} - \text{warmup}$. Untuk `step >= total` kembalikan `min_lr`.

~~~checks
warmup linear: 0.25, 0.5, 0.75, 1.0 selama 4 langkah
maksimum di akhir warmup, min_lr di akhir
di tengah decay lajunya berada di titik tengah
setelah warmup lajunya tidak pernah naik
~~~
<!-- /exercise -->

<!-- quiz -->
1. Mengapa momentum membantu di lembah yang panjang dan sempit?
   - [x] Komponen gradien yang berganti tanda melintasi lembah saling meniadakan, sedangkan yang searah lembah saling menjumlah
   - [ ] Menaikkan learning rate untuk setiap parameter secara sama
   - [ ] Menghitung Hessian yang tepat
   > Rata-rata berjalan meredam osilasi dan mempercepat arah yang konsisten.
2. Untuk apa koreksi bias di Adam?
   - [ ] Untuk meregularisasi bobot
   - [x] Perkiraan momen dimulai dari nol, jadi di awal bias ke arah nol dan langkahnya akan terlalu kecil
   - [ ] Agar Adam konvergen ke minimum yang berbeda
   > Membagi dengan $1 - \beta^t$ menskalakan ulang rata-ratanya menjadi perkiraan yang tidak bias selama langkah-langkah pertama.
3. Mengapa AdamW lebih disukai daripada Adam dengan L2 yang ditambahkan ke gradien?
   - [ ] Lebih cepat
   - [x] Di Adam, suku L2 di gradien diskalakan ulang per parameter, jadi decay-nya tidak merata; AdamW menerapkan decay langsung pada bobot
   - [ ] Adam tidak bisa memakai weight decay
   > Memisahkannya mengembalikan penyusutan seragam semua bobot yang dimaksudkan.
4. Loss sebuah Transformer meledak dalam seratus langkah pertama. Apa perbaikan standarnya?
   - [x] Warmup learning rate (dan clipping gradien)
   - [ ] Naikkan learning rate
   - [ ] Buang koreksi bias
   > Update awal yang besar dengan perkiraan momen kedua yang belum bisa diandalkan mengacaukan pelatihan; menaikkan laju secara bertahap mencegahnya.
<!-- /quiz -->
