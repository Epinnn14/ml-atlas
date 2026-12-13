---
title: Jaringan saraf dan backpropagation
summary: Tumpuk lapisan linear dengan aktivasi non-linear, hitung loss dengan forward pass, dan dapatkan setiap gradien dengan satu backward pass. Persamaan jaringan dua lapis ditulis lengkap dan diterapkan.
---

## Lapisan

**Multilayer perceptron** (MLP) berganti-ganti antara pemetaan linear dan non-linearitas per elemen. Untuk batch $X$ ber-shape $(n, d)$, jaringan dua lapis untuk $K$ kelas adalah:

<!-- formula: Forward pass jaringan dua lapis -->
$$H = \phi(XW_1 + \mathbf b_1), \qquad Z = HW_2 + \mathbf b_2, \qquad P = \operatorname{softmax}(Z)$$

dengan $W_1$ ber-shape $(d, h)$, $W_2$ ber-shape $(h, K)$. $H$ adalah **hidden layer** berisi $h$ unit, $Z$ adalah logit, dan loss-nya adalah [cross-entropy](#/lesson/softmax-regression) dari $P$. Hidden layer mempelajari fiturnya sendiri; lapisan output hanyalah regresi softmax di atasnya.

## Mengapa aktivasi non-linear

Tanpa $\phi$, dua lapisan linear runtuh menjadi satu: $X W_1W_2$ tetap linear. Aktivasilah yang membuat jaringan bisa membengkokkan batas keputusan. Pilihan yang umum:

| Aktivasi | Rumus | Turunan | Catatan |
|---|---|---|---|
| sigmoid | $1/(1+e^{-z})$ | $\sigma(1-\sigma)$ | jenuh, gradien menghilang |
| tanh | $\tanh z$ | $1 - \tanh^2 z$ | berpusat di nol, tetap jenuh |
| ReLU | $\max(0, z)$ | $1$ jika $z>0$, selain itu $0$ | bawaan; murah; unit bisa "mati" |
| GELU | $z\,\Phi(z)$ | mulus | dipakai di Transformer |

Dengan cukup banyak unit tersembunyi, jaringan dua lapis bisa mendekati fungsi kontinu apa pun di wilayah yang terbatas (**teorema aproksimasi universal**). Kedalaman membuat banyak fungsi jauh lebih murah direpresentasikan daripada lebar, karena itu praktik lebih menyukai jaringan yang dalam.

<!-- viz: xor-net -->

## Backpropagation

Pelatihan butuh gradien loss terhadap setiap bobot. Backpropagation menerapkan [aturan rantai](#/lesson/calculus-gradients) dari loss ke belakang, dengan memakai ulang hasil antara. Untuk jaringan kita dengan rata-rata cross-entropy atas $n$ contoh dan label one-hot $Y$:

<!-- formula: Backpropagation melalui jaringan dua lapis -->
$$\begin{aligned}
\delta_2 &= \tfrac1n(P - Y) &&\text{(gradien terhadap logit)}\\
\nabla W_2 &= H^\top\delta_2, \quad \nabla\mathbf b_2 = \textstyle\sum_i \delta_{2,i}\\
\delta_1 &= (\delta_2 W_2^\top)\odot\phi'(A_1) &&\text{dengan } A_1 = XW_1 + \mathbf b_1\\
\nabla W_1 &= X^\top\delta_1, \quad \nabla\mathbf b_1 = \textstyle\sum_i \delta_{1,i}
\end{aligned}$$

Bacalah sebagai pola yang berulang untuk setiap lapisan: gradien sebuah matriks bobot adalah (input lapisan)ᵀ × (gradien di output lapisan), dan gradien diteruskan ke lapisan di bawahnya dengan mengalikan bobot yang ditranspos dan turunan aktivasi. Backward pass berbiaya sekitar dua kali forward pass, berapa pun banyaknya parameter. Selalu periksa implementasi baru dengan [gradien numerik](#/lesson/calculus-gradients); [autograd](#/lesson/autograd) mengotomatiskan semuanya.

## Putaran pelatihan

1. Inisialisasi bobot dengan nilai acak kecil ([inisialisasi](#/lesson/initialization-normalization)); jangan pernah semuanya nol, atau setiap unit tersembunyi tetap identik.
2. Untuk setiap mini-batch: forward pass, loss, backward pass, langkah [optimizer](#/lesson/optimizers).
3. Pantau loss latih dan validasi; hentikan atau beri regularisasi ketika keduanya menyimpang ([regularisasi](#/lesson/regularization-dl)).

<!-- exercise: mlp-forward | Forward pass dan loss -->
Tulis `forward(X, params)` untuk jaringan ReLU dua lapis di atas, yang mengembalikan `(P, cache)` dengan `P` probabilitas softmax dan `cache` dict yang minimal memuat `"A1"` (pra-aktivasi) dan `"H"` (output tersembunyi). Tulis `loss(P, y)` yang mengembalikan rata-rata cross-entropy untuk label bilangan bulat `y`. `params` punya kunci `W1, b1, W2, b2`.

~~~checks
P berukuran (n, K) dan cache memuat A1 dan H ber-shape (n, h)
baris-baris P adalah sebaran
H adalah ReLU dari A1
cocok dengan perhitungan langsung jaringan itu
~~~
<!-- /exercise -->

<!-- exercise: backprop | Backpropagation dengan tangan -->
Tulis `backward(P, y, cache, params)` yang mengembalikan dict gradien `dW1, db1, dW2, db2` dari rata-rata cross-entropy, memakai persamaan di atas (turunan ReLU: 1 di tempat `A1 > 0`). `forward` dan `loss` yang berfungsi sudah disediakan; tesnya membandingkan gradienmu dengan gradien numerik.

~~~checks
dW2 dan db2 cocok dengan gradien numerik
dW1 dan db1 cocok dengan gradien numerik
langkah-langkah gradien menurunkan loss pada masalah kecil mirip spiral
~~~

<!-- hint: Mulai dari `d2 = P` dengan 1 dikurangkan di kelas yang benar setiap baris, dibagi `n`. -->
<!-- hint: Gradien mengalir ke hidden layer sebagai `d2 @ W2.T`, lalu dinolkan di tempat ReLU tidak aktif: kalikan dengan `(A1 > 0)`. -->
<!-- /exercise -->

<!-- quiz -->
1. Apa yang terjadi jika kamu membuang setiap fungsi aktivasi dari jaringan 10 lapis?
   - [ ] Menjadi lebih kuat
   - [x] Runtuh menjadi satu pemetaan linear, tidak lebih ekspresif daripada regresi linear
   - [ ] Tidak bisa dilatih
   > Hasil kali matriks adalah matriks, jadi lapisan linear yang ditumpuk hanya merepresentasikan fungsi linear.
2. Mengapa bobot tidak boleh semuanya dimulai dari nol?
   - [ ] Bobot nol membuat loss tak hingga
   - [x] Setiap unit tersembunyi akan menghitung hal yang sama dan menerima gradien yang sama, sehingga tetap identik selamanya
   - [ ] Nol bukan nilai floating point yang valid
   > Inisialisasi acak memecah simetri antar unit.
3. Dalam backpropagation, gradien untuk matriks bobot sebuah lapisan adalah...
   - [x] input lapisan itu, ditranspos, dikalikan gradien di output lapisan
   - [ ] output lapisan dikalikan input-nya
   - [ ] loss dibagi bobot
   > $\nabla W = (\text{input})^\top\delta$, pola yang sama untuk setiap lapisan linear.
4. Kira-kira bagaimana biaya backward pass dibandingkan forward pass?
   - [ ] Tumbuh sebanding kuadrat banyaknya parameter
   - [x] Kelipatan konstan yang kecil, sekitar dua kali forward pass
   - [ ] Gratis
   > Diferensiasi mode mundur menghitung semua gradien dalam satu sapuan, karena itulah melatih jaringan raksasa bisa dilakukan.
<!-- /quiz -->
