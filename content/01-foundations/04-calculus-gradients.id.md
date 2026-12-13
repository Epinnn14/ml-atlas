---
title: Turunan dan gradien
summary: Bagaimana fungsi berubah ketika input-nya bergeser sedikit, gradien sebagai arah naik tercuram, aturan rantai di balik backpropagation, dan memeriksa gradien secara numerik.
---

## Turunan

Turunan $f$ di $x$ adalah kemiringan $f$ di titik itu: seberapa besar output berubah per satuan perubahan input, untuk perubahan yang sangat kecil.

<!-- formula: Turunan -->
$$f'(x) = \lim_{h\to 0}\frac{f(x+h) - f(x)}{h}$$

Aturan yang akan terus kamu pakai: $(x^n)' = n x^{n-1}$, $(e^x)' = e^x$, $(\ln x)' = 1/x$, dan turunan dari jumlah adalah jumlah dari turunan.

Melatih model berarti memilih parameter yang membuat loss kecil. Turunan memberi tahu ke mana arah turun: jika $f'(x) > 0$, mengecilkan $x$ akan mengecilkan $f$.

## Turunan parsial dan gradien

Loss bergantung pada banyak parameter $\mathbf w = (w_1, \dots, w_d)$. **Turunan parsial** $\partial f / \partial w_j$ adalah kemiringan di sepanjang $w_j$ dengan semua parameter lain dibuat tetap. Dikumpulkan menjadi satu vektor, turunan-turunan itu membentuk **gradien**:

<!-- formula: Gradien -->
$$\nabla f(\mathbf w) = \left(\frac{\partial f}{\partial w_1}, \dots, \frac{\partial f}{\partial w_d}\right)^{\!\top}$$

Gradien menunjuk ke arah tempat $f$ naik paling cepat, dan panjangnya adalah laju itu. Jadi $-\nabla f$ adalah jalan turun tercuram, yang menjadi seluruh gagasan [gradient descent](#/lesson/gradient-descent).

<!-- viz: gradient-field -->

## Aturan rantai

Model adalah komposisi: pemetaan linear, lalu non-linearitas, lalu loss. Aturan rantai menyatakan bagaimana kemiringan dikalikan melewati komposisi:

<!-- formula: Aturan rantai -->
$$\frac{d}{dx} f\big(g(x)\big) = f'\big(g(x)\big)\, g'(x)$$

Contohnya $\frac{d}{dw}(wx - y)^2 = 2(wx - y)\cdot x$: kuadrat di luar menyumbang $2(wx-y)$ dan bagian linear di dalam menyumbang $x$. **Backpropagation** di jaringan saraf tidak lebih dari aturan rantai yang diterapkan lapisan demi lapisan, dengan memakai ulang hasil kali yang sudah dihitung ([autograd](#/lesson/autograd) membangunnya dari nol).

## Gradien dari loss yang umum

Dua hasil yang layak dihafal, untuk $X \in \mathbb{R}^{n\times d}$, $\mathbf y \in \mathbb{R}^n$:

<!-- formula: Gradien squared error -->
$$\nabla_{\mathbf w}\,\lVert X\mathbf w - \mathbf y\rVert^2 = 2X^\top(X\mathbf w - \mathbf y)$$

<!-- formula: Gradien bentuk kuadratik -->
$$\nabla_{\mathbf w}\,\mathbf w^\top A \mathbf w = (A + A^\top)\mathbf w$$

Memeriksa shape adalah kebiasaan yang baik: $X^\top$ berukuran $(d, n)$, residual $X\mathbf w - \mathbf y$ berukuran $(n,)$, jadi gradiennya $(d,)$, satu entri per bobot, sebagaimana mestinya.

## Memeriksa gradien secara numerik

Gradien yang diturunkan dengan tangan mudah salah. **Central difference** memperkirakan setiap turunan parsial dari dua evaluasi fungsi:

<!-- formula: Central difference -->
$$\frac{\partial f}{\partial w_j} \approx \frac{f(\mathbf w + h\,\mathbf e_j) - f(\mathbf w - h\,\mathbf e_j)}{2h}$$

dengan $\mathbf e_j$ vektor satuan ke-$j$. Error-nya mengecil seperti $h^2$, jauh lebih cepat daripada rumus satu sisi. Dengan $h \approx 10^{-5}$ hasilnya sama dengan gradien analitik yang benar sampai sekitar 6 digit. Cara ini butuh $2d$ evaluasi, jadi ini alat uji, bukan metode pelatihan.

<!-- exercise: numgrad | Gradien numerik -->
Tulis `numerical_gradient(f, w, h=1e-5)` yang mengembalikan perkiraan central difference untuk gradien fungsi skalar `f` di vektor `w`. Jangan mengubah `w` itu sendiri.

~~~checks
f = w0^2 + 3 w0 w1 punya gradien (2 w0 + 3 w1, 3 w0)
gradien sum(exp(w)) adalah exp(w)
tidak mengubah vektor input
mengembalikan satu turunan parsial per entri
~~~

<!-- hint: Buat vektor `e` berisi nol dengan `h` di posisi `j`, lalu evaluasi `f(w + e)` dan `f(w - e)`. -->
<!-- /exercise -->

<!-- exercise: lsq-grad | Gradien squared error -->
Tulis `loss(w, X, y)` yang mengembalikan $\lVert X\mathbf w - \mathbf y\rVert^2$ sebagai float, dan `grad(w, X, y)` yang mengembalikan gradiennya $2X^\top(X\mathbf w - \mathbf y)$. Tesnya membandingkan gradienmu dengan gradien numerik.

~~~checks
loss adalah jumlah residual kuadrat
gradien analitik cocok dengan central difference
satu entri gradien per bobot
gradien menjadi nol di solusi least squares
~~~

<!-- hint: Residual `r = X @ w - y` ber-shape `(n,)`; loss-nya `r @ r`. -->
<!-- /exercise -->

<!-- quiz -->
1. Di titik tempat gradien loss adalah vektor nol, apa yang bisa kamu katakan?
   - [ ] Loss berada di minimum globalnya
   - [x] Itu titik stasioner: minimum, maksimum, atau titik pelana
   - [ ] Learning rate-nya terlalu kecil
   > Gradien nol hanya berarti tidak ada arah yang turun pada orde pertama. Untuk loss konveks seperti least squares, itu minimum global; secara umum belum tentu.
2. Berapa $\frac{d}{dx}\, e^{3x^2}$?
   - [ ] $e^{3x^2}$
   - [ ] $3x^2 e^{3x^2 - 1}$
   - [x] $6x\, e^{3x^2}$
   > Aturan rantai: eksponensial di luar memberi $e^{3x^2}$, $3x^2$ di dalam memberi $6x$.
3. Mengapa memakai central difference $\frac{f(x+h) - f(x-h)}{2h}$ alih-alih $\frac{f(x+h)-f(x)}{h}$?
   - [x] Error-nya mengecil seperti $h^2$ alih-alih $h$, jadi jauh lebih akurat untuk $h$ yang sama
   - [ ] Butuh lebih sedikit evaluasi fungsi
   - [ ] Rumus satu sisi tidak bekerja untuk vektor
   > Jika keduanya dijabarkan dengan deret Taylor, suku error orde pertama saling meniadakan di central difference.
4. $X$ berukuran $(n, d)$. Apa shape $X^\top (X\mathbf w - \mathbf y)$?
   - [ ] $(n,)$
   - [x] $(d,)$
   - [ ] $(n, d)$
   > $X^\top$ berukuran $(d, n)$ dikalikan vektor sepanjang $n$, yang menghasilkan satu entri per bobot.
<!-- /quiz -->
