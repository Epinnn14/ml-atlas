---
title: Diferensiasi otomatis
summary: Bagaimana PyTorch dan JAX menghitung gradien dari program apa pun. Bangun graf komputasi sambil menghitung, lalu telusuri mundur sekali. Kamu akan menulis mesin autograd reverse-mode yang mungil.
---

## Tiga cara mendapat turunan

- **Simbolik**: memanipulasi rumus seperti sistem aljabar komputer. Tepat, tetapi ekspresinya membengkak dan program dengan loop serta percabangan tidak cocok.
- **Numerik**: [beda hingga](#/lesson/calculus-gradients). Mudah, tetapi berupa aproksimasi dan butuh $O(\text{parameter})$ evaluasi per gradien, mustahil untuk jutaan bobot.
- **Otomatis**: terapkan aturan rantai pada operasi dasar yang benar-benar dijalankan program. Tepat sampai batas floating point, dan bekerja melalui loop, percabangan, dan pemanggilan fungsi.

## Graf komputasi

Setiap perhitungan adalah graf operasi dasar. Untuk $L = (a\cdot b + c)^2$: node $d = a\cdot b$, node $e = d + c$, node $L = e^2$. Setiap node mengenal input-nya dan **turunan lokal** output-nya terhadap setiap input:

| Operasi | Output | Turunan lokal |
|---|---|---|
| penjumlahan | $z = x + y$ | $\partial z/\partial x = 1,\ \partial z/\partial y = 1$ |
| perkalian | $z = xy$ | $\partial z/\partial x = y,\ \partial z/\partial y = x$ |
| tanh | $z = \tanh x$ | $1 - z^2$ |
| exp | $z = e^x$ | $z$ |
| pangkat | $z = x^k$ | $k x^{k-1}$ |

## Mode mundur (reverse mode)

Mode maju mendorong turunan dari satu input ke semua output; butuh satu lintasan per input. **Mode mundur** menarik turunan dari satu output (loss) kembali ke semua input dalam satu lintasan, persis yang dibutuhkan pelatihan: satu loss skalar, jutaan parameter.

Setiap node menyimpan `grad`, turunan output akhir terhadap node itu, yang disebut **adjoint**-nya. Tetapkan grad output menjadi 1, lalu kunjungi node dalam **urutan topologis terbalik** (setiap node setelah semua node yang memakainya) dan dorong gradien ke input-input:

<!-- formula: Akumulasi mode mundur -->
$$\bar x \mathrel{+}= \bar z\,\frac{\partial z}{\partial x} \quad\text{untuk setiap input } x \text{ dari setiap node } z$$

`+=` itu penting: ketika sebuah nilai dipakai dua kali (misalnya $x\cdot x$), kontribusi dari kedua pemakaian dijumlahkan. Inilah **aturan rantai multivariabel**, dan melupakannya adalah bug autograd klasik.

[Backpropagation](#/lesson/neural-networks) di jaringan saraf adalah algoritma ini yang diterapkan pada graf yang node-nya berupa operasi matriks utuh, dengan aturan lokal seperti "gradien $XW$ terhadap $W$ adalah $X^\top\bar Z$".

<!-- viz: comp-graph -->

## Di framework sungguhan

PyTorch merekam graf secara dinamis saat Python berjalan (define-by-run), lalu `loss.backward()` menelusurinya. JAX melacak sebuah fungsi dan mentransformasikannya (`grad`, `jit`, `vmap`). Mesin di bawah adalah algoritma yang sama pada skalar.

<!-- exercise: value | Mesin autograd skalar -->
Lengkapi class `Value`: `__add__` dan `__mul__` (juga dengan angka biasa), `tanh`, dan `backward()`. Setiap operasi membuat `Value` baru dengan `_prev` berisi input-inputnya dan fungsi `_backward` yang menambahkan kontribusi lokal ke `grad` input (pakai `+=`). `backward()` harus membangun urutan topologis graf, menetapkan `self.grad = 1.0`, dan memanggil `_backward` pada node-node dalam urutan terbalik.

~~~checks
d(a*b + c)/da = b, /db = a, /dc = 1
memakai sebuah nilai dua kali menjumlahkan kedua kontribusi: d(x*x)/dx = 2x
bekerja dengan angka biasa di sisi mana pun
gradien melalui tanh cocok dengan turunan analitiknya
neuron 3 input: gradiennya cocok dengan beda hingga
~~~

<!-- hint: Di `__mul__`, closure `_backward` sebaiknya melakukan `self.grad += other.data * out.grad` dan baris yang simetris untuk `other`. -->
<!-- hint: Untuk urutan topologis, lakukan depth-first search yang menambahkan node setelah semua input-nya; lalu telusuri list itu dari belakang. -->
<!-- /exercise -->

<!-- exercise: more-ops | Menambahkan exp, log, dan pangkat -->
Mesin di bawah sudah mendukung `+`, `*`, dan `backward`. Tambahkan `exp()`, `log()`, dan `__pow__(k)` untuk angka `k`, masing-masing dengan turunan lokal yang benar. Tesnya memakainya untuk menurunkan softplus $\log(1 + e^x)$, yang turunannya adalah sigmoid.

~~~checks
d exp(x)/dx = exp(x)
d log(x)/dx = 1/x
d x^3/dx = 3x^2 dan d x^-1/dx = -1/x^2
turunan log(1 + e^x) adalah sigmoid
~~~
<!-- /exercise -->

<!-- quiz -->
1. Mengapa pelatihan memakai diferensiasi mode mundur, bukan mode maju?
   - [x] Ada satu loss skalar dan banyak parameter; mode mundur mendapat semua gradien dalam satu backward pass
   - [ ] Mode maju kurang akurat
   - [ ] Mode mundur tidak butuh aturan rantai
   > Mode maju butuh satu lintasan per variabel input; mode mundur butuh satu lintasan per output.
2. Nilai `x` dipakai oleh dua operasi yang berbeda. Bagaimana gradiennya dihitung?
   - [ ] Dari operasi terakhir yang memakainya
   - [x] Kontribusi dari kedua pemakaian dijumlahkan
   - [ ] Hanya dari operasi pertama
   > Aturan rantai multivariabel menjumlahkan atas setiap jalur dari `x` ke output, karena itu `+=`.
3. Mengapa node harus diproses dalam urutan topologis terbalik?
   - [ ] Untuk menghemat memori
   - [x] Gradien sebuah node baru lengkap setelah setiap node yang memakainya sudah mendorong kontribusinya
   - [ ] Urutan apa pun memberi hasil yang sama
   > Memanggil backward sebuah node terlalu awal akan meneruskan gradien yang belum lengkap.
4. Apa turunan lokal yang dipakai untuk $z = \tanh(x)$?
   - [ ] $\tanh(x)$
   - [x] $1 - z^2$
   - [ ] $1/\cosh(x)$
   > Menyatakannya lewat output $z$, yang sudah disimpan, menghindari perhitungan ulang.
<!-- /quiz -->
