---
title: Perceptron
summary: Mesin belajar pertama, satu neuron buatan. Aturan update-nya, jaminan bahwa ia menemukan garis pemisah jika ada, dan masalah XOR yang memperlihatkan mengapa jaringan butuh hidden layer.
---

## Neuron buatan

Sebuah neuron menerima input $x_1,\dots,x_d$, memberinya bobot, menambahkan bias, lalu menyala jika totalnya melewati nol:

<!-- formula: Perceptron -->
$$\hat y = \operatorname{sign}(\mathbf w^\top\mathbf x + b) \in \{-1, +1\}$$

Ini batas keputusan linear yang sama dengan [regresi logistik](#/lesson/logistic-regression), dengan undakan keras alih-alih sigmoid. Perceptron Frank Rosenblatt (1958) dibangun dalam bentuk perangkat keras dan belajar mengenali bentuk-bentuk sederhana.

## Aturan belajarnya

Telusuri contoh satu per satu. Jika sebuah contoh diklasifikasi dengan benar, jangan lakukan apa pun. Jika salah, dorong bobotnya ke arah contoh itu:

<!-- formula: Update perceptron -->
$$\text{jika } y_i(\mathbf w^\top\mathbf x_i + b) \le 0:\quad \mathbf w \leftarrow \mathbf w + y_i\mathbf x_i, \qquad b \leftarrow b + y_i$$

Setelah update, skor contoh itu bergerak ke arah yang benar sebesar $\lVert\mathbf x_i\rVert^2 + 1$. Ini adalah sub-gradient descent pada loss $\max(0, -y f(\mathbf x))$, kerabat dekat [hinge loss SVM](#/lesson/svm) tanpa margin.

<!-- viz: perceptron -->

## Teorema konvergensi

Jika kelas-kelasnya **terpisah secara linear** dengan margin $\gamma$ (ada vektor satuan yang memisahkannya dengan setiap titik berjarak minimal $\gamma$ dari batas) dan semua titik berada dalam radius $R$, perceptron membuat paling banyak

<!-- formula: Batas kesalahan perceptron -->
$$\text{kesalahan} \le \left(\frac{R}{\gamma}\right)^2$$

update, apa pun urutan contohnya. Jika datanya **tidak** terpisah, ia tidak pernah tenang: terus berputar. Perceptron rata-rata atau perceptron "saku" (pocket) menyimpan bobot terbaik yang pernah dilihat.

## XOR dan musim dingin AI yang pertama

XOR menghasilkan 1 jika tepat satu dari dua input bernilai 1. Gambar keempat titiknya: dua positif berada di satu diagonal, yang negatif di diagonal lain. Tidak ada garis lurus yang memisahkannya, jadi satu perceptron tidak bisa mempelajari XOR. Buku Minsky dan Papert tahun 1969 membuat keterbatasan ini terkenal dan pendanaan untuk jaringan saraf mengering selama bertahun-tahun.

Perbaikannya adalah menumpuk neuron. Hidden layer bisa menghitung OR dan AND (masing-masing terpisah secara linear), dan neuron output menggabungkannya: XOR = OR dan bukan AND. Mempelajari bobot jaringan berlapis seperti itu butuh [backpropagation](#/lesson/neural-networks), yang menjadi praktis pada tahun 1980-an.

<!-- exercise: perceptron | Melatih perceptron -->
Tulis `train_perceptron(X, y, epochs=100)` untuk label di $\{-1, +1\}$. Mulai dari nol. Setiap epoch, telusuri contoh-contohnya **secara berurutan** dan terapkan aturan update ke setiap kesalahan (termasuk skor yang tepat 0). Berhenti lebih awal setelah satu epoch tanpa kesalahan. Kembalikan `(w, b, total_mistakes)`.

~~~checks
pada data yang terpisah, ia mengklasifikasi setiap titik latih dengan benar
total kesalahan tetap di bawah (R / gamma)^2 untuk pemisah sebenarnya
kesalahan pertama (skor 0) menambahkan y0 * x0
XOR terus menghasilkan kesalahan di setiap epoch
~~~
<!-- /exercise -->

<!-- exercise: xor-net | Membangun XOR dari tiga neuron -->
Neuron di sini menghasilkan 1 jika skornya **lebih besar dari 0**, selain itu 0. Pilih bobot sehingga `xor_net(x1, x2)` menghitung XOR dengan neuron OR tersembunyi, neuron AND tersembunyi, dan neuron output yang menyala untuk "OR dan bukan AND". Isi enam bobot dan tiga bias-nya.

~~~checks
mengembalikan 0, 1, 1, 0 untuk empat input
output bernilai 0 atau 1
~~~

<!-- hint: OR menyala ketika $x_1 + x_2 > 0.5$; AND menyala ketika $x_1 + x_2 > 1.5$. -->
<!-- hint: Output harus menyala hanya untuk (OR=1, AND=0): bobot +1 dan -2 dengan bias -0.5 berhasil. -->
<!-- /exercise -->

<!-- quiz -->
1. Kapan aturan belajar perceptron mengubah bobot?
   - [ ] Setelah setiap contoh
   - [x] Hanya ketika sebuah contoh salah diklasifikasi (atau tepat di batas)
   - [ ] Hanya di akhir setiap epoch
   > Contoh yang benar tidak menyebabkan update, karena itulah aturannya berhenti berubah setelah data terpisah.
2. Apa yang dilakukan perceptron pada data yang tidak terpisah secara linear?
   - [ ] Konvergen ke garis terbaik yang mungkin
   - [x] Terus melakukan update selamanya tanpa tenang
   - [ ] Memunculkan error
   > Jaminan konvergensi butuh keterpisahan. Jika tidak, selalu ada kesalahan yang harus diperbaiki.
3. Mengapa satu perceptron tidak bisa menghitung XOR?
   - [x] Titik positif dan negatif XOR tidak bisa dipisahkan oleh satu garis lurus
   - [ ] XOR butuh bobot negatif
   - [ ] Fungsi undakan tidak bisa diturunkan
   > Yang positif di satu diagonal dan yang negatif di diagonal lain. Butuh dua garis, atau hidden layer.
4. Margin $\gamma$ yang lebih besar dalam batas kesalahan $(R/\gamma)^2$ berarti...
   - [ ] lebih banyak kesalahan sebelum konvergen
   - [x] lebih sedikit kesalahan sebelum konvergen
   - [ ] batasnya tidak berlaku lagi
   > Kelas yang terpisah jauh ditemukan dengan cepat; yang hampir bersentuhan bisa butuh banyak update.
<!-- /quiz -->
