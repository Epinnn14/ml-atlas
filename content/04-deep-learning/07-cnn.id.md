---
title: Jaringan konvolusi
summary: Jaringan yang dibuat untuk gambar. Konvolusi sebagai filter kecil yang bergeser dengan bobot bersama, padding dan stride, pooling, receptive field, dan pola arsitektur di balik classifier gambar.
---

## Mengapa bukan MLP biasa untuk gambar

Gambar berwarna 224×224 punya 150 528 angka. Lapisan pertama fully connected dengan 1000 unit akan butuh 150 juta bobot, dan harus belajar secara terpisah bahwa telinga kucing tampak sama di pojok kiri atas dan pojok kanan bawah. Gambar punya dua sifat yang sebaiknya dimanfaatkan lapisan yang lebih baik:

- **Lokalitas**: piksel yang berdekatan saling berhubungan; yang berjauhan jauh lebih sedikit.
- **Ekuivariansi translasi**: sebuah pola bermakna sama di mana pun ia muncul.

## Konvolusi

Lapisan konvolusi menggeser **kernel** (filter) bobot yang kecil, misalnya 3×3, di atas gambar dan menghitung jumlah berbobot di setiap posisi:

<!-- formula: Konvolusi 2-D (cross-correlation) -->
$$Y[i, j] = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1} K[u, v]\; X[i + u,\, j + v] + b$$

(Library deep learning menghitung cross-correlation ini dan menyebutnya konvolusi; konvolusi sejati membalik kernelnya, yang tidak berpengaruh ketika kernelnya dipelajari.) Bobot yang sedikit itu dipakai di setiap posisi: **berbagi bobot** (weight sharing). Kernel 3×3 punya 9 bobot berapa pun ukuran gambarnya. Hasilnya adalah **feature map** yang bernilai besar di tempat potongan lokalnya cocok dengan pola kernel: tepi, sudut, tekstur.

Lapisan sungguhan punya banyak channel input (merah, hijau, biru, atau map dari lapisan sebelumnya) dan banyak channel output. Setiap channel output punya kernel ber-shape $C_{\text{in}}\times k\times k$, jadi lapisannya punya $C_{\text{out}}(C_{\text{in}}k^2 + 1)$ parameter.

<!-- viz: convolution -->

## Padding dan stride

Tanpa padding, kernel $k\times k$ menyusutkan map sebesar $k - 1$. **Padding** menambahkan bingkai berisi nol untuk menjaga ukurannya (padding "same" $p = (k-1)/2$ untuk $k$ ganjil). **Stride** $s$ menggeser kernel $s$ piksel setiap kali, memperkecil output. Untuk ukuran input $n$:

<!-- formula: Ukuran output konvolusi -->
$$n_{\text{out}} = \left\lfloor\frac{n + 2p - k}{s}\right\rfloor + 1$$

## Pooling

**Max pooling** mengambil nilai maksimum atas jendela kecil, biasanya 2×2 dengan stride 2, membuat lebar dan tinggi menjadi separuh. Pooling membuat representasinya lebih kecil dan sedikit toleran terhadap pergeseran kecil. Banyak jaringan modern memakai konvolusi ber-stride sebagai gantinya, dan diakhiri dengan **global average pooling** atas setiap channel sebelum classifier akhir.

## Receptive field dan hierarki

Setiap unit melihat sepotong input yang disebut **receptive field**-nya. Menumpuk lapisan memperbesarnya: dua lapisan 3×3 melihat 5×5, tiga melihat 7×7, dan pooling melipatgandakan pertumbuhannya. Jadi lapisan awal mendeteksi tepi, lapisan tengah menggabungkannya menjadi tekstur dan bagian, lapisan akhir merespons objek utuh. Classifier yang umum mengulang blok *konvolusi → normalisasi → ReLU*, membuat resolusi separuh dan channel dua kali lipat di setiap tahap, lalu melakukan pooling global dan menerapkan lapisan linear dengan [softmax](#/lesson/softmax-regression). ResNet menambahkan [residual connection](#/lesson/initialization-normalization) agar bisa sangat dalam.

Konvolusi juga bekerja pada sinyal 1-D (audio, deret waktu, teks) dan volume 3-D (video, pindaian medis). Vision Transformer, yang menerapkan [attention](#/lesson/attention) pada potongan-potongan gambar, kini bersaing dengan CNN pada dataset besar, tetapi asumsi bawaan konvolusi membuatnya lebih hemat data.

<!-- exercise: conv2d | Konvolusi 2-D -->
Tulis `conv2d(X, K, stride=1, pad=0)` untuk gambar satu channel `X` (array 2-D) dan kernel `K` (2-D), yang menghitung rumus cross-correlation di atas dengan zero padding dan stride, tanpa bias. Kembalikan feature map output-nya. Loop atas posisi output tidak masalah.

~~~checks
tanpa padding, stride 1: output menyusut sebesar k - 1
pad 1 dengan kernel 3x3 menjaga ukurannya
stride 2 mengikuti rumus ukuran output
detektor tepi vertikal hanya merespons di tepinya
menggeser input menggeser output
~~~

<!-- hint: Lakukan padding dulu dengan `np.pad(X, pad)`, hitung ukuran output dengan rumusnya, lalu untuk setiap sel output kalikan potongan yang bersesuaian dengan kernel dan jumlahkan. -->
<!-- /exercise -->

<!-- exercise: maxpool | Max pooling dan jumlah parameter -->
Tulis `max_pool(X, size=2)` yang mengambil maksimum atas jendela `size`×`size` yang tidak tumpang tindih dari array 2-D (buang baris dan kolom sisa yang tidak memenuhi satu jendela). Lalu tulis `conv_params(c_in, c_out, k)` yang mengembalikan banyaknya bobot ditambah bias dari sebuah lapisan konvolusi.

~~~checks
max pooling 2x2 pada grid 4x4
input 5x7 menghasilkan output 2x3
ukuran jendela 3
3 -> 64 channel dengan kernel 3x3 punya 1792 parameter
~~~

<!-- hint: Ubah bentuknya menjadi `(H, size, W, size)` lalu ambil maksimum atas axis 1 dan 3. -->
<!-- /exercise -->

<!-- quiz -->
1. Input 32×32 melewati konvolusi 5×5 dengan padding 0 dan stride 1. Berapa ukuran output-nya?
   - [ ] 32×32
   - [x] 28×28
   - [ ] 27×27
   > $(32 + 0 - 5)/1 + 1 = 28$.
2. Apa yang didapat lapisan konvolusi dari berbagi bobot?
   - [x] Jauh lebih sedikit parameter, dan detektor yang sama diterapkan di setiap posisi
   - [ ] Invariansi terhadap rotasi
   - [ ] Gradient descent yang lebih cepat
   > Satu kernel kecil menggantikan bobot terpisah untuk setiap pasangan piksel input–output.
3. Seberapa besar receptive field sebuah unit setelah tiga konvolusi 3×3 bertumpuk dengan stride 1?
   - [ ] 3×3
   - [ ] 9×9
   - [x] 7×7
   > Setiap lapisan 3×3 tambahan menambah 2 piksel: 3, 5, 7.
4. Berapa parameter konvolusi dari 16 ke 32 channel dengan kernel 3×3, termasuk bias?
   - [ ] 4 608
   - [x] 4 640
   - [ ] 288
   > $32 \times (16\cdot 9 + 1) = 4640$.
<!-- /quiz -->
