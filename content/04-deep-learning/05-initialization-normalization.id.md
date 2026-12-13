---
title: Inisialisasi, normalisasi, dan residual
summary: Mengapa jaringan dalam dulu menolak dilatih: sinyal yang menghilang atau meledak seiring kedalaman. Inisialisasi Xavier dan He, batch dan layer normalisation, dan residual connection yang membuat jaringan sangat dalam menjadi hal biasa.
---

## Sinyal melalui banyak lapisan

Dorong sebuah input melalui $L$ lapisan. Jika setiap lapisan mengalikan ukuran khas aktivasi dengan faktor $a$, output-nya diskalakan dengan $a^L$. Dengan $a = 0.9$ dan 50 lapisan hasilnya $0.005$; dengan $a = 1.1$ hasilnya $117$. Hal yang sama terjadi pada gradien dalam perjalanan kembali. Gradien yang **menghilang** (vanishing) membuat lapisan awal tidak terlatih; gradien yang **meledak** (exploding) menghasilkan `nan`. Tiga alat menjaga skalanya dekat dengan 1: inisialisasi yang hati-hati, lapisan normalisasi, dan residual connection.

## Inisialisasi yang menjaga varians

Untuk lapisan $\mathbf z = W\mathbf x$ dengan $n_{\text{in}}$ input, bobot independen berata-rata nol dengan varians $\sigma^2_w$, dan input dengan varians $\sigma_x^2$:

<!-- formula: Varians melalui lapisan linear -->
$$\operatorname{Var}[z_j] = n_{\text{in}}\,\sigma_w^2\,\sigma_x^2$$

Untuk menjaga varians tidak berubah, pilih $\sigma_w^2 = 1/n_{\text{in}}$. Menyesuaikannya dengan aktivasi menghasilkan dua skema standar:

<!-- formula: Inisialisasi Xavier dan He -->
$$\text{Xavier (tanh, sigmoid): } \sigma_w^2 = \frac{2}{n_{\text{in}} + n_{\text{out}}}, \qquad \text{He (ReLU): } \sigma_w^2 = \frac{2}{n_{\text{in}}}$$

Inisialisasi He punya faktor tambahan 2 karena ReLU menolkan setengah input-nya, membuat momen keduanya separuh. Bias biasanya dimulai dari nol.

<!-- viz: init-depth -->

## Batch normalisation

Alih-alih berharap skalanya tetap benar, **normalkan** saja. Batch norm menstandarkan setiap fitur atas mini-batch, lalu membiarkan jaringan menskalakannya ulang dengan parameter yang dipelajari $\gamma$ dan $\beta$:

<!-- formula: Batch normalisation -->
$$\hat x_{ij} = \frac{x_{ij} - \mu_j}{\sqrt{\sigma_j^2 + \epsilon}}, \qquad y_{ij} = \gamma_j\hat x_{ij} + \beta_j$$

dengan $\mu_j, \sigma_j^2$ rata-rata dan varians fitur $j$ atas batch. Batch norm memungkinkan learning rate yang jauh lebih besar dan membuat pelatihan kurang peka terhadap inisialisasi. Komplikasinya: saat tes mungkin hanya ada satu contoh, jadi statistik batch tidak ada. Selama pelatihan, simpan **rata-rata berjalan** dari $\mu$ dan $\sigma^2$, dan pakai keduanya saat inferensi. Lupa beralih ke mode inferensi (`model.eval()`) adalah bug klasik. Batch norm juga berperilaku buruk dengan batch yang sangat kecil.

## Layer normalisation

**Layer norm** menormalkan setiap contoh atas fitur-fiturnya sendiri alih-alih atas batch:

<!-- formula: Layer normalisation -->
$$\hat x_{ij} = \frac{x_{ij} - \mu_i}{\sqrt{\sigma_i^2 + \epsilon}}, \quad \mu_i = \frac1d\sum_j x_{ij}, \quad \sigma_i^2 = \frac1d\sum_j (x_{ij}-\mu_i)^2$$

diikuti $\gamma, \beta$ yang dipelajari seperti tadi. Layer norm tidak butuh statistik batch, jadi pelatihan dan inferensi berperilaku sama, dan bekerja untuk barisan sepanjang apa pun. Karena itulah [Transformer](#/lesson/transformer) memakai layer norm (atau varian sederhananya, RMSNorm, yang melewatkan rata-rata). Jaringan konvolusi untuk gambar kebanyakan memakai batch norm.

## Residual connection

**Blok residual** menambahkan input-nya ke output-nya:

<!-- formula: Blok residual -->
$$\mathbf y = \mathbf x + F(\mathbf x)$$

Jika sebuah blok tidak berguna, ia bisa mempelajari $F \approx 0$ dan meneruskan input-nya tanpa perubahan, jadi menambah lapisan tidak bisa membuat jaringan jauh lebih buruk. Dalam perjalanan kembali, gradien punya jalur langsung melalui identitas: $\partial\mathbf y/\partial\mathbf x = I + \partial F/\partial\mathbf x$, jadi tidak harus melewati bobot setiap lapisan. Residual network (ResNet, 2015) melatih 150+ lapisan ketika jaringan biasa dengan 30 lapisan lebih buruk daripada yang dangkal. Setiap lapisan Transformer punya dua residual connection.

<!-- exercise: layernorm | Layer normalisation -->
Tulis `layer_norm(X, gamma, beta, eps=1e-5)` yang menormalkan setiap **baris** `X` (shape `(n, d)`) atas `d` fiturnya memakai varians bias, lalu menerapkan `gamma` dan `beta` (shape `(d,)`).

~~~checks
dengan gamma = 1 dan beta = 0 setiap baris punya rata-rata 0 dan std sekitar 1
gamma dan beta menskalakan dan menggeser setiap fitur
setiap baris dinormalkan sendiri (ukuran batch tidak berpengaruh)
menskalakan dan menggeser sebuah baris input tidak mengubah output
~~~
<!-- /exercise -->

<!-- exercise: batchnorm | Batch norm dengan statistik berjalan -->
Lengkapi `BatchNorm(d, momentum=0.1, eps=1e-5)`. Di `forward(X, training)`: saat pelatihan, normalkan dengan rata-rata batch dan varians bias setiap kolom, lalu perbarui `self.running_mean = (1 - momentum) * running_mean + momentum * batch_mean` (sama untuk `running_var`, memakai varians **bias** batch demi kesederhanaan). Saat bukan pelatihan, normalkan dengan statistik berjalan. Terapkan `gamma` (awal satu) dan `beta` (awal nol).

~~~checks
dalam mode latih setiap kolom output punya rata-rata 0 dan std 1
satu langkah latih menggeser statistik berjalan 10% ke arah statistik batch
dalam mode evaluasi satu contoh tetap bekerja dan memakai statistik berjalan
mode evaluasi tidak menyentuh statistik berjalan
~~~

<!-- hint: Bercabang menurut `training`: statistik batch ditambah update berjalan, atau statistik berjalan yang tersimpan. -->
<!-- /exercise -->

<!-- quiz -->
1. Jaringan ReLU 40 lapis yang diinisialisasi dengan bobot bersimpangan baku 0.01 sama sekali tidak belajar. Apa penyebab yang mungkin?
   - [x] Aktivasi dan gradien menyusut di setiap lapisan dan menghilang; pakai inisialisasi He
   - [ ] Learning rate-nya terlalu tinggi
   - [ ] ReLU tidak bisa dipakai di jaringan dalam
   > Dengan bobot sekecil itu, setiap lapisan menskalakan sinyal jauh di bawah 1, jadi setelah 40 lapisan hampir tidak ada yang tersisa.
2. Modelmu bagus saat pelatihan tetapi kacau ketika memprediksi satu gambar setiap kali. Model itu memakai batch norm. Apa bug yang mungkin?
   - [ ] Batch norm tidak bisa dipakai untuk gambar
   - [x] Model masih dalam mode latih, jadi menormalkan setiap gambar tunggal dengan statistiknya sendiri alih-alih rata-rata berjalan
   - [ ] Rata-rata berjalannya terlalu akurat
   > Beralihlah ke mode inferensi agar rata-rata dan varians berjalan yang tersimpan yang dipakai.
3. Mengapa Transformer memakai layer norm alih-alih batch norm?
   - [x] Layer norm menormalkan setiap contoh sendiri, jadi tidak bergantung pada ukuran batch atau padding dan berperilaku sama saat pelatihan dan inferensi
   - [ ] Layer norm satu-satunya normalisasi yang punya parameter yang dipelajari
   - [ ] Batch norm secara definisi tidak bekerja dengan attention
   > Barisan bervariasi panjangnya dan statistik batch atas token itu canggung; normalisasi per contoh menghindari hal itu.
4. Bagaimana residual connection membantu gradien?
   - [ ] Menghilangkan kebutuhan akan optimizer
   - [x] Jalur identitas memberi gradien rute kembali yang tidak menyusut melalui bobot setiap lapisan
   - [ ] Menggandakan learning rate
   > $\partial(\mathbf x + F(\mathbf x))/\partial\mathbf x = I + \partial F/\partial\mathbf x$ selalu memuat identitas.
<!-- /quiz -->
