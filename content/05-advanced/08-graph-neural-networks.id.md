---
title: Graph neural network
summary: Belajar pada jaringan berbagai hal: molekul, peta jalan, graf sosial, transaksi. Message passing, konvolusi graf dengan adjacency yang dinormalkan, dan over-smoothing yang membatasi kedalaman.
---

## Data sebagai graf

Banyak dataset bukan tabel atau barisan melainkan **graf**: node dengan fitur, dihubungkan oleh edge. Atom dan ikatan, pengguna dan pertemanan, rekening dan transfer, makalah dan sitasi. Tugasnya meliputi mengklasifikasi node (apakah rekening ini penipuan?), memprediksi tautan (apakah pengguna-pengguna ini akan terhubung?), dan mengklasifikasi graf utuh (apakah molekul ini beracun?).

Graf dengan $n$ node digambarkan oleh **matriks adjacency** $A$ ($A_{ij} = 1$ jika $i$ dan $j$ terhubung) dan matriks fitur node $X$ ber-shape $(n, d)$. **Derajat** sebuah node adalah banyaknya tetangga, $d_i = \sum_jA_{ij}$.

Model untuk graf tidak boleh bergantung pada urutan sembarang penomoran node: memberi label ulang pada node seharusnya hanya memberi label ulang pada output (**ekuivariansi permutasi**). Hal ini menutup kemungkinan meratakan $A$ menjadi masukan MLP biasa.

## Message passing

Graph neural network memperbarui representasi setiap node dengan menggabungkan keadaannya sendiri dengan **pesan** yang dikumpulkan dari tetangganya, memakai fungsi yang dipelajari yang sama di mana-mana:

<!-- formula: Message passing -->
$$\mathbf h_i^{(l+1)} = \phi\Big(\mathbf h_i^{(l)},\ \bigoplus_{j\in\mathcal N(i)}\psi\big(\mathbf h_i^{(l)}, \mathbf h_j^{(l)}\big)\Big)$$

dengan $\bigoplus$ agregasi yang invarian terhadap permutasi seperti jumlah, rata-rata, atau maksimum. Setelah $L$ lapisan setiap node punya informasi dari lingkungan $L$ lompatannya. Untuk tugas tingkat graf, gabungkan semua representasi node (jumlah atau rata-rata) menjadi satu vektor.

<!-- viz: message-passing -->

## Graph convolutional network

Lapisan GCN adalah contoh paling sederhana: rata-ratakan atas lingkungan (termasuk node itu sendiri) dengan normalisasi simetris, lalu terapkan pemetaan linear bersama dan non-linearitas:

<!-- formula: Lapisan GCN -->
$$H^{(l+1)} = \sigma\big(\hat A\,H^{(l)}W^{(l)}\big), \qquad \hat A = \tilde D^{-1/2}\tilde A\,\tilde D^{-1/2}, \quad \tilde A = A + I$$

$\tilde D$ adalah matriks derajat diagonal dari $\tilde A$. Menambahkan self-loop mempertahankan fitur node itu sendiri; normalisasinya mencegah node berderajat tinggi menghasilkan jumlah yang sangat besar dan memberi entri $\hat A_{ij} = 1/\sqrt{\tilde d_i\tilde d_j}$ untuk node yang terhubung. Seperti [konvolusi](#/lesson/cnn), himpunan bobot kecil yang sama dipakai bersama di seluruh graf.

Lapisan populer lainnya: **GraphSAGE** mengambil sampel tetangga dan menyambung ringkasan diri dan tetangga, sanggup menangani graf yang sangat besar; **GAT** mempelajari bobot [attention](#/lesson/attention) atas tetangga alih-alih bobot tetap. [Transformer](#/lesson/transformer) sebenarnya adalah GNN pada graf yang terhubung penuh.

## Over-smoothing dan batasan lain

Setiap lapisan GCN adalah sebentuk perata-rataan. Tumpuk banyak dan representasi setiap node konvergen ke vektor yang sama, menghapus perbedaan yang kamu butuhkan: **over-smoothing**. Karena itu sebagian besar GNN hanya memakai 2–4 lapisan, dengan residual connection jika lebih dalam. Batasan lain: message passing tidak bisa membedakan beberapa graf yang strukturnya berbeda, dan informasi dari node yang jauh terjepit melalui leher botol ("over-squashing").

<!-- exercise: norm-adj | Adjacency yang dinormalkan -->
Tulis `normalised_adjacency(A)` yang mengembalikan $\tilde D^{-1/2}(A + I)\tilde D^{-1/2}$ untuk matriks adjacency 0/1 yang simetris.

~~~checks
entrinya 1 / sqrt(d_i d_j) dengan self-loop ikut dihitung
hasilnya simetris
nilai eigennya berada di (-1, 1], jadi penerapan berulang tetap terbatas
~~~

<!-- hint: Kalikan di kedua sisi dengan broadcasting: `inv_sqrt[:, None] * At * inv_sqrt[None, :]`. -->
<!-- /exercise -->

<!-- exercise: gcn | GCN dua lapis -->
Tulis `gcn_forward(A_hat, X, W1, W2)` yang menghitung `softmax(A_hat @ relu(A_hat @ X @ W1) @ W2)` per baris (softmax yang stabil), classifier node dua lapis yang standar.

~~~checks
baris output adalah sebaran probabilitas
cocok dengan rumus dua lapis
memberi label ulang pada node memberi label ulang pada output
dua lapisan hanya menjangkau dua lompatan: komponen {0,1,2} dan {3,4,5} tidak saling memengaruhi
~~~
<!-- /exercise -->

<!-- quiz -->
1. Mengapa kamu tidak bisa mengklasifikasi graf dengan meratakan matriks adjacency menjadi vektor untuk MLP biasa?
   - [x] Penomoran node itu sembarang, jadi graf yang sama akan memberi input dan output berbeda bergantung pada cara node diberi label
   - [ ] Matriks adjacency terlalu sparse untuk disimpan
   - [ ] MLP tidak bisa menerima input biner
   > Model graf harus ekuivarian terhadap permutasi (tugas node) atau invarian (tugas graf).
2. Setelah 3 lapisan message passing, informasi apa yang bisa dimuat representasi sebuah node?
   - [ ] Hanya fiturnya sendiri
   - [x] Informasi dari node yang berjarak sampai 3 lompatan
   - [ ] Informasi dari seluruh graf, selalu
   > Setiap lapisan memperluas receptive field sebanyak satu lompatan.
3. Mengapa self-loop ditambahkan ke matriks adjacency di GCN?
   - [ ] Agar matriksnya punya invers
   - [x] Agar fitur node itu sendiri ikut dalam update-nya, bukan hanya fitur tetangganya
   - [ ] Untuk menggandakan derajat setiap node
   > Tanpa self-loop, representasi baru sebuah node akan mengabaikan keadaannya sendiri sebelumnya.
4. GCN 20 lapis bekerja lebih buruk daripada yang 2 lapis, dan semua embedding node tampak mirip. Apa nama gejala ini?
   - [ ] Overfitting
   - [x] Over-smoothing
   - [ ] Attention yang menghilang
   > Perata-rataan lingkungan yang berulang membuat semua representasi konvergen.
<!-- /quiz -->
