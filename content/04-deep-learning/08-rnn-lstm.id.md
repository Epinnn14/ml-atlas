---
title: Jaringan rekuren dan LSTM
summary: Memproses barisan satu langkah setiap kali dengan hidden state yang membawa ingatan. Rekurensi RNN, backpropagation through time dan gradiennya yang menghilang, serta sel LSTM dan GRU bergerbang yang memperbaikinya.
---

## Jaringan dengan ingatan

Teks, ucapan, pembacaan sensor, dan penjualan adalah barisan, dan panjangnya bervariasi. **Jaringan saraf rekuren** membaca satu elemen $\mathbf x_t$ setiap kali dan memperbarui hidden state $\mathbf h_t$ yang meringkas semua yang sudah dilihat, memakai **bobot yang sama** di setiap langkah:

<!-- formula: Rekurensi RNN -->
$$\mathbf h_t = \tanh\big(W_{xh}\mathbf x_t + W_{hh}\mathbf h_{t-1} + \mathbf b_h\big), \qquad \mathbf y_t = W_{hy}\mathbf h_t + \mathbf b_y$$

Bergantung pada tugasnya, kamu membaca output di setiap langkah (menandai setiap kata), hanya yang terakhir (mengklasifikasi ulasan), atau memasukkan output kembali untuk menghasilkan barisan (encoder–decoder untuk penerjemahan).

## Backpropagation through time

Bentangkan rekurensinya sepanjang $T$ langkah dan kamu mendapat jaringan feed-forward yang dalam dengan bobot bersama; backpropagation melaluinya disebut **BPTT**. Gradien yang mengalir dari langkah $T$ kembali ke langkah $t$ dikalikan dengan Jacobian $\partial\mathbf h_k/\partial\mathbf h_{k-1} = \operatorname{diag}(1 - \mathbf h_k^2)\,W_{hh}$ sekali per langkah:

<!-- formula: Gradien sepanjang waktu -->
$$\frac{\partial\mathbf h_T}{\partial\mathbf h_t} = \prod_{k=t+1}^{T}\operatorname{diag}(1 - \mathbf h_k^2)\,W_{hh}$$

Hasil kali banyak matriks menyusut atau tumbuh secara eksponensial, bergantung pada apakah nilai singular terbesar $W_{hh}$ di bawah atau di atas 1. Gradien yang **meledak** dijinakkan dengan clipping gradien. Gradien yang **menghilang** lebih buruk: jaringan tidak bisa mempelajari bahwa sebuah kata 50 langkah lalu itu penting. Dalam praktik RNN biasa mengingat sekitar 10–20 langkah.

## LSTM

Sel **long short-term memory** menambahkan **cell state** terpisah $\mathbf c_t$ yang diperbarui secara aditif dan dikendalikan oleh gerbang (gate), vektor bernilai sigmoid antara 0 dan 1:

<!-- formula: Sel LSTM -->
$$\begin{aligned}
\mathbf f_t &= \sigma(W_f[\mathbf h_{t-1}, \mathbf x_t] + \mathbf b_f) &&\text{forget gate}\\
\mathbf i_t &= \sigma(W_i[\mathbf h_{t-1}, \mathbf x_t] + \mathbf b_i) &&\text{input gate}\\
\mathbf o_t &= \sigma(W_o[\mathbf h_{t-1}, \mathbf x_t] + \mathbf b_o) &&\text{output gate}\\
\tilde{\mathbf c}_t &= \tanh(W_c[\mathbf h_{t-1}, \mathbf x_t] + \mathbf b_c) &&\text{kandidat}\\
\mathbf c_t &= \mathbf f_t\odot\mathbf c_{t-1} + \mathbf i_t\odot\tilde{\mathbf c}_t\\
\mathbf h_t &= \mathbf o_t\odot\tanh(\mathbf c_t)
\end{aligned}$$

dengan $[\mathbf h, \mathbf x]$ berupa penyambungan. Ketika forget gate mendekati 1 dan input gate mendekati 0, cell state lewat tanpa perubahan dan begitu pula gradiennya: jalan tol informasi sepanjang waktu, gagasan yang sama dengan [residual connection](#/lesson/initialization-normalization). Menginisialisasi bias forget gate sekitar 1 membantu sel mengingat sejak awal.

**GRU** menggabungkan forget gate dan input gate menjadi satu update gate dan membuang cell state yang terpisah. Parameternya lebih sedikit dan sering bekerja kira-kira sama baiknya.

<!-- viz: unrolled-rnn -->

## Posisi jaringan rekuren saat ini

LSTM mendominasi pengenalan ucapan, penerjemahan, dan pemodelan bahasa sampai sekitar 2017. Kelemahannya adalah perhitungan berurutan: langkah $t$ harus menunggu langkah $t-1$, yang menyia-nyiakan perangkat keras paralel. [Attention](#/lesson/attention) dan [Transformer](#/lesson/transformer) memproses semua posisi sekaligus dan menghubungkan posisi yang berjauhan secara langsung, jadi keduanya menggantikan RNN untuk sebagian besar tugas barisan berskala besar. Gagasan rekuren tetap hidup dalam model barisan modern yang efisien (state space model) yang menggabungkan pelatihan paralel yang cepat dengan inferensi langkah demi langkah bermemori konstan.

<!-- exercise: rnn-forward | RNN atas sebuah barisan -->
Tulis `rnn_forward(X, Wxh, Whh, bh, h0)` untuk barisan `X` ber-shape `(T, d)`. Terapkan rekurensinya langkah demi langkah dan kembalikan semua hidden state sebagai array ber-shape `(T, h)`.

~~~checks
mengembalikan satu hidden state per langkah
state pertama memakai h0
setiap state mengikuti dari state sebelumnya
mengubah input terakhir tidak mengubah state-state sebelumnya
~~~
<!-- /exercise -->

<!-- exercise: lstm-cell | Satu langkah LSTM -->
Tulis `lstm_step(x, h_prev, c_prev, W, b)`. `W` ber-shape `(4h, h + d)` dan `b` ber-shape `(4h,)`: satu matriks untuk keempat gerbang yang diterapkan pada penyambungan `[h_prev, x]`. Pecah hasilnya menjadi empat potongan berukuran `h` dengan urutan **forget, input, output, kandidat**, terapkan aktivasi gerbangnya, lalu kembalikan `(h, c)`.

~~~checks
mengikuti persamaan gerbangnya
forget gate terbuka dan input gate tertutup: cell state lewat begitu saja
forget gate tertutup dan input gate tertutup: sel kembali ke nol
hidden state tetap di (-1, 1)
~~~

<!-- hint: Hitung `z = W @ np.concatenate([h_prev, x]) + b` sekali, lalu potong menjadi empat gerbang. -->
<!-- /exercise -->

<!-- quiz -->
1. Mengapa RNN biasa kesulitan memakai informasi dari 100 langkah sebelumnya?
   - [ ] Parameternya terlalu sedikit
   - [x] Gradien dikalikan dengan Jacobian di setiap langkah dan biasanya menyusut secara eksponensial
   - [ ] Hidden state-nya diatur ulang setiap 10 langkah
   > Gradien yang menghilang sepanjang waktu berarti input yang jauh hampir tidak memengaruhi update bobot.
2. Apa yang membuat LSTM bisa membawa informasi dalam rentang panjang?
   - [x] Cell state yang diperbarui secara aditif, yang lewat tanpa perubahan ketika forget gate mendekati 1
   - [ ] Hidden state yang lebih besar
   - [ ] Memakai ReLU alih-alih tanh
   > Jalur aditif menghindari perkalian berulang dengan matriks bobot, jadi gradien bertahan.
3. Melatih RNN sesekali menghasilkan lonjakan loss yang sangat besar dan `nan`. Apa perbaikan standarnya?
   - [ ] Buang aktivasi tanh
   - [x] Clip norma gradien
   - [ ] Pakai hidden state yang lebih kecil
   > Gradien yang meledak dibatasi dengan menskalakan ulang gradien setiap kali normanya melewati ambang.
4. Mengapa Transformer menggantikan RNN untuk pemodelan bahasa berskala besar?
   - [ ] RNN tidak bisa memodelkan barisan
   - [x] RNN harus memproses posisi satu demi satu, sedangkan attention menangani semua posisi secara paralel dan menghubungkan yang berjauhan secara langsung
   - [ ] Transformer tidak punya parameter yang perlu dilatih
   > Pelatihan paralel di perangkat keras modern dan koneksi jarak jauh yang langsung menjadi penentu.
<!-- /quiz -->
