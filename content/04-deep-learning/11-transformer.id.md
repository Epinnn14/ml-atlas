---
title: Transformer
summary: Arsitektur di balik model bahasa, penglihatan, dan audio modern. Embedding token ditambah posisi, tumpukan blok yang masing-masing berisi attention dan jaringan feed-forward yang dibungkus residual dan layer norm, serta varian decoder-only yang dipakai model bahasa besar.
---

## Gambaran besarnya

Transformer mengubah barisan token menjadi barisan vektor, memperhalus vektor setiap posisi lapisan demi lapisan memakai informasi dari posisi-posisi lain. Model asli tahun 2017 punya encoder dan decoder untuk penerjemahan. Kini bentuk yang paling umum adalah **decoder-only**: tumpukan blok identik dengan [attention](#/lesson/attention) kausal, dilatih untuk memprediksi token berikutnya ([model bahasa](#/lesson/language-models)). Model encoder-only (BERT) dipakai untuk klasifikasi dan embedding.

## Input: token dan posisi

Token ([tokenisasi](#/lesson/tokenization)) dipetakan ke vektor oleh tabel [embedding](#/lesson/word-embeddings). Attention sendiri buta terhadap urutan: acak posisinya dan setiap output teracak dengan cara yang sama. Jadi informasi posisi ditambahkan. Makalah aslinya memakai sinusoid tetap dengan frekuensi berbeda:

<!-- formula: Positional encoding sinusoidal -->
$$PE_{(p, 2i)} = \sin\!\Big(\frac{p}{10000^{2i/d}}\Big), \qquad PE_{(p, 2i+1)} = \cos\!\Big(\frac{p}{10000^{2i/d}}\Big)$$

Setiap pasangan dimensi adalah jam yang berputar dengan kecepatannya sendiri, dari cepat (setiap beberapa token) sampai sangat lambat, jadi setiap posisi mendapat pola yang unik dan selisih relatif bersesuaian dengan rotasi tetap. Model modern biasanya memakai **rotary position embedding** (RoPE), yang memutar query dan key menurut posisi sehingga skor attention bergantung pada jarak relatif, atau vektor posisi yang dipelajari.

## Bloknya

Setiap blok menerapkan dua sub-lapisan, masing-masing dibungkus [residual connection](#/lesson/initialization-normalization) dengan [layer normalisation](#/lesson/initialization-normalization). Dalam susunan **pre-norm** yang kini standar:

<!-- formula: Blok Transformer pre-norm -->
$$\begin{aligned}
\mathbf h &= \mathbf x + \operatorname{MHA}\big(\operatorname{LN}_1(\mathbf x)\big)\\
\mathbf y &= \mathbf h + \operatorname{FFN}\big(\operatorname{LN}_2(\mathbf h)\big)
\end{aligned}$$

- **Multi-head attention** mencampur informasi **antar posisi**.
- **Jaringan feed-forward** memproses **setiap posisi secara terpisah** dengan MLP dua lapis yang sama, biasanya 4 kali lebih lebar daripada model:

<!-- formula: Jaringan feed-forward per posisi -->
$$\operatorname{FFN}(\mathbf x) = W_2\,\operatorname{GELU}(W_1\mathbf x + \mathbf b_1) + \mathbf b_2$$

Model mental yang berguna: aliran residual $\mathbf x$ adalah memori kerja bersama; attention memindahkan informasi antar posisi, MLP mentransformasinya di tempat, dan setiap blok membaca dari aliran itu lalu menulis kembali. Sebagian besar parameter berada di MLP. Model terbaru memakai varian bergerbang (SwiGLU) dan RMSNorm, tetapi strukturnya sama.

<!-- viz: transformer-block -->

## Output

Setelah blok terakhir, layer norm akhir dan lapisan linear (sering berbagi bobot dengan embedding input) menghasilkan logit atas kosakata di setiap posisi; [softmax](#/lesson/softmax-regression) memberi sebaran token berikutnya. Pelatihan memakai cross-entropy di **setiap posisi sekaligus**: dengan causal mask, posisi $t$ memprediksi token $t+1$ dari token $1..t$, jadi satu barisan sepanjang $T$ menghasilkan $T$ contoh latih dalam satu lintasan paralel.

## Ukuran

Per blok, attention punya $4d^2$ bobot ($W_Q, W_K, W_V, W_O$) dan MLP $8d^2$ (dua matriks $d\times 4d$), total sekitar $12d^2$. Model dengan $L$ blok punya kira-kira

<!-- formula: Jumlah parameter Transformer -->
$$N \approx 12\,L\,d^2 + V d$$

parameter, dengan suku kedua berupa tabel embedding untuk kosakata berukuran $V$. GPT-2 small ($L = 12$, $d = 768$, $V \approx 50\,000$) memberi sekitar 124 juta.

<!-- exercise: posenc | Positional encoding sinusoidal -->
Tulis `positional_encoding(T, d)` yang mengembalikan matriks `(T, d)` dari rumus di atas (untuk `d` genap): kolom genap mendapat sinus, kolom ganjil kosinus, dengan indeks frekuensi `i` dipakai bersama oleh kolom `2i` dan `2i+1`.

~~~checks
posisi 0 adalah [0, 1, 0, 1, ...]
cocok dengan rumusnya untuk beberapa entri
nilainya di [-1, 1] dan setiap posisi mendapat vektor yang berbeda
setiap pasangan sin/cos punya panjang yang sama di setiap posisi
~~~
<!-- /exercise -->

<!-- exercise: block | Blok decoder -->
Tulis `decoder_block(X, p)` yang mengimplementasikan blok pre-norm dengan multi-head attention **kausal** dan jaringan feed-forward GELU. `p` adalah dict berisi `ln1_g, ln1_b, ln2_g, ln2_b` (shape `(d,)`), `Wq, Wk, Wv, Wo` (shape `(d, d)`), `W1 (d, 4d)`, `b1 (4d,)`, `W2 (4d, d)`, `b2 (d,)`, dan `n_heads`. Fungsi bantu `layer_norm`, `gelu`, dan `mha` sudah disediakan; kamu hanya merakit bloknya.

~~~checks
shape (T, d) tetap sama
dengan proyeksi output nol, kedua cabang residual menghilang
mengubah token terakhir tidak mengubah output sebelumnya
cocok dengan persamaan pre-norm
dengan attention dimatikan, setiap posisi diproses secara independen
~~~

<!-- hint: Sub-lapisan pertama: `h = X + mha(layer_norm(X, ...), ...)`. Kedua: `h + FFN(layer_norm(h, ...))`. -->
<!-- /exercise -->

<!-- quiz -->
1. Mengapa Transformer butuh informasi posisi sama sekali?
   - [x] Attention ekuivarian terhadap permutasi: tanpa posisi, mengacak token hanya mengacak output-nya
   - [ ] Agar tabel embedding lebih kecil
   - [ ] Karena layer norm menghapus urutan
   > Urutan penting bagi bahasa ("anjing menggigit orang"), jadi harus disisipkan secara eksplisit.
2. Di blok Transformer, bagian mana yang mencampur informasi antar posisi yang berbeda?
   - [x] Multi-head attention
   - [ ] Jaringan feed-forward
   - [ ] Layer normalisation
   > FFN bekerja pada setiap posisi secara independen; attention satu-satunya operasi lintas posisi.
3. Kira-kira berapa parameter satu blok dengan $d = 1024$?
   - [ ] Sekitar 1 juta
   - [x] Sekitar 12,6 juta ($12 d^2$)
   - [ ] Sekitar 1 miliar
   > $4d^2$ untuk attention ditambah $8d^2$ untuk MLP selebar 4× memberi $12 \times 1024^2 \approx 12.6$ juta.
4. Bagaimana model decoder-only mendapat $T$ contoh latih dari satu barisan berisi $T$ token dalam satu forward pass?
   - [ ] Menjalankan model $T$ kali
   - [x] Causal mask membuat setiap posisi bisa memprediksi token berikutnya hanya dari token sebelumnya, semuanya dihitung secara paralel
   - [ ] Menggandakan barisannya $T$ kali
   > Masking membuat prediksi setiap posisi sah, jadi semua $T$ loss dihitung sekaligus.
<!-- /quiz -->
