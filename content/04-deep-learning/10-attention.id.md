---
title: Attention
summary: Biarkan setiap posisi melihat setiap posisi lain dan memutuskan apa yang relevan. Query, key, dan value, scaled dot-product attention, mask, dan multi-head attention, operasi inti Transformer.
---

## Pencarian yang lunak

Dictionary Python mengembalikan value yang key-nya persis sama dengan query. **Attention** adalah versi yang lunak dan bisa diturunkan: bandingkan query dengan setiap key, ubah kemiripannya menjadi bobot dengan [softmax](#/lesson/softmax-regression), lalu kembalikan rata-rata berbobot dari value-value. Tidak ada yang dicari secara tepat; semuanya menyumbang sebanding dengan relevansinya.

Untuk sebuah barisan, setiap posisi menghasilkan tiga vektor dari embedding-nya $\mathbf x_i$ dengan matriks yang dipelajari:

<!-- formula: Query, key, dan value -->
$$\mathbf q_i = W_Q\mathbf x_i, \qquad \mathbf k_i = W_K\mathbf x_i, \qquad \mathbf v_i = W_V\mathbf x_i$$

Query menyatakan apa yang dicari posisi ini, key menyatakan apa yang ditawarkannya kepada yang lain, value menyatakan apa yang diteruskannya ketika dipilih.

## Scaled dot-product attention

Dengan menumpuk semua posisi sebagai baris, $Q$ dan $K$ ber-shape $(T, d_k)$ dan $V$ ber-shape $(T, d_v)$:

<!-- formula: Scaled dot-product attention -->
$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

$QK^\top$ adalah matriks $T\times T$ berisi skor query–key. Setiap baris melewati softmax, memberi **bobot attention** satu posisi atas semua posisi, lalu mengalikan $V$. Output di setiap posisi adalah campuran value setiap posisi yang bergantung pada konteks. Dalam "the animal didn't cross the street because **it** was too tired", baris untuk *it* bisa menaruh sebagian besar bobot pada *animal*.

**Mengapa dibagi $\sqrt{d_k}$?** Jika entri query dan key bervarians satu, hasil kali titiknya bervarians $d_k$. Skor yang besar mendorong softmax ke rezim hampir one-hot tempat gradien menghilang. Membagi dengan $\sqrt{d_k}$ menjaga skornya bervarians satu.

<!-- viz: attention -->

## Mask

- **Causal mask** mencegah posisi $i$ memperhatikan posisi sesudahnya $j > i$, yang dibutuhkan ketika memprediksi token berikutnya: tetapkan skor-skor itu menjadi $-\infty$ sebelum softmax, sehingga bobotnya menjadi tepat nol.
- **Padding mask** menyembunyikan token padding yang ditambahkan agar barisan dalam satu batch sama panjang.

## Multi-head attention

Satu softmax menghasilkan satu pembobotan per posisi, tetapi sebuah kata mungkin perlu memperhatikan subjeknya untuk satu tujuan dan kata sifat di dekatnya untuk tujuan lain. **Multi-head attention** menjalankan $h$ attention secara paralel, masing-masing pada proyeksi berdimensi lebih rendah ($d_k = d/h$), lalu menyambung hasilnya dan mencampurnya dengan matriks output $W_O$:

<!-- formula: Multi-head attention -->
$$\operatorname{MHA}(X) = \operatorname{concat}(\text{head}_1, \dots, \text{head}_h)\,W_O, \quad \text{head}_j = \operatorname{Attention}(XW_Q^{j}, XW_K^{j}, XW_V^{j})$$

Biayanya kira-kira sama dengan satu head selebar penuh. Head yang berbeda mempelajari pola yang berbeda: head token sebelumnya, head yang melacak sintaks, head yang menyalin.

## Self-attention dan cross-attention

Ketika $Q$, $K$, dan $V$ semuanya berasal dari barisan yang sama, itulah **self-attention**. Dalam **cross-attention** query berasal dari satu barisan dan key serta value dari barisan lain, misalnya decoder penerjemahan yang memperhatikan kalimat sumber yang sudah dikodekan, atau model gambar yang memperhatikan prompt teks.

## Biaya

Attention membandingkan setiap pasangan posisi: waktu dan memori tumbuh sebesar $O(T^2)$ terhadap panjang barisan. Itulah hambatan utama untuk dokumen panjang, dan alasan adanya kernel yang hemat memori (FlashAttention), attention jendela geser dan sparse, serta caching key dan value selama pembangkitan ([model bahasa](#/lesson/language-models)).

<!-- exercise: sdpa | Scaled dot-product attention -->
Tulis `attention(Q, K, V, mask=None)` yang mengembalikan `(output, weights)`. `mask` adalah array boolean opsional ber-shape `(T_q, T_k)` yang bernilai `True` di tempat attention **diizinkan**; skor yang tidak diizinkan menjadi `-inf` sebelum softmax yang stabil secara numerik atas axis terakhir. Tulis juga `causal_mask(T)` yang mengembalikan mask boolean segitiga bawah `(T, T)`.

~~~checks
output berukuran (T, dv) dan setiap baris bobot berjumlah satu
sama dengan softmax(Q K^T / sqrt(dk)) V
dengan causal mask, posisi i mengabaikan posisi sesudahnya
di bawah causal mask, posisi pertama hanya bisa memperhatikan dirinya sendiri
query yang sangat cocok dengan satu key mengambil value key itu
~~~

<!-- hint: `np.where(mask, scores, -np.inf)` memblokir posisi yang tidak diizinkan; mengurangi maksimum baris menjaga softmax tetap stabil. -->
<!-- /exercise -->

<!-- exercise: mha | Multi-head self-attention -->
Tulis `multi_head(X, Wq, Wk, Wv, Wo, n_heads, mask=None)`. Proyeksikan `X` (shape `(T, d)`) dengan matriks `(d, d)` `Wq, Wk, Wv`, pecah dimensi terakhir menjadi `n_heads` head berukuran `d // n_heads` (head `j` memakai kolom `j*dh:(j+1)*dh`), jalankan `attention` yang disediakan pada setiap head, sambung output head-head secara berurutan, lalu kalikan dengan `Wo`.

~~~checks
output punya shape yang sama dengan input
dengan satu head hasilnya attention biasa diikuti Wo
head 2 hanya melihat potongannya sendiri dari Q, K, V
mask-nya sampai ke setiap head
~~~
<!-- /exercise -->

<!-- quiz -->
1. Mengapa skor attention dibagi $\sqrt{d_k}$?
   - [ ] Agar output-nya lebih kecil
   - [x] Hasil kali titik vektor berdimensi $d_k$ tumbuh variansnya seiring $d_k$; penskalaan mencegah softmax jenuh
   - [ ] Untuk menormalkan value $V$
   > Softmax yang jenuh hampir one-hot, dan gradiennya hampir menghilang.
2. Apa yang dilakukan causal mask?
   - [x] Mencegah setiap posisi memperhatikan posisi sesudahnya, sehingga model tidak bisa mengintip token yang harus diprediksinya
   - [ ] Membuang token padding
   - [ ] Membuat attention linear terhadap panjang barisan
   > Skor yang di-mask menjadi $-\infty$ dan mendapat bobot nol setelah softmax.
3. Sebuah model menggandakan panjang konteksnya dari 4 000 ke 8 000 token. Kira-kira bagaimana matriks skor attention bertambah?
   - [ ] Dua kali lebih besar
   - [x] Empat kali lebih besar
   - [ ] Ukurannya tetap
   > Matriks skornya $T\times T$, jadi ukurannya tumbuh sebanding kuadrat $T$.
4. Di decoder model penerjemahan, dari mana key dan value cross-attention berasal?
   - [ ] Token-token sebelumnya milik decoder sendiri
   - [x] Representasi encoder dari kalimat sumber
   - [ ] Tabel pencarian yang tetap
   > Query berasal dari sisi target; key dan value dari sumber, sehingga setiap kata output bisa melihat kata-kata input yang relevan.
<!-- /quiz -->
