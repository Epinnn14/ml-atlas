---
title: Embedding dan word2vec
summary: Wakili kata, produk, atau pengguna sebagai vektor padat tempat hal-hal yang mirip berdekatan. Hipotesis distribusional, skip-gram dengan negative sampling, analogi lewat aritmetika vektor, dan embedding sebagai tabel pencarian di setiap model modern.
---

## Dari one-hot ke vektor padat

Kosakata 50 000 kata sebagai [vektor one-hot](#/lesson/data-preprocessing) memberi 50 000 dimensi sparse tempat setiap pasangan kata sama jauhnya: "kucing" sama berbedanya dengan "anjing" seperti dengan "karburator". **Embedding** memetakan setiap kata ke vektor padat berisi, misalnya, 300 angka, yang dipelajari sehingga kata-kata yang dipakai dengan cara serupa mendapat vektor yang serupa.

## Hipotesis distribusional

"Kamu akan mengenal sebuah kata dari teman-temannya." Kata-kata yang muncul dalam konteks serupa cenderung bermakna serupa: *kopi* dan *teh* sama-sama muncul di dekat *cangkir*, *panas*, dan *minum*. Jadi kita bisa mempelajari vektor kata dari teks mentah dengan melatihnya untuk memprediksi konteks, tanpa label sama sekali.

## Skip-gram

Untuk setiap kata dalam korpus (kata **pusat**), ambil kata-kata dalam **jendela** $\pm m$ posisi sebagai **konteks**-nya. Skip-gram mempelajari dua vektor per kata, $\mathbf v_w$ sebagai pusat dan $\mathbf u_c$ sebagai konteks, sehingga probabilitas kata konteks jika diketahui kata pusat itu tinggi:

<!-- formula: Probabilitas skip-gram -->
$$P(c\mid w) = \frac{\exp(\mathbf u_c^\top\mathbf v_w)}{\sum_{c'\in V}\exp(\mathbf u_{c'}^\top\mathbf v_w)}$$

Softmax atas seluruh kosakata itu mahal. **Negative sampling** menggantinya dengan tugas biner: bedakan pasangan asli $(w, c)$ dari $k$ kata "negatif" acak $n_1..n_k$:

<!-- formula: Loss skip-gram dengan negative sampling -->
$$\mathcal L = -\log\sigma(\mathbf u_c^\top\mathbf v_w) - \sum_{j=1}^{k}\log\sigma(-\mathbf u_{n_j}^\top\mathbf v_w)$$

Kata negatif diambil dari sebaran frekuensi kata yang dipangkatkan 0.75, sehingga kata langka sedikit lebih sering terambil. Kata yang sangat sering seperti "yang" juga dibuang secara acak dari teks latih (subsampling).

## Geometri makna

Embedding yang sudah dilatih memperlihatkan struktur yang mencolok. Kata-kata yang mirip punya [cosine similarity](#/lesson/linear-algebra) yang tinggi, dan sebagian relasi menjadi arah:

<!-- formula: Analogi lewat aritmetika vektor -->
$$\mathbf v_{\text{king}} - \mathbf v_{\text{man}} + \mathbf v_{\text{woman}} \approx \mathbf v_{\text{queen}}$$

Selesaikan analogi "$a$ terhadap $b$ seperti $c$ terhadap ?" dengan mencari kata yang vektornya paling mirip secara kosinus dengan $\mathbf v_b - \mathbf v_a + \mathbf v_c$, tidak termasuk $a$, $b$, dan $c$ sendiri. Keteraturan ini hanya perkiraan dan juga menyimpan bias dari teks latih (stereotip gender dan etnis), yang menjadi kekhawatiran nyata ketika embedding dipakai untuk mengambil keputusan.

<!-- viz: embeddings -->

## Embedding di mana-mana

Lapisan embedding hanyalah tabel pencarian yang bisa dipelajari: matriks $E$ ber-shape (ukuran kosakata, dimensi), dengan vektor token $i$ berupa baris $i$. Mengalikan vektor one-hot dengan $E$ memberi baris yang sama, tetapi pencariannya jauh lebih murah. Setiap [Transformer](#/lesson/transformer) dimulai dengan satu lapisan seperti ini. Gagasan yang sama menanamkan pengguna dan item di [sistem rekomendasi](#/lesson/recommender-systems), kategori dengan ribuan nilai di model tabular, dan kalimat atau dokumen utuh untuk pencarian semantik, tempat pencarian tetangga terdekat atas embedding menjadi dasar retrieval untuk [model bahasa](#/lesson/language-models).

Vektor kata statis memberi "bank" satu vektor untuk tepi sungai maupun keuangan. Embedding kontekstual dari Transformer memberi setiap kemunculan vektornya sendiri sesuai kalimatnya.

<!-- exercise: skipgram-pairs | Pasangan latih untuk skip-gram -->
Tulis `skipgram_pairs(tokens, window)` yang mengembalikan list pasangan `(centre, context)`: untuk setiap posisi `i`, setiap token di posisi `i - window .. i + window` kecuali `i` sendiri, tetap di dalam barisan. Pertahankan urutannya: menurut posisi pusat, lalu menurut posisi konteks.

~~~checks
window 1 pada empat token
window 2 pada enam token menghasilkan 2 + 3 + 4 + 4 + 3 + 2 = 18 pasangan
sebuah kata bukan posisi konteksnya sendiri
~~~
<!-- /exercise -->

<!-- exercise: analogy | Menyelesaikan analogi dengan cosine similarity -->
Tulis `analogy(E, vocab, a, b, c)` dengan `E` matriks embedding `(V, d)` dan `vocab` list kata sesuai urutan baris. Kembalikan kata yang vektornya punya cosine similarity tertinggi dengan `E[b] - E[a] + E[c]`, tidak termasuk `a`, `b`, dan `c`.

~~~checks
man : woman :: king : queen
man : woman :: prince : princess
tidak pernah mengembalikan salah satu dari tiga kata query
~~~

<!-- hint: Normalkan: cosine similarity setiap baris dengan target adalah `E @ t / (norma_baris * norma_t)`. Tetapkan skor tiga kata query menjadi minus tak hingga sebelum mengambil argmax. -->
<!-- /exercise -->

<!-- quiz -->
1. Dari sinyal apa word2vec belajar?
   - [ ] Kemiripan kata yang diberi label oleh manusia
   - [x] Kata-kata mana yang muncul berdekatan dalam teks mentah
   - [ ] Definisi kamus
   > Ia self-supervised: memprediksi konteks dari sebuah kata menciptakan sinyal latih secara gratis.
2. Mengapa negative sampling membuat pelatihan lebih cepat?
   - [x] Menggantikan softmax atas seluruh kosakata dengan beberapa perbandingan biner per pasangan
   - [ ] Memakai lebih sedikit kalimat latih
   - [ ] Menghilangkan kebutuhan akan gradien
   > Setiap update hanya menyentuh kata konteks yang benar dan $k$ kata sampel alih-alih seluruh 50 000.
3. Mengalikan vektor one-hot untuk kata 7 dengan matriks embedding $E$ menghasilkan...
   - [ ] jumlah semua embedding
   - [x] baris 7 dari $E$
   - [ ] sebuah kemiripan skalar
   > Karena itulah lapisan embedding diimplementasikan sebagai pencarian tabel yang cepat.
4. Embedding statis memberi "bank" satu vektor. Masalah apa yang muncul?
   - [x] Mencampur makna "tepi sungai" dan "lembaga keuangan"; model kontekstual memberi setiap kemunculan vektornya sendiri
   - [ ] Tidak bisa dibandingkan dengan kata lain
   - [ ] Tidak punya cosine similarity
   > Satu vektor per jenis kata tidak bisa memisahkan makna; Transformer menghasilkan vektor yang bergantung pada konteks.
<!-- /quiz -->
