---
title: Model bahasa besar
summary: Bagaimana LLM dilatih, diukur, diambil sampelnya, dan disesuaikan. Prediksi token berikutnya dan perplexity, temperature, top-k dan nucleus sampling, KV cache, scaling law, fine-tuning dengan LoRA, dan retrieval-augmented generation.
---

## Prediksi token berikutnya

Model bahasa memberi probabilitas pada teks dengan memprediksi satu token setiap kali, masing-masing bergantung pada semua yang sebelumnya ([tokenisasi](#/lesson/tokenization)):

<!-- formula: Faktorisasi autoregresif -->
$$p(x_1, \dots, x_T) = \prod_{t=1}^{T}p(x_t\mid x_1, \dots, x_{t-1})$$

[Transformer](#/lesson/transformer) decoder-only menghitung semua probabilitas bersyarat ini secara paralel selama pelatihan, dan dilatih dengan cross-entropy pada korpus teks yang sangat besar. Tidak ada lagi yang dibutuhkan agar model menangkap tata bahasa, fakta, pola penalaran, dan kode: memprediksi token berikutnya dengan baik butuh pemodelan apa pun yang menghasilkan teks itu.

## Perplexity

Ukuran intrinsik yang standar adalah **perplexity**, eksponensial dari rata-rata negative log-likelihood per token:

<!-- formula: Perplexity -->
$$\text{PPL} = \exp\Big(-\frac1T\sum_{t=1}^{T}\log p(x_t\mid x_{<t})\Big)$$

Ini adalah banyaknya token efektif yang sedang dipilih model di setiap langkah: perplexity 10 berarti sama tidak pastinya dengan pilihan seragam di antara 10. Makin rendah makin baik, tetapi perplexity hanya bisa dibandingkan dengan tokenizer dan teks tes yang sama.

## Pretraining, scaling, dan post-training

**Scaling law**: loss tes turun sebagai power law yang mulus terhadap banyaknya parameter $N$, banyaknya token latih $D$, dan komputasi $C \approx 6ND$ operasi floating point. Untuk anggaran komputasi tetap ada keseimbangan yang optimal; hasil Chinchilla menyarankan kira-kira 20 token per parameter, meskipun model yang dimaksudkan untuk dilayani dengan murah dilatih pada jauh lebih banyak data dari itu.

Model hasil pretraining melanjutkan teks; ia belum mengikuti instruksi. **Post-training** mengubahnya menjadi asisten: supervised fine-tuning pada contoh percakapan, lalu optimisasi preferensi (RLHF dengan [PPO](#/lesson/policy-gradients), atau DPO) pada penilaian manusia atau AI tentang jawaban mana yang lebih baik.

## Pengambilan sampel

Saat pembangkitan, model mengeluarkan logit untuk token berikutnya. Cara kamu memilih darinya sangat mengubah teksnya:

- **Greedy**: selalu token yang paling mungkin. Deterministik, sering berulang.
- **Temperature**: bagi logit dengan $T$ sebelum softmax. $T < 1$ menajamkan, $T > 1$ meratakan ([softmax](#/lesson/softmax-regression)).
- **Top-k**: simpan hanya $k$ token yang paling mungkin, normalkan ulang, ambil sampel.
- **Top-p (nucleus)**: simpan himpunan terkecil dari token yang paling mungkin yang total probabilitasnya mencapai $p$ (misalnya 0.9). Menyesuaikan dengan situasi: sedikit kandidat ketika model yakin, banyak ketika tidak.

<!-- formula: Himpunan nucleus (top-p) -->
$$V_p = \text{himpunan terkecil token berperingkat teratas dengan } \sum_{x\in V_p}p(x) \ge p$$

<!-- viz: next-token -->

## Inferensi: KV cache

Membangkitkan token $t$ butuh attention atas semua token sebelumnya. Menghitung ulang key dan value mereka di setiap langkah adalah pemborosan kuadratik, jadi keduanya disimpan dalam **KV cache** dan setiap langkah baru hanya menghitung query, key, dan value token baru. Cache tumbuh linear seiring panjang konteks dan mendominasi memori untuk konteks panjang, yang mendorong grouped-query attention (beberapa head query berbagi key dan value) dan kuantisasi cache.

## Menyesuaikan model: LoRA

Fine-tuning semua bobot model besar itu mahal dalam memori. **Low-rank adaptation** membekukan matriks hasil pretraining $W_0$ ($d\times k$) dan mempelajari update berrank rendah:

<!-- formula: Update LoRA -->
$$W = W_0 + \frac{\alpha}{r}BA, \qquad B\in\mathbb R^{d\times r},\ A\in\mathbb R^{r\times k},\ r \ll \min(d, k)$$

Hanya $r(d + k)$ parameter yang dilatih alih-alih $dk$: untuk $d = k = 4096$ dan $r = 8$, 65 536 alih-alih 16,8 juta, pengurangan 256× per matriks. $B$ dimulai dari nol sehingga pelatihan dimulai dari model aslinya, dan update-nya bisa digabungkan ke $W_0$ sesudahnya tanpa biaya inferensi. Digabung dengan model dasar yang dikuantisasi 4-bit (QLoRA), cara ini bisa fine-tuning model besar di satu GPU.

## Retrieval dan alat

Model hanya tahu apa yang ada di data latihnya, sampai suatu batas waktu, dan bisa menyatakan kebohongan dengan lancar ("halusinasi"). **Retrieval-augmented generation** (RAG) menanamkan dokumen, mencari yang paling dekat dengan pertanyaan menurut [cosine similarity](#/lesson/word-embeddings), lalu memasukkannya ke prompt agar jawabannya bisa mengutip sumber yang terkini, privat, dan bisa diperiksa. Pemakaian alat memperluas hal ini: model mengeluarkan panggilan terstruktur ke mesin pencari, kalkulator, atau penerjemah kode lalu membaca kembali hasilnya.

<!-- exercise: perplexity | Perplexity dari probabilitas token -->
Tulis `perplexity(token_probs)` dengan `token_probs` probabilitas yang diberikan model pada setiap token sebenarnya dari sebuah teks, dan `perplexity_from_logits(logits, targets)` yang menghitungnya dari array logit `(T, V)` dan target bilangan bulat, melalui log-softmax yang stabil.

~~~checks
tebakan seragam atas 10 token punya perplexity 10
probabilitas 1 untuk setiap token memberi perplexity 1
perplexity adalah 1 / rata-rata geometrik probabilitas
cocok dengan versi probabilitas dan menangani logit yang sangat besar
~~~
<!-- /exercise -->

<!-- exercise: nucleus | Temperature dan nucleus sampling -->
Tulis `nucleus_probs(logits, temperature=1.0, top_p=0.9)` yang mengembalikan vektor probabilitas yang akan kamu ambil sampelnya: terapkan temperature, softmax, urutkan token menurut probabilitas (menurun, jika seri indeks lebih kecil lebih dulu, pakai `np.argsort(-p, kind="stable")`), simpan awalan terkecil yang probabilitas kumulatifnya mencapai `top_p`, nolkan sisanya, lalu normalkan ulang. Lalu `lora_params(d, k, r)` mengembalikan banyaknya parameter LoRA yang dilatih untuk satu matriks `d×k`.

~~~checks
top_p = 0.8 menyimpan token dengan 0.5, 0.2, dan 0.15 (kumulatif 0.85)
top_p = 0.7 berhenti tepat di 0.5 + 0.2
top_p = 1 menyimpan semuanya
temperature yang sangat rendah hanya menyisakan token teratas
rank 8 pada matriks 4096 x 4096 melatih 65 536 parameter
~~~

<!-- hint: `np.searchsorted(cum, top_p)` memberi indeks nilai kumulatif pertama yang mencapai `top_p`; simpan token sampai dan termasuk indeks itu. -->
<!-- /exercise -->

<!-- quiz -->
1. Model A punya perplexity 12 dan model B 18 pada teks tes yang sama dengan tokenizer yang sama. Apa yang bisa kamu katakan?
   - [x] A memberi probabilitas lebih tinggi pada teks sebenarnya, seolah memilih di antara 12 pilihan per token alih-alih 18
   - [ ] A 50% lebih akurat dalam menjawab pertanyaan
   - [ ] B punya lebih banyak parameter
   > Perplexity mengukur kecocokan prediktif pada teks itu; tidak secara langsung mengukur kegunaan.
2. Mengapa nucleus (top-p) sampling lebih adaptif daripada top-k?
   - [ ] Deterministik
   - [x] Banyaknya kandidat token menyusut ketika model yakin dan bertambah ketika ragu
   - [ ] Mengabaikan probabilitas model
   > $k$ yang tetap bisa memotong pilihan yang masuk akal atau meloloskan sampah; ambang massa probabilitas menyesuaikan secara otomatis.
3. Apa yang dihemat KV cache selama pembangkitan?
   - [ ] Bobot model
   - [x] Menghitung ulang key dan value semua token sebelumnya di setiap langkah baru
   - [ ] Penggabungan tokenizer
   > Setiap langkah hanya menghitung proyeksi token baru dan memperhatikan yang sudah di-cache.
4. Mengapa matriks $B$ di LoRA diinisialisasi nol?
   - [x] Agar $BA = 0$ di awal dan fine-tuning dimulai tepat dari model hasil pretraining
   - [ ] Agar rank-nya nol selamanya
   - [ ] Untuk menghemat memori
   > Pelatihan lalu menjauh dari bobot asli hanya sejauh yang dibutuhkan data baru.
<!-- /quiz -->
