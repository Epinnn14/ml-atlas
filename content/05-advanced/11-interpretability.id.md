---
title: Menafsirkan model
summary: Mengapa model berkata begitu? Permutation importance untuk jawaban global, partial dependence untuk bentuk sebuah efek, dan nilai Shapley untuk menjelaskan satu prediksi, beserta jebakan yang membuat penjelasan menyesatkan.
---

## Pertanyaan global dan lokal

- **Global**: fitur mana yang penting bagi model ini secara keseluruhan? Bagaimana prediksi berubah ketika satu fitur bervariasi?
- **Lokal**: mengapa model memberi *pemohon ini* *skor ini*?

Model linear dan pohon kecil bisa dibaca langsung. Untuk [hutan](#/lesson/random-forests), [boosting](#/lesson/boosting), dan jaringan saraf kita butuh alat yang tidak bergantung pada model dan hanya bertanya kepada model.

## Permutation importance

Ukur skor model pada data validasi. Lalu acak kolom satu fitur, memutus kaitannya dengan target sambil mempertahankan sebarannya, dan ukur lagi. Penurunannya adalah importance fitur itu:

<!-- formula: Permutation importance -->
$$I_j = \text{skor}(X) - \frac1R\sum_{r=1}^{R}\text{skor}\big(X^{(j\text{ diacak}, r)}\big)$$

Ulangi pengacakan beberapa kali dan rata-ratakan. Pakai data yang disisihkan: importance pada data latih menghadiahi fitur yang membuat model overfit. Peringatan: jika dua fitur berkorelasi kuat, mengacak satu masih menyisakan yang lain, jadi keduanya bisa tampak tidak penting padahal bersama-sama penting; dan pengacakan menciptakan kombinasi yang tidak realistis (anak 5 tahun dengan KPR).

## Partial dependence

Untuk melihat bentuk efek sebuah fitur, tetapkan fitur $j$ ke nilai $v$ untuk setiap baris, rata-ratakan prediksinya, dan ulangi atas sebuah grid nilai:

<!-- formula: Partial dependence -->
$$\text{PD}_j(v) = \frac1n\sum_{i=1}^{n}f\big(v,\ \mathbf x_{i,-j}\big)$$

Menggambar $\text{PD}_j$ memperlihatkan apakah efeknya naik, jenuh, atau berbentuk U. Kurva individual conditional expectation (ICE) memperlihatkan hal yang sama per baris dan mengungkap interaksi yang disembunyikan rata-rata.

## Nilai Shapley

Untuk satu prediksi, seberapa besar kontribusi setiap fitur? Teori permainan kooperatif memberi jawaban unik yang memenuhi aturan keadilan yang masuk akal. Perlakukan fitur sebagai pemain dan prediksi sebagai hadiahnya. **Nilai Shapley** fitur $j$ adalah rata-rata kontribusi marginalnya atas semua urutan fitur bisa ditambahkan:

<!-- formula: Nilai Shapley -->
$$\phi_j = \sum_{S\subseteq F\setminus\{j\}}\frac{|S|!\,(|F| - |S| - 1)!}{|F|!}\Big[v(S\cup\{j\}) - v(S)\Big]$$

dengan $v(S)$ ekspektasi prediksi model ketika hanya fitur di $S$ yang diketahui (yang lain diisi dari data latar). Nilai-nilainya berjumlah tepat: $\sum_j\phi_j = f(\mathbf x) - \mathbb E[f(X)]$, selisih antara prediksi ini dan prediksi rata-rata (**efisiensi**). Untuk model linear dengan fitur independen, $\phi_j = w_j(x_j - \bar x_j)$.

Perhitungan tepatnya butuh $2^{|F|}$ evaluasi $v$. **SHAP** mengaproksimasinya secara efisien: KernelSHAP lewat regresi berbobot pada subset yang diambil sampelnya, TreeSHAP secara tepat dan cepat untuk ensemble pohon.

<!-- viz: contributions -->

## Jebakan

- **Menjelaskan model, bukan dunia.** Sebuah fitur bisa penting bagi model karena membocorkan label atau karena berkorelasi dengan penyebab sebenarnya. Importance bukan sebab-akibat ([inferensi kausal](#/lesson/causal-inference)).
- **Fitur yang berkorelasi** membagi atau bertukar kredit secara tidak terduga.
- **Saliency map** untuk gambar bisa tampak meyakinkan padahal tidak peka terhadap bobot model yang sebenarnya. Uji penjelasan dengan sanity check.
- Penjelasan adalah penyederhanaan. Sajikan sebagai penyederhanaan, terutama ketika dipakai untuk membenarkan keputusan tentang orang.

<!-- exercise: perm-importance | Permutation importance -->
Tulis `permutation_importance(predict, X, y, score, n_repeats=5, seed=0)` yang mengembalikan array berisi satu importance per fitur: skor dasar dikurangi rata-rata skor setelah mengacak kolom itu. Pakai `rng = np.random.default_rng(seed)` dan, untuk setiap fitur secara berurutan dan setiap pengulangan, acak **salinan** `X` dengan `X_perm[:, j] = rng.permutation(X[:, j])`.

~~~checks
fitur yang kuat paling penting dan yang tidak berguna sama sekali tidak penting
mengacak fitur 0 berbiaya sekitar 2 * 9 * var(x0) dalam MSE
X tidak diubah
~~~
<!-- /exercise -->

<!-- exercise: shapley | Nilai Shapley yang tepat -->
Tulis `shapley_values(value, n_features)` dengan `value(S)` mengembalikan hadiah sebuah koalisi `S` (frozenset berisi indeks fitur). Jumlahkan atas semua subset dari fitur-fitur lain dengan bobot Shapley. Lalu tesnya memeriksanya pada model linear, dengan $v(S)$ mengisi fitur yang tidak diketahui dengan rata-rata latarnya.

~~~checks
untuk model linear, phi_j = w_j (x_j - mean_j)
nilai-nilainya berjumlah f(x) - f(mean)
untuk v = 1 hanya ketika kedua fitur hadir, masing-masing mendapat 1/2
fitur yang tidak pernah mengubah hadiah mendapat 0
~~~

<!-- hint: Untuk setiap fitur dan setiap ukuran subset, bobotnya `size! (n - size - 1)! / n!`; telusuri `itertools.combinations` dari fitur-fitur lain. -->
<!-- /exercise -->

<!-- quiz -->
1. Mengapa menghitung permutation importance pada data validasi alih-alih data latih?
   - [x] Pada data latih ia menghadiahi fitur yang membuat model overfit, yang mungkin tidak membantu pada data baru
   - [ ] Data latih tidak bisa diacak
   - [ ] Data validasi punya lebih banyak fitur
   > Importance seharusnya mencerminkan apa yang membantu generalisasi.
2. Dua fitur hampir merupakan salinan satu sama lain. Apa yang cenderung diperlihatkan permutation importance?
   - [ ] Keduanya sangat penting
   - [x] Keduanya kurang penting daripada sebenarnya, karena model bisa bersandar pada salinan yang tidak diacak
   - [ ] Error
   > Mengacak satu masih menyisakan informasinya lewat yang lain.
3. Apa yang dijamin oleh sifat efisiensi nilai Shapley?
   - [x] Kontribusinya berjumlah tepat sama dengan prediksi dikurangi prediksi rata-rata
   - [ ] Setiap fitur mendapat nilai positif
   - [ ] Perhitungannya cepat
   > $\sum_j\phi_j = f(\mathbf x) - \mathbb E[f]$, jadi penjelasannya mencakup seluruh selisih.
4. Sebuah model sangat bergantung pada "jumlah kunjungan ke rumah sakit" untuk memprediksi penyakit. Apakah itu berarti kunjungan menyebabkan penyakit?
   - [ ] Ya, importance yang tinggi membuktikan sebab-akibat
   - [x] Tidak, importance menggambarkan cara model memakai sebuah fitur, yang bisa berkorelasi dengan atau disebabkan oleh hasilnya
   - [ ] Hanya jika nilai Shapley-nya positif
   > Alat interpretabilitas menjelaskan model, bukan struktur sebab-akibat dunia.
<!-- /quiz -->
