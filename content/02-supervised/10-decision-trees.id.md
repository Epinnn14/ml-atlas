---
title: Decision tree
summary: Diagram alir yang dipelajari dari data. Ukur impurity dengan Gini atau entropi, pilih split yang paling menguranginya, tumbuhkan pohon secara rekursif, dan hentikan sebelum ia menghafal training set.
---

## Model yang bisa dibaca

Decision tree mengajukan serangkaian pertanyaan ya/tidak tentang satu fitur setiap kali, *apakah pendapatan di bawah 5 juta?*, *apakah usia di atas 40?*, sampai mencapai **daun** (leaf) yang memberi prediksi. Pohon tidak butuh penskalaan fitur, menangani tipe fitur yang bercampur, menangkap interaksi, dan bisa digambar serta dijelaskan. Sendirian, pohon mudah overfit; sebagai blok bangunan [random forest](#/lesson/random-forests) dan [boosting](#/lesson/boosting), pohon termasuk model paling sukses untuk data tabular.

## Impurity

Pertanyaan yang baik membagi contoh-contoh menjadi kelompok yang masing-masing se-**murni** mungkin, kebanyakan satu kelas. Dua ukuran impurity yang umum untuk node dengan proporsi kelas $c$ sebesar $p_c$:

<!-- formula: Gini impurity -->
$$G = 1 - \sum_c p_c^2$$

<!-- formula: Impurity entropi -->
$$H = -\sum_c p_c\log_2 p_c$$

Keduanya 0 untuk node yang murni dan terbesar ketika kelas-kelasnya tercampur rata (untuk dua kelas, Gini 0.5 dan entropi 1 bit). Dalam praktik keduanya memilih split yang hampir sama; Gini sedikit lebih murah.

## Memilih split

Sebuah split mengirim $n$ contoh di sebuah node ke anak kiri ($n_L$) dan anak kanan ($n_R$). Kualitasnya adalah penurunan impurity, dengan bobot setiap anak sesuai ukurannya:

<!-- formula: Penurunan impurity sebuah split -->
$$\Delta = I(\text{induk}) - \frac{n_L}{n}I(\text{kiri}) - \frac{n_R}{n}I(\text{kanan})$$

Dengan entropi, $\Delta$ adalah **information gain**, yaitu [mutual information](#/lesson/information-theory) antara split dan label. Untuk fitur numerik, kandidat ambangnya adalah titik tengah di antara nilai-nilai berbeda yang berurutan setelah diurutkan. Pohon mencoba setiap fitur dan setiap ambang lalu menyimpan yang terbaik: pencarian **greedy**, satu tingkat setiap kali.

Untuk pohon regresi, impurity-nya adalah varians target di node itu dan daunnya memprediksi rata-ratanya.

<!-- viz: tree-split -->

## Menumbuhkan dan menghentikan

Bangun secara rekursif: belah akarnya, lalu belah setiap anak dengan cara yang sama. Berhenti ketika sebuah node murni, atau batas tertentu tercapai. Jika dibiarkan, pohon terus membelah sampai setiap daun berisi satu contoh: error latih nol dan overfitting yang parah. Batas yang umum:

- **max depth**: banyaknya pertanyaan di jalur mana pun;
- **min samples per leaf**: tidak ada daun yang lebih kecil dari, misalnya, 5 contoh;
- **min impurity decrease**: jangan membelah kecuali cukup membantu.

Sebagai alternatif, tumbuhkan pohon besar lalu **pangkas** (prune), dengan membuang split yang tidak memperbaiki error validasi. Pohon juga tidak stabil: perubahan kecil pada data bisa mengubah split pertama dan seluruh pohon di bawahnya, yaitu varians tinggi yang dirata-ratakan oleh ensemble.

<!-- exercise: best-split | Gini dan split terbaik -->
Tulis `gini(y)` untuk array label bilangan bulat, dan `best_split(x, y)` untuk satu fitur numerik `x`: coba setiap titik tengah di antara nilai-nilai berbeda yang berurutan dari `x` yang terurut sebagai ambang (kiri: `x <= t`), lalu kembalikan `(threshold, decrease)` untuk split dengan penurunan Gini terbesar. Jika `x` hanya punya satu nilai berbeda, kembalikan `(None, 0.0)`.

~~~checks
node murni 0, node 50/50 0.5, tiga kelas sama banyak 2/3
data yang terpisah dibelah di celahnya dengan penurunan 0.5
memilih ambang dengan penurunan terbesar
fitur konstan tidak bisa dibelah
~~~

<!-- hint: `np.unique(x)` sudah terurut; kandidat ambangnya `(values[:-1] + values[1:]) / 2`. -->
<!-- /exercise -->

<!-- exercise: tree | Menumbuhkan pohon klasifikasi kecil -->
Tulis `build_tree(X, y, depth=0, max_depth=3)` yang mengembalikan dictionary bersarang. Daun adalah `{"leaf": label}` dengan label mayoritas (`np.bincount(y).argmax()`). Buat daun ketika node murni, `depth == max_depth`, atau tidak ada fitur yang bisa dibelah. Selain itu pilih fitur dan ambang dengan penurunan Gini terbesar atas semua fitur (memakai `best_split` yang disediakan; jika seri, pertahankan indeks fitur yang lebih kecil), lalu kembalikan `{"feature": j, "threshold": t, "left": ..., "right": ...}` dengan kiri untuk `x[j] <= t`. Lalu tulis `predict_one(tree, x)`.

~~~checks
pohon berkedalaman 3 mempelajari XOR, yang tidak bisa dilakukan satu split saja
tidak pernah lebih dalam dari max_depth
max_depth = 0 memberi satu daun dengan label mayoritas
dataset yang murni memberi satu daun
pada fungsi tangga satu fitur, akarnya membelah di anak tangganya
~~~

<!-- hint: Pakai `d > best_d` yang ketat saat menelusuri fitur secara berurutan, yang mempertahankan indeks lebih kecil jika seri. -->
<!-- hint: `predict_one` menurun sampai menemukan dictionary dengan kunci `"leaf"`. -->
<!-- /exercise -->

<!-- quiz -->
1. Sebuah node memuat 8 contoh kelas A dan 2 contoh kelas B. Berapa Gini impurity-nya?
   - [ ] 0.2
   - [x] 0.32
   - [ ] 0.5
   > $1 - (0.8^2 + 0.2^2) = 1 - 0.68 = 0.32$.
2. Mengapa pohon tidak butuh fitur yang distandarkan?
   - [x] Split membandingkan satu fitur dengan ambang, dan mengubah skala fitur hanya menggeser ambang tanpa mengubah contoh mana yang ke kiri
   - [ ] Pohon menstandarkan secara internal
   - [ ] Pohon hanya bekerja dengan fitur kategorikal
   > Transformasi monoton apa pun pada fitur tidak mengubah partisi yang mungkin.
3. Pohon yang tumbuh penuh punya akurasi latih 100% dan akurasi tes 70%. Apa yang paling mungkin membantu?
   - [ ] Menumbuhkannya lebih dalam
   - [x] Membatasi kedalaman atau ukuran daun, atau merata-ratakan banyak pohon dalam sebuah hutan
   - [ ] Menstandarkan fitur
   > Pohon yang tumbuh penuh menghafal noise (varians tinggi). Batasan dan ensemble mengurangi varians.
4. Mengapa pembangunan pohon disebut greedy?
   - [ ] Memakai semua fitur sekaligus
   - [x] Memilih split terbaik di setiap node tanpa melihat ke depan bagaimana split berikutnya akan berakhir
   - [ ] Selalu membelah pada kelas yang paling sering
   > Menemukan pohon yang optimal tidak bisa dihitung dalam waktu wajar, jadi setiap split dipilih secara lokal. XOR memperlihatkan risikonya: tidak ada split pertama yang tampak berguna.
<!-- /quiz -->
