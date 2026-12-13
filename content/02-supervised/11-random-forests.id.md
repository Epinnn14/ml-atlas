---
title: Bagging dan random forest
summary: Rata-ratakan banyak pohon yang tidak stabil agar kesalahan mereka saling meniadakan. Sampel bootstrap, subset fitur acak, error out-of-bag, dan rumus yang menjelaskan mengapa membuat pohon tidak saling berkorelasi itu penting.
---

## Merata-ratakan mengurangi varians

Satu pohon dalam punya bias rendah dan varians tinggi: latih pada sampel yang sedikit berbeda dan kamu mendapat pohon yang berbeda. Merata-ratakan banyak model seperti itu mempertahankan bias yang rendah dan mengecilkan varians. Jika $B$ model masing-masing punya varians $\sigma^2$ dan setiap pasangan berkorelasi $\rho$, rata-ratanya punya varians

<!-- formula: Varians rata-rata model yang berkorelasi -->
$$\operatorname{Var}\Big[\frac1B\sum_{b=1}^B f_b\Big] = \rho\,\sigma^2 + \frac{1-\rho}{B}\,\sigma^2$$

Menambah model menghilangkan suku kedua, tetapi suku pertama $\rho\sigma^2$ tetap. Jadi merata-ratakan hanya membantu sejauh model-modelnya **berbeda satu sama lain**. Kedua trik di bawah ada untuk menurunkan $\rho$.

## Bagging

**Bootstrap aggregating** melatih setiap pohon pada [sampel bootstrap](#/lesson/statistics-estimation): $n$ contoh yang diambil dengan pengembalian. Setiap sampel memuat sekitar 63% contoh yang berbeda, karena

<!-- formula: Probabilitas sebuah contoh tidak terambil dalam sampel bootstrap -->
$$\Big(1 - \frac1n\Big)^n \;\xrightarrow{\;n\to\infty\;}\; e^{-1} \approx 0.368$$

Untuk klasifikasi, ensemble mengambil suara mayoritas (atau merata-ratakan probabilitas kelas); untuk regresi, merata-ratakan prediksi.

## Random forest

Pohon yang ditumbuhkan pada sampel bootstrap masih berkorelasi: jika satu fitur sangat kuat, setiap pohon membelah pada fitur itu lebih dulu. **Random forest** menambahkan sumber keacakan kedua: di **setiap split**, hanya subset acak berisi $m$ fitur yang dipertimbangkan, biasanya $m \approx \sqrt d$ untuk klasifikasi dan $d/3$ untuk regresi. Fitur yang lebih lemah mendapat giliran, pohon-pohonnya menjadi lebih berbeda, $\rho$ turun, dan rata-ratanya membaik.

Sifat-sifat praktisnya:

- Hyperparameter sedikit, dan nilai bawaannya bekerja baik. Menambah pohon tidak pernah membuat overfit, hanya memakan waktu; beberapa ratus biasanya cukup.
- Pohon ditumbuhkan dalam dan tidak dipangkas: perata-rataan yang menangani variansnya.
- Bekerja pada fitur mentah, tidak diskalakan, dan bertipe campuran. Baseline kuat yang standar untuk data tabular.

<!-- viz: bagging -->

## Error out-of-bag

Setiap pohon tidak pernah melihat sekitar 37% contoh yang tidak terambil dalam sampel bootstrap-nya. Memprediksi setiap contoh hanya dengan pohon-pohon yang tidak melihatnya memberi perkiraan error tes **out-of-bag (OOB)**, hampir gratis dan tanpa validation set terpisah.

## Feature importance

Hutan melaporkan seberapa besar setiap fitur mengurangi impurity, dijumlahkan atas semua split. **Impurity importance** ini bias ke arah fitur dengan banyak nilai berbeda. **Permutation importance**, yaitu penurunan skor validasi ketika kolom satu fitur diacak, lebih bisa diandalkan ([interpretabilitas](#/lesson/interpretability)).

<!-- exercise: bootstrap-oob | Sampel bootstrap dan himpunan out-of-bag -->
Tulis `bootstrap_with_oob(n, rng)` yang mengambil `idx = rng.integers(0, n, size=n)` dan mengembalikan `(idx, oob)`, dengan `oob` berupa array terurut berisi indeks di `range(n)` yang tidak muncul di `idx`.

~~~checks
memakai rng.integers(0, n, size=n)
oob memuat tepat indeks-indeks yang tidak terambil
rata-rata sekitar 36,8% contoh berada di luar bag
~~~

<!-- hint: `np.setdiff1d(np.arange(n), idx)` mengembalikan nilai-nilai terurut dari array pertama yang tidak ada di array kedua. -->
<!-- /exercise -->

<!-- exercise: forest | Hutan berisi stump acak -->
**Stump** adalah pohon dengan satu split. Lengkapi `fit_forest(X, y, n_trees, n_features, seed)`: dengan `rng = np.random.default_rng(seed)`, untuk setiap pohon ambil sampel bootstrap (`rng.integers(0, n, size=n)`), lalu subset acak berisi `n_features` indeks fitur (`rng.choice(d, n_features, replace=False)`), dan cocokkan stump pada sampel itu yang dibatasi ke fitur-fitur tersebut dengan `fit_stump` yang disediakan. Simpan stump-stump itu dalam list. `predict_forest(forest, X)` mengembalikan suara mayoritas stump (label 0/1; jika seri condong ke 1, jadi prediksi 1 ketika rata-rata suaranya minimal 0.5).

~~~checks
membangun n_trees stump
hutan berisi stump acak mengalahkan satu stump terbaik
subset fitur acak membuat setiap fitur bisa terpakai
mengikuti urutan: ambil bootstrap, lalu pilih fitur, untuk setiap pohon
~~~

<!-- hint: Di dalam loop: `idx = rng.integers(0, n, size=n)`, lalu `feats = rng.choice(d, n_features, replace=False)`, lalu `fit_stump(X[idx], y[idx], feats)`. -->
<!-- hint: Tumpuk prediksi semua stump dan rata-ratakan sepanjang axis 0 untuk mendapat porsi suara kelas 1. -->
<!-- /exercise -->

<!-- quiz -->
1. Mengapa random forest hanya mempertimbangkan subset fitur acak di setiap split?
   - [ ] Agar setiap pohon lebih akurat
   - [x] Agar pohon-pohonnya kurang berkorelasi, sehingga merata-ratakannya menghilangkan lebih banyak varians
   - [ ] Untuk mengurangi pemakaian memori
   > Suku $\rho\sigma^2$ dalam varians rata-rata tidak mengecil dengan pohon tambahan; hanya pengurangan korelasi yang menurunkannya.
2. Bisakah menambah pohon ke random forest menyebabkan overfitting?
   - [ ] Ya, seperti menambah lapisan ke jaringan
   - [x] Tidak, error-nya mendatar seiring pohon ditambahkan; hanya memakan komputasi
   - [ ] Hanya jika pohonnya dalam
   > Pohon tambahan hanya membuat rata-ratanya makin dekat ke batasnya. Overfitting dikendalikan oleh pohon-pohon individual dan datanya.
3. Apa itu error out-of-bag?
   - [ ] Error latih hutan
   - [x] Error pada setiap contoh yang hanya memakai pohon-pohon yang sampel bootstrap-nya tidak memuat contoh itu
   - [ ] Error pada set terpisah yang disisihkan
   > Setiap pohon tidak memakai sekitar 37% data, jadi setiap contoh punya sekumpulan pohon yang belum pernah melihatnya.
4. Bagging sangat membantu pohon yang dalam tetapi hampir tidak membantu regresi linear. Mengapa?
   - [x] Regresi linear adalah model bervarians rendah, dan perata-rataan terutama menghilangkan varians
   - [ ] Model linear tidak bisa dilatih pada sampel bootstrap
   - [ ] Merata-ratakan model linear menghasilkan model non-linear
   > Model yang stabil hanya sedikit berubah antar sampel bootstrap, jadi rata-ratanya hampir sama dengan modelnya sendiri.
<!-- /quiz -->
