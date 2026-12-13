---
title: Dasar-dasar NumPy
summary: Array, shape, axis, dan broadcasting, empat gagasan yang membuatmu bisa menulis setiap model di atlas ini tanpa satu pun loop Python atas contoh-contohnya.
---

## Mengapa NumPy

Dataset adalah tabel angka: $n$ baris (contoh) dan $d$ kolom (fitur). List Python bisa menampungnya, tetapi loop atas sejuta baris dalam Python murni itu lambat. NumPy menyimpan tabel sebagai satu blok memori yang bersambung dan menjalankan operasi pada seluruh blok di kode terkompilasi. Menulis model "dengan cara NumPy" berarti menyatakannya sebagai operasi pada array utuh, yang disebut **vektorisasi**.

Kesepakatan di atlas ini:

- `X` ber-shape `(n, d)`: satu baris per contoh.
- `y` ber-shape `(n,)`: satu target per contoh.
- `w` ber-shape `(d,)`: satu bobot per fitur.

## Shape dan axis

Setiap array punya `shape`, yaitu tuple dengan satu angka per dimensi. Reduksi seperti `sum`, `mean`, dan `max` menerima argumen `axis` yang menyatakan dimensi mana yang hilang:

```python
X = np.array([[1, 2, 3],
              [4, 5, 6]])      # shape (2, 3)
X.sum(axis=0)                  # [5, 7, 9]   -> satu nilai per kolom
X.sum(axis=1)                  # [6, 15]     -> satu nilai per baris
X.mean(axis=0, keepdims=True)  # shape (1, 3), praktis untuk broadcasting
```

Cara mengingatnya: `axis=0` meruntuhkan baris, jadi kamu mendapat **satu hasil per kolom**.

## Broadcasting

Jika dua array punya shape berbeda, NumPy membandingkan shape-nya dari kanan. Dua dimensi cocok jika sama atau salah satunya bernilai 1; dimensi berukuran 1 direntangkan (tanpa disalin) agar sama dengan yang lain.

| Kiri | Kanan | Hasil |
|---|---|---|
| `(n, d)` | `(d,)` | `(n, d)`: vektornya diterapkan ke setiap baris |
| `(n, 1)` | `(1, m)` | `(n, m)`: setiap pasangan baris dan kolom |
| `(n, d)` | `(n,)` | error: dibandingkan dari kanan, `d` dan `n` berbeda |

Kasus terakhir adalah bug yang paling sering. Untuk mengurangi nilai per baris, beri nilai itu shape `(n, 1)` dengan `v[:, None]` atau `keepdims=True`.

<!-- viz: broadcast -->

## Perkalian matriks

`A @ B` adalah perkalian matriks: shape `(n, k) @ (k, m)` menghasilkan `(n, m)`. Seluruh model linear yang diterapkan ke setiap contoh cukup satu baris:

<!-- formula: Model linear, semua contoh sekaligus -->
$$\hat{\mathbf y} = X\mathbf w + b$$

yang di NumPy ditulis `X @ w + b`, ber-shape `(n,)`.

## Mask boolean dan fancy indexing

Perbandingan menghasilkan array `True`/`False` yang memilih elemen:

```python
y = np.array([3, -1, 4, -1, 5])
y[y > 0]          # [3, 4, 5]
np.mean(y > 0)    # 0.6, proporsi yang positif (True dihitung 1)
idx = np.argsort(y)[:2]   # posisi dua nilai terkecil
```

## Pola yang akan terus kamu pakai: jarak berpasangan

Banyak metode ([k tetangga terdekat](#/lesson/knn), [k-means](#/lesson/k-means), kernel) butuh jarak kuadrat antara setiap baris `A` (shape `(n, d)`) dan setiap baris `B` (shape `(m, d)`). Menjabarkan kuadratnya menghindari pembuatan array raksasa `(n, m, d)`:

<!-- formula: Jarak Euclid kuadrat, dijabarkan -->
$$\lVert \mathbf a - \mathbf b \rVert^2 = \lVert \mathbf a\rVert^2 - 2\,\mathbf a^\top \mathbf b + \lVert \mathbf b \rVert^2$$

Suku tengah untuk semua pasangan sekaligus adalah `A @ B.T`, ber-shape `(n, m)`, dan norma kuadratnya di-broadcast sebagai kolom dan baris.

<!-- exercise: standardise | Standarkan kolom-kolomnya -->
Tulis `standardise(X)` yang mengembalikan salinan `X` dengan setiap **kolom** memiliki rata-rata 0 dan simpangan baku 1:

$$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$

Pakai `X.mean(axis=0)` dan `X.std(axis=0)` serta broadcasting, tanpa loop. Jika sebuah kolom konstan ($\sigma_j = 0$), bagi dengan 1 sebagai gantinya agar tidak menghasilkan `nan`.

~~~checks
shape (n, d) tetap sama
setiap kolom punya rata-rata 0
setiap kolom punya simpangan baku 1
kolom konstan menjadi nol, bukan nan
array input tidak diubah
~~~

<!-- hint: `X.mean(axis=0)` ber-shape `(d,)`, yang di-broadcast terhadap `(n, d)` baris demi baris. -->
<!-- hint: `np.where(sigma == 0, 1.0, sigma)` mengganti simpangan yang nol. -->
<!-- /exercise -->

<!-- exercise: pairwise | Semua jarak kuadrat berpasangan -->
Tulis `pairwise_sq_dists(A, B)` yang mengembalikan matriks `(n, m)` yang entri `[i, j]`-nya adalah jarak Euclid kuadrat antara baris `i` dari `A` dan baris `j` dari `B`. Pakai rumus yang dijabarkan di atas dan tanpa loop Python. Pembulatan bisa membuat nilai yang sangat kecil menjadi sedikit negatif; potong di 0.

~~~checks
cocok dengan contoh yang dikerjakan
sama dengan double loop yang lambat pada data acak
tidak ada jarak negatif, bahkan untuk titik yang identik
cukup cepat untuk 2000 x 2000 titik (butuh kode vektor)
~~~

<!-- hint: `np.sum(A**2, axis=1)` memberi norma kuadrat setiap baris. Ubah menjadi kolom dengan `[:, None]`. -->
<!-- hint: `A @ B.T` memberi semua hasil kali titik sekaligus, ber-shape `(n, m)`. -->
<!-- /exercise -->

<!-- quiz -->
1. `X` ber-shape `(100, 5)`. Apa shape `X.mean(axis=0)`?
   - [x] `(5,)`
   - [ ] `(100,)`
   - [ ] `(100, 5)`
   > `axis=0` meruntuhkan 100 baris, menyisakan satu rata-rata per kolom.
2. `X` ber-shape `(100, 5)` dan `v` ber-shape `(100,)`. Mengapa `X - v` gagal, dan apa perbaikannya?
   - [ ] NumPy tidak bisa mengurangi array dengan ukuran berbeda; pakai loop
   - [x] Shape dibandingkan dari kanan, 5 dan 100 berbeda; pakai `X - v[:, None]`
   - [ ] `v` harus diubah menjadi list dulu
   > Broadcasting menyejajarkan shape dari dimensi terakhir. Memberi `v` shape `(100, 1)` menjadikannya kolom, yang lalu direntangkan ke 5 kolom.
3. Apa shape `A @ B` jika `A` berukuran `(32, 64)` dan `B` berukuran `(64, 10)`?
   - [ ] `(64, 64)`
   - [x] `(32, 10)`
   - [ ] Gagal karena shape-nya berbeda
   > Shape perkalian matriks mengikuti `(n, k) @ (k, m) -> (n, m)`; ukuran dalam yang sama, 64, menghilang.
4. Apa yang dihitung `np.mean(y > 0)` untuk array NumPy `y`?
   - [ ] Rata-rata nilai positif `y`
   - [x] Proporsi entri `y` yang positif
   - [ ] Error, karena boolean tidak bisa dirata-ratakan
   > `y > 0` adalah array boolean, yang dihitung sebagai 1 dan 0 dalam aritmetika, jadi rata-ratanya adalah proporsi nilai `True`.
<!-- /quiz -->
