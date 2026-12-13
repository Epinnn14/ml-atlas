---
title: Machine learning di produksi
summary: Sebagian besar pekerjaan dimulai setelah notebook. Leakage dan training–serving skew, memantau data drift dengan PSI dan uji KS, peluncuran yang aman, pelatihan ulang, dan mendokumentasikan model dengan jujur.
---

## Model hanyalah bagian kecil

Model yang sudah di-deploy berada di dalam sebuah sistem: pipeline data, perhitungan fitur, infrastruktur serving, monitoring, pelatihan ulang, serta orang dan proses yang bertindak atas output-nya. Sebagian besar kegagalan dalam praktik berasal dari sistem itu, bukan dari pilihan algoritma.

## Leakage: terlalu bagus untuk jadi kenyataan

**Data leakage** berarti model berlatih pada informasi yang tidak akan dimilikinya saat prediksi. Gejalanya: skor validasi yang tampak sangat bagus dan kinerja produksi yang runtuh. Sumber yang umum:

- Fitur yang dihitung setelah kejadian: "jumlah panggilan ke layanan pelanggan" saat memprediksi churn, tetapi dihitung sampai tanggal pembatalan.
- Praproses yang dicocokkan pada semua data sebelum dibagi ([menyiapkan data](#/lesson/data-preprocessing)).
- Duplikat atau entitas yang sama di data latih dan tes ([pembagian kelompok](#/lesson/cross-validation)).
- Pembagian acak pada data yang berurutan waktu ([deret waktu](#/lesson/time-series)).

Pertahanannya: untuk setiap fitur, tanyakan "pada saat prediksi, apakah aku akan tahu nilai ini?", dan evaluasi pada pembagian yang meniru deployment (periode paling baru).

## Training–serving skew

Fitur yang sama yang dihitung oleh dua jalur kode berbeda, pipeline batch untuk pelatihan dan layanan online untuk serving, pada akhirnya akan berbeda: nilai bawaan yang berbeda untuk nilai kosong, zona waktu, pembulatan, kategori yang diganti nama. Bagikan satu definisi fitur (feature store, atau satu library yang dipakai di kedua tempat), catat fitur yang benar-benar dipakai saat serving, lalu latih pada catatan itu.

## Monitoring dan drift

Dunia berubah setelah deployment:

- **Data drift**: sebaran input $p(\mathbf x)$ bergeser (segmen pelanggan baru, model ponsel baru).
- **Concept drift**: hubungan $p(y\mid\mathbf x)$ berubah (penipu beradaptasi, harga berubah).
- **Label delay**: hasil sebenarnya (apakah pinjamannya gagal bayar?) baru datang berbulan-bulan kemudian, jadi kualitas model tidak bisa diukur langsung untuk sementara.

Pantau apa yang bisa kamu lihat seketika: sebaran fitur input, sebaran prediksi, tingkat nilai kosong, latensi, dan error. Dua statistik drift yang umum per fitur:

<!-- formula: Population stability index -->
$$\text{PSI} = \sum_{b=1}^{B}\big(p_b - q_b\big)\ln\frac{p_b}{q_b}$$

dengan $q_b$ dan $p_b$ proporsi data acuan (latih) dan data saat ini di bin $b$, dengan bin diambil dari kuantil data acuan. Patokannya: di bawah 0.1 stabil, 0.1–0.25 layak diperiksa, di atas 0.25 pergeseran yang signifikan. PSI adalah [divergensi KL](#/lesson/information-theory) yang dibuat simetris.

<!-- formula: Statistik Kolmogorov–Smirnov -->
$$D = \sup_x\big|F_{\text{acuan}}(x) - F_{\text{kini}}(x)\big|$$

selisih terbesar antara dua fungsi sebaran kumulatif empiris. Dengan sampel besar bahkan pergeseran yang remeh menjadi "signifikan", jadi nilai drift dari besarnya dan pengaruhnya pada metrik bisnis, bukan dari p-value saja.

<!-- viz: drift -->

## Meluncurkan dengan aman

- **Mode bayangan** (shadow mode): model baru menerima lalu lintas langsung dan mencatat prediksi tanpa bertindak atasnya.
- **Peluncuran canary atau A/B**: beri model itu sebagian kecil lalu lintas, bandingkan dengan model saat ini pada metrik sebenarnya ([A/B testing](#/lesson/causal-inference)), lalu perluas.
- Siapkan **rollback** yang cepat dan beri versi pada segalanya: snapshot data, kode, fitur, hyperparameter, bobot model.

## Pelatihan ulang

Latih ulang sesuai jadwal atau ketika monitoring memicu. Otomatiskan seluruh jalurnya (ambil data, latih, evaluasi terhadap model saat ini pada benchmark tetap dan data terbaru, minta persetujuan jika selisihnya kecil) sehingga pelatihan ulang menjadi hal yang membosankan. Waspadai putaran umpan balik: jika keputusan model membentuk data latih berikutnya (siapa yang mendapat pinjaman menentukan pelunasan siapa yang kamu amati), simpan sedikit eksplorasi acak atau pakai [metode kausal](#/lesson/causal-inference).

## Dokumentasi dan tanggung jawab

**Model card** mencatat untuk apa sebuah model dan untuk apa ia tidak dimaksudkan, data latih beserta periodenya, hasil evaluasi yang dipecah menurut subkelompok yang relevan (kinerja sering berbeda antar wilayah, bahasa, atau demografi), keterbatasan yang diketahui, dan pemiliknya. Tentukan sejak awal siapa yang meninjau kesalahan dan bagaimana orang yang terdampak bisa menggugat sebuah keputusan.

<!-- exercise: psi | Population stability index -->
Tulis `psi(reference, current, n_bins=10, eps=1e-6)`. Ambil tepi bin di kuantil `reference` (`np.quantile(reference, np.linspace(0, 1, n_bins + 1))`), tetapkan tepi pertama menjadi `-inf` dan yang terakhir `+inf`, hitung kedua sampel ke bin-bin itu dengan `np.histogram`, ubah menjadi proporsi, ganti proporsi nol dengan `eps`, lalu kembalikan PSI-nya.

~~~checks
sampel baru dari sebaran yang sama punya PSI mendekati 0
pergeseran setengah simpangan baku adalah perubahan yang signifikan
pergeseran yang lebih besar memberi PSI yang lebih besar
sampel saat ini yang kehilangan seluruh bin tetap memberi nilai yang berhingga
~~~
<!-- /exercise -->

<!-- exercise: ks | Statistik KS dua sampel -->
Tulis `ks_statistic(a, b)` yang mengembalikan selisih mutlak maksimum antara CDF empiris kedua sampel. Evaluasi kedua CDF di setiap nilai dalam sampel gabungan dengan `np.searchsorted(sorted_x, values, side="right") / n`.

~~~checks
sampel yang identik punya D = 0
sampel yang sepenuhnya terpisah punya D = 1
kasus yang diperiksa dengan tangan
untuk sampel normal besar yang digeser 0.5, D mendekati 2 * Phi(0.25) - 1
~~~
<!-- /exercise -->

<!-- quiz -->
1. Model churn mendapat AUC 0.99 saat validasi tetapi bekerja buruk di produksi. Apa penyebab yang paling mungkin?
   - [x] Leakage: sebuah fitur memuat informasi yang baru tersedia setelah pelanggan churn
   - [ ] Modelnya underfitting
   - [ ] AUC adalah metrik yang salah
   > Skor validasi yang hampir sempurna diikuti keruntuhan adalah tanda klasik leakage.
2. Fitur latih berasal dari job SQL setiap malam; fitur serving dari layanan Python yang ditulis terpisah. Risiko apa yang muncul?
   - [ ] Concept drift
   - [x] Training–serving skew: kedua implementasi bisa menghitung nilai berbeda untuk input yang sama
   - [ ] Leakage
   > Bagikan satu definisi fitur dan latih pada fitur serving yang dicatat.
3. Penipu mengganti taktik, jadi fitur transaksi yang sama kini bermakna lain. Drift jenis apa ini?
   - [ ] Hanya data drift
   - [x] Concept drift: hubungan antara input dan label sudah berubah
   - [ ] Label delay
   > Sebaran input bisa tampak stabil sementara $p(y\mid\mathbf x)$ berubah.
4. Apa itu deployment bayangan?
   - [x] Model baru memberi skor pada lalu lintas langsung dan mencatat prediksi tanpa memengaruhi keputusan apa pun
   - [ ] Men-deploy model hanya pada malam hari
   - [ ] Melatih model pada data produksi
   > Cara ini menguji seluruh jalur serving dan membandingkan prediksi dengan aman sebelum ada pengguna yang terdampak.
<!-- /quiz -->
