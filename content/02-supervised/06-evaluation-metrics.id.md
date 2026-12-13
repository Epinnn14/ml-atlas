---
title: Mengevaluasi model
summary: Akurasi tidak cukup. Confusion matrix, precision, recall, dan F1, ROC-AUC yang tidak bergantung ambang, dan metrik regresi, beserta saran mana yang dipakai ketika kelasnya tidak seimbang.
---

## Confusion matrix

Untuk classifier biner, setiap prediksi jatuh di salah satu dari empat sel:

| | diprediksi positif | diprediksi negatif |
|---|---|---|
| **sebenarnya positif** | true positive (TP) | false negative (FN) |
| **sebenarnya negatif** | false positive (FP) | true negative (TN) |

Setiap metrik klasifikasi adalah rasio dari jumlah-jumlah ini.

## Akurasi dan jebakannya

<!-- formula: Akurasi -->
$$\text{akurasi} = \frac{TP + TN}{TP + TN + FP + FN}$$

Jika 1% transaksi adalah penipuan, model yang selalu berkata "tidak pernah penipuan" punya akurasi 99% dan sama sekali tidak berguna. Dengan **kelas yang tidak seimbang**, akurasi menyembunyikan tepat kasus-kasus yang kamu pedulikan.

## Precision, recall, dan F1

<!-- formula: Precision dan recall -->
$$\text{precision} = \frac{TP}{TP + FP}, \qquad \text{recall} = \frac{TP}{TP + FN}$$

- **Precision**: dari semua yang ditandai positif, berapa yang benar-benar positif? Penting ketika alarm palsu mahal (filter spam yang menghapus email asli).
- **Recall** (sensitivitas, true positive rate): dari semua positif yang sebenarnya, berapa yang kita tangkap? Penting ketika kelewatan mahal (skrining kanker, penipuan).

Menaikkan ambang keputusan biasanya menaikkan precision dan menurunkan recall. **Skor F1** menggabungkan keduanya dengan rata-rata harmonik, yang rendah jika salah satunya rendah:

<!-- formula: Skor F1 -->
$$F_1 = \frac{2\cdot\text{precision}\cdot\text{recall}}{\text{precision} + \text{recall}} = \frac{2TP}{2TP + FP + FN}$$

Ketika precision atau recall tidak terdefinisi (tidak ada positif yang diprediksi atau tidak ada positif yang sebenarnya), library melaporkan 0; lakukan hal yang sama.

Untuk banyak kelas, hitung metrik per kelas lalu rata-ratakan: rata-rata **macro** memberi bobot sama pada setiap kelas (kelas langka dihitung sama dengan kelas umum), rata-rata **micro** menggabungkan semua jumlah.

## Kurva ROC dan AUC

Classifier probabilistik memberi skor, dan setiap ambang menghasilkan confusion matrix yang berbeda. **Kurva ROC** menggambar true positive rate terhadap **false positive rate** $FP/(FP+TN)$ untuk setiap ambang. Luas di bawahnya, **ROC-AUC**, punya makna yang rapi:

<!-- formula: ROC-AUC sebagai probabilitas peringkat -->
$$\text{AUC} = P\big(\text{skor}(\text{positif acak}) > \text{skor}(\text{negatif acak})\big)$$

(skor yang sama dihitung setengah). 0.5 berarti menebak acak, 1.0 berarti peringkat sempurna. AUC tidak bergantung pada ambang atau penskalaan ulang skor, jadi menjadi ringkasan kualitas peringkat yang baik. Dengan ketidakseimbangan berat, **kurva precision–recall** dan average precision-nya lebih informatif, karena false positive rate tetap kecil bahkan ketika false positive membanjiri true positive.

<!-- viz: threshold -->

## Metrik regresi

<!-- formula: MAE dan RMSE -->
$$\text{MAE} = \frac1n\sum_i|y_i - \hat y_i|, \qquad \text{RMSE} = \sqrt{\frac1n\sum_i (y_i - \hat y_i)^2}$$

Keduanya dalam satuan target. RMSE lebih keras menghukum error besar; MAE tahan terhadap outlier dan diminimalkan oleh median, bukan rata-rata. $R^2$ ([regresi linear](#/lesson/linear-regression)) tidak bersatuan. Untuk peramalan dengan ketidakpastian, lihat quantile loss di [deret waktu](#/lesson/time-series).

## Memilih metrik

Putuskan **sebelum** membuat model, berdasarkan biaya setiap jenis kesalahan. Lalu bandingkan setiap model dengan baseline sederhana pada metrik yang sama, pada data yang belum pernah dilihat model-model itu.

<!-- exercise: prf | Precision, recall, dan F1 -->
Tulis `confusion(y_true, y_pred)` yang mengembalikan `(tp, fp, fn, tn)` sebagai bilangan bulat untuk label 0/1, dan `precision_recall_f1(y_true, y_pred)` yang mengembalikan tiga float. Kembalikan 0.0 untuk metrik apa pun yang penyebutnya nol.

~~~checks
2 TP, 1 FP, 1 FN, 4 TN
precision 2/3, recall 2/3, F1 2/3
tidak memprediksi positif sama sekali memberi 0 di semua metrik, bukan error pembagian
F1 adalah rata-rata harmonik precision dan recall
~~~
<!-- /exercise -->

<!-- exercise: auc | ROC-AUC dengan menghitung pasangan -->
Tulis `roc_auc(y_true, scores)` dengan definisi peringkat: atas semua pasangan satu contoh positif dan satu contoh negatif, proporsi pasangan yang skor positifnya lebih tinggi, dengan skor yang sama dihitung setengah. Perbandingan vektor atas semua pasangan sudah cukup untuk ukuran tes di sini.

~~~checks
contoh klasik 4 titik memberi 0.75
peringkat sempurna memberi 1, peringkat terbalik memberi 0
skor konstan memberi 0.5
transformasi monoton pada skor mempertahankan AUC
skor acak memberi sekitar 0.5
~~~

<!-- hint: `pos[:, None] - neg[None, :]` memberi matriks selisih skor untuk setiap pasangan positif–negatif. -->
<!-- /exercise -->

<!-- quiz -->
1. Tes skrining penyakit sebaiknya melewatkan sesedikit mungkin pasien yang sakit. Metrik mana yang paling penting?
   - [ ] Precision
   - [x] Recall
   - [ ] Akurasi
   > Recall adalah proporsi positif sebenarnya yang tertangkap. Tes lanjutan bisa memilah alarm palsu; yang terlewat mungkin tidak diobati.
2. 1% email adalah phishing. Sebuah model punya akurasi 99,2%. Apa yang perlu kamu periksa sebelum merayakannya?
   - [x] Precision dan recall pada kelas phishing, karena memprediksi "tidak pernah phishing" saja sudah memberi 99%
   - [ ] Apakah akurasinya di atas 99,5%
   - [ ] Waktu pelatihan model
   > Dengan positif yang langka, akurasi didominasi oleh kelas mayoritas yang mudah.
3. ROC-AUC sebuah model bernilai 0.85. Apa artinya?
   - [ ] Model benar 85% dari waktu
   - [x] Contoh positif yang dipilih acak mendapat skor lebih tinggi daripada contoh negatif yang dipilih acak 85% dari waktu
   - [ ] Pada ambang terbaik, 85% positif tertangkap
   > AUC mengukur kualitas peringkat atas semua ambang, bukan akurasi pada satu ambang tertentu.
4. Error prediksi harga rumahmu memuat beberapa kesalahan sangat besar pada rumah mewah. Metrik mana yang paling sedikit terpengaruh?
   - [x] MAE
   - [ ] RMSE
   - [ ] MSE
   > Pengkuadratan membuat error besar mendominasi MSE dan RMSE; error mutlak hanya bertambah secara linear.
<!-- /quiz -->
