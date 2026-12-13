---
title: Inferensi kausal dan A/B testing
summary: Prediksi bertanya apa yang akan terjadi; keputusan bertanya apa yang akan terjadi jika kita bertindak. Potential outcome, mengapa eksperimen acak bekerja, confounding dan paradoks Simpson, serta memperkirakan efek dari data observasional dengan propensity score.
---

## Korelasi saja tidak cukup

Model yang memprediksi dengan baik tetap bisa memberi saran yang buruk. Pelanggan yang menerima diskon membeli lebih banyak, tetapi mungkin diskonnya dikirim ke pelanggan setia yang memang akan membeli. Rumah sakit dengan lebih banyak dokter per pasien punya angka kematian lebih tinggi, karena pasien yang paling sakit dibawa ke sana. Untuk memutuskan apakah akan bertindak, kita butuh **efek kausal** dari tindakan itu, bukan korelasinya.

## Potential outcome

Untuk setiap unit $i$ (pelanggan, pasien), bayangkan dua hasil: $Y_i(1)$ jika diberi perlakuan dan $Y_i(0)$ jika tidak. Efek individualnya $Y_i(1) - Y_i(0)$, tetapi kita hanya pernah melihat salah satu dari keduanya: **masalah mendasar inferensi kausal**. Kita tetap bisa memperkirakan **average treatment effect**:

<!-- formula: Average treatment effect -->
$$\text{ATE} = \mathbb E\big[Y(1) - Y(0)\big]$$

## Eksperimen acak

Jika perlakuan $T$ ditetapkan secara acak, ia independen dari potential outcome, jadi kelompok perlakuan dan kontrol sebanding dalam segala hal, terukur atau tidak. Maka selisih rata-rata yang sederhana adalah perkiraan ATE yang tidak bias:

<!-- formula: Estimator selisih rata-rata dan standard error-nya -->
$$\widehat{\text{ATE}} = \bar Y_{T=1} - \bar Y_{T=0}, \qquad \text{SE} = \sqrt{\frac{s_1^2}{n_1} + \frac{s_0^2}{n_0}}$$

Interval kepercayaan 95% kira-kira $\widehat{\text{ATE}} \pm 1.96\,\text{SE}$. Inilah **A/B test**. Aturan praktisnya:

- Tentukan metrik, efek minimum yang layak dideteksi, dan ukuran sampel **sebelum** memulai (perhitungan power). Berhenti begitu hasilnya tampak signifikan ("mengintip") menggelembungkan false positive.
- Acak unit yang tepat (pengguna, bukan tampilan halaman), dan periksa bahwa kelompok-kelompoknya seimbang dalam ukuran dan karakteristik sebelum perlakuan.
- Menguji 20 metrik pada level 5% akan menghasilkan sekitar satu hasil "signifikan" secara kebetulan; koreksi untuk perbandingan berganda atau tetapkan satu metrik utama.

## Confounding dan paradoks Simpson

Tanpa pengacakan, **confounder**, yaitu variabel yang memengaruhi perlakuan sekaligus hasil, menciptakan asosiasi palsu. **Paradoks Simpson** adalah kasus ekstremnya: sebuah perlakuan bisa tampak lebih buruk secara keseluruhan tetapi lebih baik di setiap subkelompok, karena ukuran subkelompoknya berbeda antar lengan. **Graf** kausal (DAG) membuat asumsi menjadi eksplisit: gambar panah untuk apa menyebabkan apa, lalu kondisikan pada variabel yang memblokir jalur "pintu belakang" antara perlakuan dan hasil, tetapi jangan pernah pada akibat dari perlakuan.

<!-- viz: simpson -->

## Data observasional: propensity score

Ketika eksperimen tidak mungkin dilakukan, kita bisa memperkirakan efek dari data observasional jika kita mengukur semua confounder $\mathbf x$ (**tidak ada confounding yang tidak terukur**, asumsi yang tidak bisa diperiksa dari data). **Propensity score** $e(\mathbf x) = P(T = 1\mid\mathbf x)$ adalah probabilitas mendapat perlakuan jika confounder-nya diketahui, biasanya dicocokkan dengan [regresi logistik](#/lesson/logistic-regression). **Inverse probability weighting** memberi bobot ulang setiap unit sehingga kelompok perlakuan dan kontrol masing-masing menyerupai seluruh populasi:

<!-- formula: Estimator inverse probability weighting -->
$$\widehat{\text{ATE}}_{\text{IPW}} = \frac1n\sum_{i=1}^{n}\Big[\frac{T_iY_i}{e(\mathbf x_i)} - \frac{(1-T_i)Y_i}{1 - e(\mathbf x_i)}\Big]$$

Unit yang diberi perlakuan padahal kecil kemungkinannya diberi perlakuan dihitung lebih berat, karena ia mewakili banyak unit serupa yang tidak diberi perlakuan. Propensity yang mendekati 0 atau 1 memberi bobot sangat besar dan perkiraan yang bernoise (kurangnya **overlap**). Estimator doubly robust menggabungkan IPW dengan model hasil dan tetap konsisten jika salah satunya benar.

Desain lain memanfaatkan eksperimen alami: difference-in-differences, regression discontinuity, variabel instrumental. Machine learning masuk lewat model hasil dan propensity yang fleksibel ("double machine learning") dan lewat perkiraan efek yang **heterogen**: siapa yang paling diuntungkan oleh perlakuan (uplift modelling).

<!-- exercise: ab-test | Menganalisis A/B test -->
Tulis `ab_test(y_treat, y_control)` yang mengembalikan `(ate, se, (lo, hi))`: selisih rata-rata, standard error-nya memakai varians sampel dengan `ddof=1`, dan interval 95% `ate ± 1.96 se`.

~~~checks
cocok dengan rumusnya pada contoh kecil
efek sebenarnya 0.3 pada 4000 pengguna per lengan terdeteksi
tanpa efek, interval 95% mencakup 0 di sekitar 95% eksperimen
~~~
<!-- /exercise -->

<!-- exercise: ipw | Inverse probability weighting -->
Dalam data observasional, pasien yang lebih sakit lebih mungkin diberi perlakuan. Tulis `naive_effect(T, Y)` (selisih rata-rata) dan `ipw_effect(T, Y, e)` memakai rumus IPW dengan propensity yang diketahui `e`. Tesnya membangkitkan data tempat perkiraan naif sangat bias dan IPW menemukan kembali efek sebenarnya.

~~~checks
perbandingan naif bahkan salah tanda
IPW dengan propensity sebenarnya menemukan kembali efek +2
dengan propensity konstan 0.5, IPW dan perkiraan naif sama dalam ekspektasi
~~~
<!-- /exercise -->

<!-- quiz -->
1. Mengapa mengacak perlakuan membuat selisih rata-rata menjadi perkiraan kausal yang tidak bias?
   - [x] Penetapan acak membuat perlakuan independen dari segala hal lain, sehingga kedua kelompok sebanding dalam semua variabel, terukur atau tidak
   - [ ] Menambah ukuran sampel
   - [ ] Menghilangkan semua noise dari hasil
   > Selisih hasil apa pun lalu hanya bisa berasal dari perlakuan (ditambah kebetulan, yang diukur oleh standard error).
2. Kamu memeriksa A/B test setiap pagi dan berhenti pada hari pertama p-value turun di bawah 0.05. Apa masalahnya?
   - [ ] Tidak ada, berhenti lebih awal menghemat uang
   - [x] Melihat berulang kali menggelembungkan tingkat false positive jauh di atas 5%
   - [ ] Tesnya tidak akan pernah menjadi signifikan
   > Fluktuasi acak pada suatu saat akan melewati ambangnya; tetapkan ukuran sampel sejak awal atau pakai metode sekuensial.
3. Sebuah perlakuan tampak merugikan secara keseluruhan tetapi membantu di setiap kelompok usia. Apa yang terjadi?
   - [x] Paradoks Simpson: usia adalah confounder yang tersebar berbeda antara kelompok yang diberi perlakuan dan yang tidak
   - [ ] Kesalahan perhitungan
   - [ ] Perlakuannya tidak berpengaruh
   > Menggabungkan atas sebuah confounder bisa membalik arah sebuah asosiasi.
4. Apa yang dibutuhkan inverse probability weighting agar memberi efek yang tidak bias?
   - [ ] Eksperimen acak
   - [x] Semua confounder terukur dan dipakai dalam model propensity, dan setiap unit punya peluang mendapat perlakuan mana pun
   - [ ] Hasilnya biner
   > Confounding yang tidak terukur dan kurangnya overlap sama-sama merusaknya, dan keduanya tidak bisa diperbaiki dengan data tambahan.
<!-- /quiz -->
