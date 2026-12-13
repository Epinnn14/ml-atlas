---
title: Meregularisasi jaringan saraf
summary: Jaringan besar bisa menghafal apa saja, bahkan label acak. Weight decay, dropout, early stopping, augmentasi data, dan label smoothing, apa yang dilakukan masing-masing dan cara menggabungkannya.
---

## Jaringan bisa menghafal

Jaringan besar yang dilatih cukup lama mencapai loss latih hampir nol bahkan ketika labelnya diacak: ia sekadar menghafal. Namun jaringan yang sama tergeneralisasi dengan baik pada data sungguhan. Regularisasi memiringkan keseimbangan ke arah pola yang tergeneralisasi. Diagnosisnya sama seperti di [pelajaran bias–varians](#/lesson/bias-variance): selisih yang makin lebar antara loss latih dan loss validasi.

## Weight decay

Tambahkan $\frac{\lambda}{2}\lVert\boldsymbol\theta\rVert^2$ ke loss, seperti di [regresi ridge](#/lesson/regularization). Dengan SGD, ini mengecilkan setiap bobot dengan faktor konstan setiap langkah:

<!-- formula: Weight decay -->
$$\boldsymbol\theta \leftarrow (1 - \eta\lambda)\,\boldsymbol\theta - \eta\,\nabla L$$

Dengan Adam, terapkan secara terpisah, seperti di AdamW ([optimizer](#/lesson/optimizers)). Nilai yang umum: $10^{-4}$ sampai $10^{-1}$ untuk AdamW. Bias dan parameter normalisasi biasanya dikecualikan.

## Dropout

Selama pelatihan, jadikan output setiap unit nol dengan probabilitas $p$, secara independen di setiap forward pass. Jaringan tidak bisa bergantung pada satu unit pun dan mempelajari fitur yang berlebih; ini seperti melatih ensemble berisi banyak jaringan yang ditipiskan yang berbagi bobot. Saat tes semua unit dipakai.

Skalanya harus sama antara pelatihan dan tes. **Inverted dropout** menskalakan ulang unit yang tersisa selama pelatihan, jadi tidak ada yang berubah saat tes:

<!-- formula: Inverted dropout -->
$$\mathbf h_{\text{train}} = \frac{\mathbf m\odot\mathbf h}{1 - p}, \quad m_j\sim\text{Bernoulli}(1 - p), \qquad \mathbf h_{\text{test}} = \mathbf h$$

Nilai harapan setiap unit lalu sama di kedua mode. $p$ yang umum: 0.1 di Transformer, 0.5 di jaringan fully connected yang lebih lama.

<!-- viz: dropout -->

## Early stopping

Pantau loss validasi setiap epoch dan simpan bobot dari epoch terbaik. Berhenti ketika loss itu tidak membaik selama sejumlah epoch yang disebut **patience**. Early stopping membatasi seberapa jauh bobot berpindah dari nilai awalnya yang kecil, efek yang mirip dengan regularisasi L2, dan hampir gratis.

## Augmentasi data

Regularizer yang paling efektif adalah data tambahan. Augmentasi menciptakan contoh baru yang masuk akal dari contoh yang ada dengan transformasi yang mempertahankan label: membalik, memotong, rotasi kecil, dan perubahan warna untuk gambar; noise, pergeseran waktu, dan perubahan kecepatan untuk audio; penggantian sinonim atau terjemahan bolak-balik untuk teks. Augmentasi menanamkan pengetahuan tentang invariansi ("kucing yang dibalik tetap kucing") langsung ke dalam data.

## Label smoothing

Latih terhadap target yang dilunakkan: taruh $1 - \varepsilon$ pada kelas yang benar dan sebarkan $\varepsilon$ secara merata ke semua $K$ kelas:

<!-- formula: Label smoothing -->
$$y^{\text{smooth}}_k = (1 - \varepsilon)\,[k = y] + \frac{\varepsilon}{K}$$

Model tidak lagi diberi hadiah karena mendorong logit ke tak hingga, yang mengurangi rasa terlalu yakin dan sering memperbaiki [kalibrasi](#/lesson/calibration-uncertainty).

<!-- exercise: dropout | Inverted dropout -->
Tulis `dropout(h, p, training, rng)`. Dalam mode latih, ambil `mask = rng.uniform(size=h.shape) >= p` dan kembalikan `h * mask / (1 - p)`. Dalam mode evaluasi, atau ketika `p == 0`, kembalikan `h` tanpa perubahan.

~~~checks
mode evaluasi mengembalikan input-nya
sekitar proporsi p dari unit menjadi nol
unit yang tersisa diskalakan dengan 1/(1 - p), jadi rata-ratanya tidak berubah
memakai mask = rng.uniform(size=h.shape) >= p
~~~
<!-- /exercise -->

<!-- exercise: early-stopping | Early stopping dengan patience -->
Tulis `early_stop(val_losses, patience)` yang mensimulasikan pelatihan: telusuri loss validasi epoch demi epoch (nomor epoch mulai dari 0), ingat loss terbaik (terendah) beserta epoch-nya, dan berhenti segera setelah `patience` epoch berturut-turut tidak memperbaiki yang terbaik. Kembalikan `(best_epoch, stopped_epoch)`, dengan `stopped_epoch` epoch saat pelatihan berhenti, atau epoch terakhir jika tidak pernah berhenti. Hanya loss yang benar-benar lebih rendah yang dihitung sebagai perbaikan.

~~~checks
berhenti setelah 3 epoch tanpa perbaikan, sebelum melihat 0.69 yang muncul belakangan
dengan patience 4 ia bertahan melewati dataran dan menemukan epoch 6
tidak pernah berhenti pada kurva yang turun terus
mengulang nilai terbaik tidak mengatur ulang penghitungnya
~~~
<!-- /exercise -->

<!-- quiz -->
1. Mengapa inverted dropout membagi dengan $1 - p$ selama pelatihan?
   - [ ] Agar pelatihan lebih cepat
   - [x] Agar nilai harapan aktivasi sama saat pelatihan dan saat tes, ketika tidak ada unit yang dimatikan
   - [ ] Untuk mencegah gradien menghilang
   > Tanpa penskalaan ulang, lapisan berikutnya akan melihat input yang lebih besar saat tes daripada saat dilatih.
2. Loss latih terus turun tetapi loss validasi mulai naik di epoch 12. Dengan early stopping, bobot mana yang kamu simpan?
   - [x] Bobot dari epoch dengan loss validasi terendah, sekitar epoch 12
   - [ ] Bobot dari epoch terakhir
   - [ ] Bobot awal
   > Early stopping mengembalikan checkpoint terbaik menurut loss validasi.
3. Kamu melatih classifier gambar pada foto produk. Augmentasi mana yang berisiko?
   - [ ] Potongan kecil dan perubahan kecerahan
   - [x] Membalik gambar yang memuat teks, seperti label pada kemasan
   - [ ] Rotasi kecil
   > Augmentasi harus mempertahankan label. Teks yang dicerminkan bisa mengubah apa yang diperlihatkan gambar atau menciptakan contoh yang tidak realistis.
4. Apa yang dicegah oleh label smoothing?
   - [ ] Mempelajari kelas yang benar
   - [x] Mendorong logit ke tak hingga untuk mencapai probabilitas 1, yang membuat model terlalu yakin
   - [ ] Memakai dropout
   > Dengan target yang dilunakkan, titik optimumnya adalah selisih logit yang berhingga.
<!-- /quiz -->
