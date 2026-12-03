# CNNVisSiscer

Visualisasi **time-series → citra 2D → CNN (`Conv2D`) → insight** pada UCI Bike Sharing Dataset. Data tetap menggunakan `data/hour.csv`; tidak ada penggantian dataset, imputasi, atau penambahan anomali sintetis.

Pengerjaan awal sudah memakai CNN 1D. Revisi melengkapi **representasi citra 2D** yang diminta pada contoh dosen: **RPM, GADF, GASF, dan MTF**, perbandingan intra/inter-kelas, kurva distribusi berdampingan dengan heatmap, dan analisis hubungan fitur citra dengan akurasi CNN.

Bahan pengumpulan:

- [Laporan PDF](docs/LaporanInsight.pdf): teori, delapan figur, evaluasi seluruh encoding, insight, dan batas interpretasi.
- [Notebook lengkap](docs/CNNVis.ipynb): penjelasan bahasa Indonesia, kode mandiri tanpa impor `src/`, serta output tersimpan.
- [Hasil numerik](docs/results/): CSV, prediksi harian, riwayat pelatihan, dan metadata eksperimen yang menjadi sumber angka laporan.
- [Sumber LaTeX dan gambar vektor](docs/latex/README.md).

## Menjalankan proyek

Gunakan Python 3.10–3.13 dan virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.main
```

Jalankan dari root repositori. Menu menyediakan pelatihan model baru, benchmark 15 encoding beserta Pearson, dan pemuatan model Conv2D tersimpan. Artefak CLI masuk ke `output/<kategori>/<nama>/`. Model Conv1D lama di `output/` merupakan artefak pengerjaan sebelumnya; eksperimen revisi notebook disimpan terpisah di `output/visualization/notebook_cnn2d/`.

Untuk mengulang **seluruh notebook pada kernel baru**, menyimpan output, dan membangun PDF pengumpulan:

```bash
python -m pip install -r requirements-notebook.txt
python scripts/reproduce.py --pdf
```

Pelatihan 31 model memerlukan beberapa menit pada CPU. Opsi `--pdf` memerlukan `latexmk` dan `pdflatex`. Tanpa opsi itu, notebook tetap mengekspor CSV, delapan PDF figur, serta tabel LaTeX. Notebook juga dapat dijalankan langsung melalui **Restart Kernel → Run All** di Jupyter/VS Code. Kompilasi laporan dari hasil yang sudah tersedia:

```bash
make -C docs/latex
```

Perintah ini juga menyalin PDF terbaru ke `docs/LaporanInsight.pdf`. Versi pustaka dan konfigurasi eksperimen tersimpan di `docs/results/run_metadata.json`; angka akurasi dapat berubah bila lingkungan diubah.

## Data dan tugas analisis

`hour.csv` berisi **17.379 pengamatan pada 731 tanggal**. Sebanyak **655 hari** memiliki jam 00–23 lengkap; 76 tanggal yang tidak lengkap dilewati agar sumbu matriks selalu menunjuk jam yang sama. Berkas sumber tetap utuh, dengan SHA-256:

```text
e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f
```

| Split | Hari lengkap | Rentang tanggal | Libur / Kerja | Normal / Anomali |
| --- | ---: | --- | --- | --- |
| Latih | 455 | 2011-01-01 – 2012-06-08 | 147 / 308 | 338 / 117 |
| Validasi | 80 | 2012-06-09 – 2012-08-27 | 25 / 55 | 58 / 22 |
| Uji | 120 | 2012-08-28 – 2012-12-31 | 40 / 80 | 72 / 48 |

- **`workingday`**: label resmi `workingday=0` (libur/akhir pekan) vs `1` (hari kerja). Masukan adalah jumlah penyewaan `cnt` per jam.
- **`anomaly`**: label buatan `max(abs(z[7:22])) >= 2.2`, dengan `z=(cnt−median)/IQR` dari tipe hari yang sama dalam 90 **hari lengkap sebelumnya**. Median dan IQR dibatasi minimum 5; masukan encoding adalah `3+z`. Offset 3 merupakan pilihan desain yang memengaruhi MTF Normal.

**Warm-up:** 60 hari pertama latih memakai profil retrospektif dari 90 hari pertama latih. Setelah itu, termasuk seluruh validasi/uji, referensi hanya memakai hari sebelumnya. Profil uji dapat memakai observasi hari uji yang telah lewat, tanpa melatih ulang CNN. Prosedur ini bukan detektor online yang sepenuhnya kausal sejak hari pertama. Label anomali tidak mewakili kejadian nyata yang telah diverifikasi.

## Encoding dan CNN

| Encoding | Isi piksel | Rentang |
| --- | --- | --- |
| RPM | Selisih relatif `x[j]−x[i]`, setelah z-score/PAA dan penskalaan | −1 hingga 1 |
| GADF | `sin(phi[i]−phi[j])`, setelah min–max dan `phi=arccos(x)` | −1 hingga 1 |
| GASF | `cos(phi[i]+phi[j])` | −1 hingga 1 |
| MTF | Peluang transisi antarbin pada pasangan waktu | 0 hingga 1 |

MTF menggunakan strategi `uniform`, `quantile`, dan `normal`, masing-masing dengan 2/4/6/8 bin: total **15 konfigurasi** bersama RPM/GADF/GASF. MTF Normal menerapkan tepi kuantil normal standar langsung ke sinyal; pada hitungan mentah yang jauh di atas nol, banyak citra menjadi seragam. Ini contoh ketidakcocokan skala input, bukan bukti umum bahwa MTF Normal buruk. PAA tersedia pada CLI; benchmark laporan memakai faktor 1 (tanpa reduksi).

CNN menerima matriks angka `(24,24,1)`, atau `(24,24,4)` untuk `cnt,temp,hum,windspeed`. Colormap hanya untuk tampilan, tidak masuk ke model.

```text
Conv2D(16, 3×3, same, ReLU) → MaxPool(2×2)
Conv2D(32, 3×3, same, ReLU) → MaxPool(2×2)
Conv2D(64, 3×3, same, ReLU) → MaxPool(2×2)
Flatten → Dense(128, ReLU) → Dense(1, sigmoid)
```

Adam `lr=0.001`, binary cross-entropy, batch 32, maksimum 35 epoch pada benchmark, early stopping `val_loss` dengan patience 10 dan pemulihan bobot terbaik, seed 42. Statistik pemisahan citra dihitung **hanya pada data latih**. Pengujian memakai 120 hari terakhir dengan ambang prediksi 0,5.

## Membaca hasil dengan tepat

Kurva pada gambar distribusi adalah **kurva normal terpasang berdasarkan mean/SD matriks**, mengikuti gaya referensi; bukan histogram atau KDE. Count adalah banyak nilai piksel berbeda setelah pembulatan lima desimal. Jarak L2 memakai maksimal 40 citra per kelas dan normalisasi tiap citra ke `[0,1]`.

Korelasi Pearson memasangkan fitur citra latih dengan akurasi uji pada 15 encoding. Ini analisis eksploratif, belum merupakan prosedur seleksi encoding yang divalidasi pada data baru. Nilai p tidak dikoreksi untuk pengujian berganda, dan varian MTF saling berkerabat. Estimasi penghematan waktu berlaku hipotetis jika satu trial CNN dapat dilewati; benchmark tetap melatih semua kandidat.

Hasil satu seed/split tidak membuktikan keunggulan atas Conv1D atau semua model sederhana. Label anomali diturunkan dari sinyal input yang sama; aturan pembuat label sendiri akan cocok 100% dengan labelnya. Batas interpretasi lengkap ada di notebook dan laporan.

## Validasi

```bash
python -m unittest -v test_numerical
```

Pengujian mencakup sifat matematis encoding, rentang probabilitas, segmen konstan, metrik klasifikasi, split dan keutuhan CSV, fitur hanya dari latih, serta tidak adanya pengaruh observasi uji masa depan terhadap profil anomali hari sebelumnya.

## Referensi

- Chen & Shi (2019), *A deep learning framework for time series classification using Relative Position Matrix and Convolutional Neural Network*, Neurocomputing 359, 384–394. DOI: [10.1016/j.neucom.2019.06.032](https://doi.org/10.1016/j.neucom.2019.06.032).
- Rahadian, Bandong, Widyotriatmo & Joelianto (2023), *Image encoding selection based on Pearson correlation coefficient for time series anomaly detection*, Alexandria Engineering Journal 82, 304–322. DOI: [10.1016/j.aej.2023.09.070](https://doi.org/10.1016/j.aej.2023.09.070).
