# Hasil satu eksekusi notebook

Berkas di sini dihasilkan oleh `docs/CNNVis.ipynb`, dengan dataset asli `data/hour.csv`. Jangan mengedit angka secara manual; jalankan ulang notebook untuk memperbaruinya. Laporan membaca tabel di `docs/latex/generated/` yang dibuat pada eksekusi yang sama.

| Berkas | Isi |
| --- | --- |
| `workingday_benchmark.csv` | Seluruh 15 encoding, fitur citra latih, metrik uji, waktu, epoch, dan hitungan konfusi untuk pola harian |
| `anomaly_benchmark.csv` | Hasil sama untuk label anomali buatan |
| `multivariate_rpm.csv` | Eksperimen tambahan RPM empat kanal |
| `pearson_correlations.csv` | Pearson r, R², dan p dua sisi dari angka penuh, per fitur/tugas |
| `predictions.csv` | Prediksi dan skor per tanggal uji untuk 31 model |
| `training_histories.json` | Riwayat loss/akurasi latih dan validasi setiap model |
| `split_overview.csv` | Tanggal, ukuran split, dan komposisi kelas |
| `visual_example_statistics.csv` | Mean/SD/Count dan tanggal contoh pada gambar distribusi |
| `timing_summary.csv` | Rerata waktu encoding/CNN dan estimasi hipotetis biaya trial yang dilewati |
| `run_metadata.json` | Hash dataset, versi pustaka, seed, konfigurasi, dan split |

Akurasi, balanced accuracy, precision, recall, F1, dan ROC-AUC pada CSV dinyatakan dalam **persen**. Skor probabilitas, Brier score, dan binary cross-entropy tetap dalam satuan aslinya. F1/precision/recall mengacu pada kelas 1: hari kerja atau anomali. Epoch terbaik ditentukan oleh loss validasi, bukan akurasi uji.

Fitur Mean/SD/Count/L2 memakai data **latih**. Kurva distribusi pada gambar adalah normal terpasang, bukan distribusi empiris. Label anomali dibuat dari aturan simpangan terhadap histori; 60 hari latih awal memakai warm-up retrospektif. Hasil korelasi dan peringkat uji bersifat eksploratif. Lihat notebook/laporan untuk batas interpretasinya.
