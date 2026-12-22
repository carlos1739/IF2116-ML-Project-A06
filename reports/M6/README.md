# Milestone 6: Penalaan Hyperparameter dan Pemilihan Model

Di M6, kami membandingkan Logistic Regression sebagai baseline dengan Random Forest dan HistGradientBoosting yang dituning. Ketiganya diuji dengan rancangan evaluasi yang sama; notebook dan hasilnya ditautkan di [bagian artefak](#berkas-hasil).

## Identitas proyek

| Informasi | Nilai |
|---|---|
| Project ID | A06 |
| Judul | Analisis Prediksi Churn Pelanggan Telekomunikasi |
| Kelas | IF-A |
| Kelompok | Telco |
| Anggota | CARLOS LEONARDO J. DONGORAN, YOHANES CORNELIUS WILLFREDI SIMANJUNTAK, Radhit Maulana |
| Dataset | Telco Customer Churn, 7.043 pelanggan |

Hasil M1-M5 menjadi konteks, tetapi tidak selalu dapat dibandingkan langsung karena fitur dan protokol evaluasinya berbeda. Untuk memilih model final, M6 membandingkan tiga kandidat pada rancangan yang sama.

## Rancangan eksperimen

- `TotalServices` dihitung dari kolom layanan tanpa memakai target. `TenureGroup` tidak digunakan karena batas kategorinya ditentukan setelah EDA melihat label churn.
- Preprocessing numerik dan kategorikal berada di dalam `Pipeline`. Scaler dan encoder dipelajari ulang hanya dari data training pada setiap fold.
- Outer CV memakai `RepeatedStratifiedKFold` 5-fold dengan 2 pengulangan. Inner CV memakai `StratifiedKFold` 3-fold. Keduanya menggunakan seed 42.
- PR-AUC (`average_precision`) menjadi metrik utama untuk memilih parameter.
- Random Forest dan HistGradientBoosting masing-masing diuji dengan 8 kombinasi `GridSearchCV`. Logistic Regression menjadi baseline dan tidak dituning.
- Inner CV memilih parameter dan kandidat pada setiap outer fold. Outer test fold hanya digunakan untuk evaluasi.

**Tabel 1. Ruang pencarian dan metode tuning**

| Model | Metode | Parameter yang diuji | Jumlah kombinasi |
|---|---|---|---:|
| Logistic Regression | Baseline, tanpa tuning | Parameter default | 1 |
| Random Forest | `GridSearchCV` dalam nested CV | `n_estimators`: 150, 300; `max_depth`: 8, tanpa batas; `min_samples_leaf`: 5, 10 | 8 |
| HistGradientBoosting | `GridSearchCV` dalam nested CV | `max_iter`: 100, 150; `max_leaf_nodes`: 7, 15; `learning_rate`: 0.05, 0.1 | 8 |

Untuk Random Forest dan HistGradientBoosting, setiap kombinasi diuji pada 3 inner fold, sehingga satu pencarian memerlukan 24 inner fit per outer split, lalu satu refit. Grid Search dipilih karena ruang pencarian tiap model hanya berisi 8 kombinasi dan seluruhnya masih dapat diuji. Random Search atau Optuna tidak diperlukan untuk ruang sekecil ini.

## Hasil

Nilai berikut adalah rata-rata ± simpangan baku dari 10 outer fold. Karena fold berulang saling berkaitan, simpangan baku ini bersifat deskriptif dan bukan interval kepercayaan.

**Tabel 2. Parameter terpilih pada tuning seluruh data pengembangan**

| Model | Parameter untuk refit | PR-AUC inner CV (rata-rata ± SD) |
|---|---|---:|
| Logistic Regression (baseline) | Tidak dituning | 0,6557 ± 0,0074 |
| Random Forest | `n_estimators=300`, `max_depth=8`, `min_samples_leaf=10` | 0,6598 ± 0,0112 |
| HistGradientBoosting | `max_iter=150`, `max_leaf_nodes=7`, `learning_rate=0.05` | 0,6644 ± 0,0151 |

Skor pada Tabel 2 digunakan untuk memilih konfigurasi pada data pengembangan, bukan untuk mengestimasi performa pada data baru.

**Tabel 3. Perbandingan model berdasarkan outer CV**

| Model | PR-AUC | ROC-AUC | Recall pada threshold 0,5 | Waktu refit rata-rata |
|---|---:|---:|---:|---:|
| Logistic Regression (baseline, tanpa tuning) | 0,6559 ± 0,0230 | 0,8449 ± 0,0132 | 0,5521 ± 0,0314 | 0,354 detik |
| Random Forest (dituning) | 0,6614 ± 0,0222 | 0,8476 ± 0,0120 | 0,7713 ± 0,0237 | 6,298 detik |
| HistGradientBoosting (dituning) | **0,6628 ± 0,0204** | **0,8481 ± 0,0126** | 0,5318 ± 0,0266 | **1,652 detik** |

**Gambar 1. PR-AUC outer CV dan waktu refit rata-rata.** [Lihat grafik](../../results/figures/m6/perbandingan_model_milestone6.png). Error bar pada PR-AUC menunjukkan simpangan baku antar-fold; grafik waktu menunjukkan bahwa HGB lebih cepat di-refit daripada RF pada run ini.

**Tabel 4. Ringkasan perbandingan konfigurasi dan keputusan**

| Model | Ringkasan konfigurasi | Dipilih oleh inner CV | Keputusan |
|---|---|---:|---|
| Logistic Regression | Baseline linear, tidak dituning | 0/10 fold | Pembanding |
| Random Forest | 300 pohon; depth maks. 8; `min_samples_leaf=10` | 4/10 fold | Pembanding |
| HistGradientBoosting | 150 iterasi; maksimal 7 leaf nodes; `learning_rate=0.05` | 6/10 fold | Final |

Logistic Regression hanya menjadi baseline pembanding, bukan kandidat dalam aturan seleksi inner CV; karena itu model ini tidak masuk hitungan 10 fold.

Inner CV memilih HistGradientBoosting pada 6 dari 10 outer fold dan Random Forest pada 4 fold. Dengan aturan tersebut, HistGradientBoosting menjadi model yang dipakai pada M7. Untuk membandingkan performa, gunakan hasil outer CV pada Tabel 3; skor inner CV pada Tabel 2 dipakai memilih parameter.

Pada outer CV, rata-rata PR-AUC HGB sedikit lebih tinggi daripada Random Forest, tetapi selisihnya kecil dan tidak membuktikan keunggulan statistik. Random Forest memiliki recall lebih tinggi pada threshold 0,5. Threshold ini hanya digunakan sebagai titik pembanding; keputusan retensi memerlukan informasi tentang biaya false positive, false negative, dan kapasitas tindak lanjut.

**Tabel 5. Alasan pemilihan model final**

| Pertimbangan | Bukti pada hasil | Makna |
|---|---|---|
| Performa | PR-AUC outer CV HGB 0,6628 ± 0,0204 | Metrik utama sesuai karena kelas churn lebih sedikit. |
| Stabilitas seleksi | HGB dipilih pada 6 dari 10 outer fold; SD PR-AUC 0,0204 | HGB paling sering dipilih, tetapi ini tidak menjamin hasil yang sama pada data baru. |
| Kompleksitas | 150 iterasi dan maksimal 7 leaf nodes | Konfigurasi final dapat diperiksa dan dibandingkan dengan kandidat lain. |
| Efisiensi | Waktu refit rata-rata 1,652 detik; pencarian rata-rata 43,757 detik | Waktu refit dan pencarian dicatat terpisah. |
| Kesesuaian proyek | Memeringkat risiko churn dengan PR-AUC sebagai metrik utama | Threshold operasional belum ditetapkan karena biaya FP/FN dan kapasitas retensi belum diketahui. |
| Keterbatasan | Satu snapshot; fold repeated CV saling berkaitan; data sudah digunakan di milestone sebelumnya | Hasil ini bukan holdout independen dan belum membuktikan generalisasi ke periode baru. |

## Batasan

- Dataset yang sama sudah digunakan pada milestone sebelumnya. Nested CV membantu memisahkan tuning dan evaluasi, tetapi tidak mengubah dataset ini menjadi holdout yang belum pernah dilihat.
- Fold repeated CV saling terkait. Perbedaan kecil dan simpangan baku tidak membuktikan keunggulan statistik atau generalisasi temporal.
- Random Forest memakai `balanced_subsample`, sedangkan HistGradientBoosting tidak memakai bobot kelas eksplisit; perbandingan Precision/Recall/F1 perlu mempertimbangkan perbedaan ini.
- Run ini memakai Python 3.11.9, scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.4.6, SciPy 1.15.2, dan Matplotlib 3.11.2. Versi ini dicatat di `requirements.txt`.

## Berkas hasil

- [Perbandingan model](../../results/tables/m6/perbandingan_model_milestone6.csv)
- [Skor setiap outer fold](../../results/tables/m6/skor_fold_milestone6.csv)
- [Hasil tuning per model dan fold](../../results/tables/m6/hasil_tuning_milestone6.csv)
- [Hasil aturan seleksi model pada outer folds](../../results/tables/m6/seleksi_model_outer_milestone6.csv)
- [Justifikasi model final](../../results/tables/m6/justifikasi_model_final_milestone6.csv)
- [Konfigurasi dan versi runtime](../../results/evaluation/m6/konfigurasi_milestone6.json)
- [Grafik perbandingan model](../../results/figures/m6/perbandingan_model_milestone6.png)

Untuk memperbarui berkas hasil, jalankan semua sel [notebook M6](../../notebooks/07_hyperparameter_tuning.ipynb) dari atas ke bawah dengan dependensi yang tercatat di `requirements.txt`. Notebook mencari dataset dari root repository maupun dari folder `notebooks/`.
