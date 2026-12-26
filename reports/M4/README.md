# Milestone 4: Pengembangan Model Churn Telco

Pada M4, kami membandingkan Random Forest dengan HistGradientBoosting yang dituning. Rancangan dan hasil lengkapnya ada di [notebook M4](../../notebooks/06_advanced_experiments.ipynb).

## Identitas proyek

| Informasi | Nilai |
|---|---|
| Project ID | A06 |
| Judul | Analisis dan Prediksi Churn Pelanggan Telekomunikasi |
| Kelas | IF-A |
| Kelompok | Telco |
| Anggota | Carlos Leonardo J. Dongoran (231111859); Yohanes Cornelius Willfredi Simanjuntak (231111676); Radhit Maulana (231110680) |
| Dataset | Telco Customer Churn, 7.043 pelanggan |

## Diagnosis model sebelumnya

Di M2, Random Forest memperoleh PR-AUC tertinggi (0,6621), sedangkan LinearSVC balanced memperoleh Recall tertinggi (0,8027). Di M3, penambahan fitur menghasilkan PR-AUC tertinggi secara nominal sebesar 0,6621, tetapi selisih dari fitur asli kecil dan belum menunjukkan peningkatan yang meyakinkan.

Keterbatasan yang menjadi dasar eksperimen ini:

- Recall dan Precision Random Forest menunjukkan trade-off pada threshold 0,5; konsekuensi false negative/false positive perlu dibaca bersama kapasitas retensi.
- Milestone 3 menunjukkan bahwa penambahan fitur engineered tidak memberi peningkatan yang meyakinkan; pemilihan fitur mutual information juga memiliki keterbatasan dalam perlakuan fitur diskret.
- Hasil repeated cross-validation belum menguji generalisasi temporal dan tidak menggantikan holdout independen.
- HistGradientBoosting pernah diuji sebagai model dasar pada Milestone 1, tetapi belum dibandingkan setelah tuning nested di bawah protokol Milestone 4.

## Desain eksperimen

| Eksperimen | Model | Pengaturan |
|---|---|---|
| A - Previous Best | Random Forest | `n_estimators=200`, `max_depth=10`, `min_samples_leaf=10`, `class_weight='balanced_subsample'`, seed 42 |
| B - Advanced Model | HistGradientBoosting | Grid search nested untuk `max_iter` 50/100/150 dan `max_leaf_nodes` 7/15/31; `learning_rate` tetap 0,05 |

Kedua model menggunakan dataset Telco yang sama, 21 fitur termasuk `TenureGroup` dan `TotalServices`, preprocessing `StandardScaler` dan `OneHotEncoder` di dalam pipeline, serta daftar fold luar yang sama. Evaluasi memakai `RepeatedStratifiedKFold` 5-fold × 2 pengulangan (10 outer splits). HistGradientBoosting dituning pada training fold dengan inner `StratifiedKFold` 3-fold dan `average_precision`; fold uji luar tidak dipakai memilih parameter. Grid mencakup sembilan kombinasi dan menambahkan kandidat yang lebih sederhana daripada kombinasi terpilih sebelumnya, tanpa mengubah batas train/test atau protokol tuning nested.

**Batas evaluasi:** batas `TenureGroup` dipilih setelah EDA pada seluruh dataset melihat pola churn. Nested tuning menjaga pemilihan hyperparameter di dalam fold, tetapi tidak menghilangkan pengaruh keputusan fitur tersebut; hasil ini masih eksploratif.

Metrik yang dilaporkan adalah Accuracy, Precision, Recall, F1-score, ROC-AUC, dan PR-AUC. PR-AUC menjadi metrik utama karena churn adalah kelas minoritas. Metrik berbasis kelas dihitung pada threshold 0,5 hanya sebagai deskripsi titik operasi; metrik itu bukan dasar pemilihan model karena bobot kelas kedua model berbeda.

**Perbedaan konfigurasi kelas:** Random Forest menggunakan `balanced_subsample`, sedangkan HistGradientBoosting dijalankan tanpa bobot kelas eksplisit agar kode tetap kompatibel dengan rentang versi scikit-learn yang didukung proyek. Ini merupakan batas perbandingan yang perlu dipertimbangkan saat menilai Precision dan Recall.

## Status hasil dan interpretasi

Notebook dan CSV/JSON terbaru menggunakan grid sembilan kombinasi (`max_iter` 50/100/150 dan `max_leaf_nodes` 7/15/31). Pada 10 outer split, HistGradientBoosting memperoleh PR-AUC rata-rata 0,6625 dan Random Forest 0,6615. Selisihnya kecil. PDF M4 yang tersimpan berasal dari run sebelumnya dan belum cocok dengan grid terbaru; gunakan CSV, JSON, dan notebook sebagai sumber angka saat ini.

Belum ada rekomendasi model atau threshold operasional. PR-AUC menjadi metrik utama untuk membandingkan kemampuan pemeringkatan; Precision, Recall, dan F1 pada threshold 0,5 hanya menggambarkan titik operasi di bawah konfigurasi kelas yang berbeda. Tetapkan biaya false positive/false negative dan kapasitas intervensi, pilih threshold pada data pengembangan, lalu evaluasi pilihan pada holdout independen. Hasil repeated-CV bersifat deskriptif dan bukan bukti generalisasi ke periode mendatang.

## Keterbatasan

- Dataset adalah satu snapshot tanpa horizon prediksi temporal; evaluasi ini belum membuktikan kinerja pada periode atau perusahaan lain.
- HistGradientBoosting tidak menerima bobot kelas eksplisit dalam eksperimen ini, sedangkan Random Forest memakai `balanced_subsample`.
- Simpangan baku dan frekuensi fold yang menang bukan interval kepercayaan independen karena fold repeated-CV saling berkaitan.
- Belum ada holdout temporal independen atau uji dampak intervensi retensi.
- Tuning hanya mencakup grid yang dicatat di notebook; parameter lain belum dieksplorasi.
- `fit_seconds` mengukur fit pipeline/model terpilih; `search_seconds` mengukur waktu total GridSearchCV termasuk refit akhir dan tidak dijumlahkan dengan waktu fit.

## Artefak

- [Notebook eksperimen](../../notebooks/06_advanced_experiments.ipynb)
- [Laporan Milestone 4 (PDF; hasil eksekusi sebelumnya)](laporan_milestone4.pdf)
- [Ringkasan perbandingan model](../../results/tables/m4/perbandingan_model_milestone4.csv)
- [Skor dan parameter per fold](../../results/tables/m4/skor_fold_milestone4.csv)
- [Analisis kesalahan per segmen](../../results/error_analysis/m4/analisis_error_milestone4.csv)
- [Konfigurasi dan versi pustaka](../../results/evaluation/m4/konfigurasi_model_milestone4.json)
- [Visualisasi perbandingan](../../results/figures/m4/perbandingan_model_milestone4.png)

## Menjalankan notebook

Pasang environment proyek dari `requirements.txt`, jalankan JupyterLab dari root repository, buka notebook Milestone 4, lalu jalankan semua sel dari atas ke bawah. Dataset dibaca langsung dari `data/raw/Churn_Customer_telco.zip`; notebook menyimpan artefak ke `results/tables/m4/`.

Laporan PDF merangkum desain, hasil aktual, visualisasi, diagnosis kesalahan, keterbatasan, dan rekomendasi kandidat untuk P12.
