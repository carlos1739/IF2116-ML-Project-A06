# Milestone 2: Eksperimen Model dan Validasi Churn Telco

Dokumen ini menjelaskan eksperimen lanjutan pada [`notebook/milestone2_model_experiments.ipynb`](notebook/milestone2_model_experiments.ipynb). Untuk latar belakang proyek, pembersihan data, EDA, dan hasil awal, lihat [Milestone 1: Analisis Awal dan Baseline Prediksi Churn Telco](README_Milestone1_Analisis_Churn_Telco.md) dan [`notebook/milestone1_churn_baseline.ipynb`](notebook/milestone1_churn_baseline.ipynb).

## Tujuan

Membandingkan model tambahan dengan baseline dan kandidat Milestone 1 menggunakan data, preprocessing, pembagian fold, dan metrik yang konsisten. Tujuannya adalah menghasilkan perbandingan eksperimen yang dapat ditelusuri, bukan menetapkan model siap produksi.

## Protokol evaluasi

| Komponen | Pengaturan |
|---|---|
| Data | Telco Customer Churn, 7.043 pelanggan |
| Fitur | Fitur Milestone 1 ditambah `TenureGroup` dan `TotalServices` |
| Preprocessing | `StandardScaler` untuk numerik dan `OneHotEncoder` untuk kategorikal di dalam `Pipeline` |
| Validasi | `RepeatedStratifiedKFold`, 5 fold × 3 pengulangan, `random_state=42` |
| Metrik | Accuracy, Precision, Recall, F1, dan PR-AUC |
| Tuning model tambahan | `GridSearchCV` 3-fold dijalankan di dalam setiap fold luar dan memakai `average_precision` |

Model Milestone 1-baseline mayoritas, Logistic Regression, KNN, Decision Tree, Random Forest, dan HistGradientBoosting-dijalankan ulang sebagai pembanding. Sel reproduksi memeriksa apakah rata-rata metriknya masih dalam toleransi 0,005 dari hasil acuan Milestone 1.

**Batas evaluasi:** encoding, scaling, dan tuning dilakukan di dalam fold, tetapi batas `TenureGroup` berasal dari pola churn yang dilihat pada EDA seluruh dataset. Karena itu, hasil CV ini tetap eksploratif dan belum sepenuhnya bebas dari pengaruh pemilihan fitur berdasarkan target.

## Model tambahan dan hasil ringkas

Notebook menjalankan dua eksperimen model tambahan:

- **LinearSVC**, dengan dan tanpa `class_weight='balanced'`. Keduanya menala `C` pada `[0.01, 0.1, 1, 10]` menggunakan nested cross-validation.
- **Bernoulli Naive Bayes**, dengan `alpha` ditala pada `[0.1, 0.5, 1.0, 2.0]` menggunakan nested cross-validation.

Parameter terbaik dicatat untuk setiap fold luar. Pada hasil run terbaru, Random Forest memiliki PR-AUC rata-rata tertinggi di antara model yang dibandingkan (0,6621; dibulatkan menjadi 0,662). LinearSVC balanced memperoleh Recall tertinggi (0,8027), dengan Precision 0,5105. Hasil ini menunjukkan trade-off antara menangkap lebih banyak pelanggan churn dan ketepatan prediksi; model tambahan tidak harus mengungguli kandidat Milestone 1 agar eksperimennya informatif.

## Menjalankan notebook

Ikuti petunjuk instalasi dan penyiapan Python pada [README Milestone 1](README_Milestone1_Analisis_Churn_Telco.md#12-menjalankan-notebook), kemudian dari root repositori jalankan:

```powershell
jupyter lab
```

Buka `notebook/milestone2_model_experiments.ipynb` dan jalankan seluruh sel dari atas ke bawah. Notebook biasanya dijalankan dengan kernel terpisah dari Milestone 1. Jika variabel `telco` tidak tersedia, notebook memuat dan membersihkan dataset sendiri; jika arsip lokal tidak ditemukan, dibutuhkan koneksi internet.

## Hasil dan artefak

Hasil eksperimen yang disertakan di folder [`results/m2/`](results/m2/) adalah:

- [`perbandingan_model_milestone2.csv`](results/m2/perbandingan_model_milestone2.csv) - tabel metrik rata-rata dan standar deviasi tiap model.
- [`konfigurasi_eksperimen.json`](results/m2/konfigurasi_eksperimen.json) - protokol evaluasi, konfigurasi model, dan parameter tuning terpilih.

Notebook membuat atau memperbarui file tersebut di folder `results/m2/` repositori, baik saat dijalankan dari root maupun dari folder `notebook/`. Hasil dapat berbeda jika konfigurasi atau versi pustaka berubah; gunakan artefak dari eksekusi yang sama saat mengutip angka dalam laporan.

**Status run:** Notebook telah dijalankan ulang dari awal pada Python 3.11.9, NumPy 1.26.4, pandas 2.3.3, SciPy 1.17.1, dan scikit-learn 1.7.2. Versi tersebut dicatat di JSON, dan output notebook menyimpan hasil eksekusi ini. Cocokkan CSV, JSON, dan output notebook dari run yang sama saat mengutip hasil.

## Catatan interpretasi

- Kandidat Milestone 1 dijalankan tanpa tuning, sedangkan model tambahan menggunakan validasi bersarang. Perbedaan ini perlu disebut saat membandingkan hasil.
- PR-AUC menjadi metrik utama karena kelas churn lebih sedikit. Recall dan Precision melengkapi penilaian pada titik operasi bawaan setiap model. Untuk model berbasis probabilitas, titik operasi default umumnya setara dengan threshold 0,5; `LinearSVC` memakai batas `decision_function` sebesar 0, bukan threshold probabilitas 0,5.
- Fold pada repeated cross-validation saling berkaitan. Standar deviasi antar-fold bukan interval kepercayaan, dan selisih kecil tidak cukup untuk menyatakan satu model unggul.
- Laporkan hasil apa adanya, termasuk jika model tambahan tidak mengungguli baseline atau kandidat sebelumnya. Evaluasi ini belum membuktikan generalisasi ke periode baru atau kesiapan operasional.
