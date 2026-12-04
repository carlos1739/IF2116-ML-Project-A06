# Milestone 2: Eksperimen Model dan Validasi Churn Telco

Dokumen ini menjelaskan eksperimen lanjutan pada [`notebook/milestone2_churn.ipynb`](notebook/milestone2_churn.ipynb). Untuk latar belakang proyek, pembersihan data, EDA, dan hasil awal, lihat [Milestone 1: Analisis Awal dan Baseline Churn Telco](README_Milestone1_Analisis_Churn_Telco.md) dan [`notebook/milestone1_churn.ipynb`](notebook/milestone1_churn.ipynb).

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

Model Milestone 1—baseline mayoritas, Logistic Regression, KNN, Decision Tree, Random Forest, dan HistGradientBoosting—dijalankan ulang sebagai pembanding. Sel reproduksi memeriksa apakah rata-rata metriknya masih dalam toleransi 0,005 dari hasil acuan Milestone 1.

## Model tambahan dan hasil ringkas

Notebook menjalankan dua eksperimen model tambahan:

- **LinearSVC**, dengan dan tanpa `class_weight='balanced'`. Keduanya menala `C` pada `[0.01, 0.1, 1, 10]` menggunakan nested cross-validation.
- **Bernoulli Naive Bayes**, dengan `alpha` ditala pada `[0.1, 0.5, 1.0, 2.0]` menggunakan nested cross-validation.

Parameter terbaik dicatat untuk setiap fold luar. Pada hasil yang tersimpan, Random Forest memiliki PR-AUC rata-rata tertinggi di antara model yang dibandingkan (0,663). LinearSVC balanced memperoleh recall tertinggi (0,803), dengan precision 0,511. Hasil ini menunjukkan trade-off antara menangkap lebih banyak pelanggan churn dan ketepatan prediksi; model tambahan tidak harus mengungguli kandidat Milestone 1 agar eksperimennya informatif.

## Menjalankan notebook

Ikuti petunjuk instalasi dan penyiapan Python pada [README Milestone 1](README_Milestone1_Analisis_Churn_Telco.md#12-menjalankan-notebook), kemudian dari root repositori jalankan:

```powershell
jupyter lab
```

Buka `notebook/milestone2_churn.ipynb` dan jalankan seluruh sel dari atas ke bawah. Notebook ini dapat memakai variabel `telco` jika sel-selnya dijalankan dalam kernel yang sama setelah Milestone 1, misalnya dengan menyalinnya ke notebook Milestone 1. Jika dijalankan sebagai notebook terpisah, notebook akan memuat dan membersihkan dataset sendiri bila file lokal belum tersedia; dibutuhkan koneksi internet.

## Hasil dan artefak

Hasil eksperimen yang disertakan di folder [`results/`](results/) adalah:

- [`perbandingan_model_milestone2.csv`](results/perbandingan_model_milestone2.csv) — tabel metrik rata-rata dan standar deviasi tiap model.
- [`konfigurasi_eksperimen.json`](results/konfigurasi_eksperimen.json) — protokol evaluasi, konfigurasi model, dan parameter tuning terpilih.

Notebook akan membuat atau memperbarui file tersebut saat dijalankan dari root repository. Hasil dapat berbeda jika konfigurasi atau versi pustaka berubah; gunakan artefak dari eksekusi yang sama saat mengutip angka dalam laporan.

**Status run tersimpan:** CSV dan JSON yang saat ini ada berasal dari run terdahulu; JSON tersebut belum mencatat versi pustaka dan output tersimpan notebook telah dibersihkan agar tidak disalahartikan sebagai hasil terbaru. Setelah menjalankan ulang notebook, JSON akan menyertakan versi Python, NumPy, pandas, scikit-learn, dan SciPy bersama CSV hasil run tersebut.

## Catatan interpretasi

- Kandidat Milestone 1 dijalankan tanpa tuning, sedangkan model tambahan menggunakan validasi bersarang. Perbedaan ini perlu disebut saat membandingkan hasil.
- PR-AUC menjadi metrik utama karena kelas churn lebih sedikit. Recall dan Precision melengkapi penilaian pada threshold 0,5.
- Fold pada repeated cross-validation saling berkaitan. Standar deviasi antar-fold bukan interval kepercayaan, dan selisih kecil tidak cukup untuk menyatakan satu model unggul.
- Laporkan hasil apa adanya, termasuk jika model tambahan tidak mengungguli baseline atau kandidat sebelumnya. Evaluasi ini belum membuktikan generalisasi ke periode baru atau kesiapan operasional.
