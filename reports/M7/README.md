# Milestone 7: Interpretasi Model dan Finalisasi Proyek

Laporan ini merangkum eksperimen M1–M6 serta diagnosis tambahan pada M7. Angka M7 berasal dari [notebook M7](../../notebooks/09_final_model_evaluation.ipynb). Identitas proyek mengikuti M1; sebelum mengumpulkan, cocokkan kembali kelas dan nama anggota dengan dokumen kelompok.

| Identitas | Keterangan |
|---|---|
| Project ID | A06 |
| Nama kelompok | Telco |
| Kelas | IF-A |
| Anggota | CARLOS LEONARDO J. DONGORAN (231111859); YOHANES CORNELIUS WILLFREDI SIMANJUNTAK (231111676); Radhit Maulana (231110680) |
| Topik | Analisis dan prediksi churn pelanggan telekomunikasi |
| Repositori | [github.com/carlos1739/IF2116-ML-Project-A06](https://github.com/carlos1739/IF2116-ML-Project-A06) |

## 1. Gambaran Proyek

### Latar belakang dan rumusan masalah

Pelanggan yang berhenti menggunakan layanan dapat berdampak pada pendapatan penyedia. Kami memeriksa hubungan antara label churn dan informasi demografi, layanan, kontrak, serta akun, lalu membandingkan model untuk mengurutkan risiko churn.

**Pertanyaan proyek:** seberapa baik model mengurutkan pelanggan berdasarkan label churn pada dataset ini, dan fitur apa yang paling memengaruhi prediksi model final?

### Tujuan dan batas cakupan

- Memahami dataset dan pola churn yang tampak pada satu snapshot pelanggan.
- Menempatkan preprocessing di dalam pipeline agar scaler dan encoder hanya belajar dari data training pada setiap fold.
- Membandingkan baseline dengan kandidat model, menguji rekayasa fitur, menala hyperparameter, dan menetapkan model final berdasarkan aturan yang dicatat.
- Menginterpretasikan prediksi dan kesalahan model, serta mendokumentasikan keterbatasan dan reproduksibilitas.

Proyek ini merupakan eksperimen akademik, bukan sistem retensi atau alat keputusan otomatis. Temuan menunjukkan asosiasi prediktif, bukan sebab-akibat atau bukti bahwa suatu intervensi akan mengurangi churn.

## 2. Data dan Metode

### Sumber dan karakteristik data

Dataset Telco Customer Churn berasal dari [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) dan tersedia di repository sebagai `data/raw/Churn_Customer_telco.zip`. Dataset berisi 7.043 pelanggan dan target biner `Churn`. Sebanyak 1.869 pelanggan (26,54%) berlabel churn dan 5.174 (73,46%) tidak churn. Satu baris mewakili pelanggan dalam snapshot; tidak tersedia urutan waktu maupun horizon prediksi.

### Pembersihan dan fitur

- `customerID` dikeluarkan dari prediktor.
- `TotalCharges` dikonversi menjadi numerik; nilai kosong yang muncul pada konversi diisi 0 mengikuti notebook M1–M6.
- Nilai “No phone service” dan “No internet service” diseragamkan menjadi “No” pada kolom layanan terkait.
- `TotalServices` menghitung banyaknya layanan bernilai “Yes”, tanpa menggunakan target.
- `TenureGroup` digunakan dalam eksplorasi dan diagnostik, tetapi dikecualikan dari model M6/M7 karena batas grup ditentukan setelah EDA melihat label.
- `Churn` dipetakan menjadi 1 untuk “Yes” dan 0 untuk “No”.

`StandardScaler` untuk numerik dan `OneHotEncoder(handle_unknown="ignore")` untuk kategorikal diletakkan di dalam `Pipeline`/`ColumnTransformer`. Komponen preprocessing dipelajari dari data training pada masing-masing fit.

### Strategi evaluasi

M1–M5 membangun baseline, menguji model dan fitur, serta menambah diagnostik. M6 menggunakan outer `RepeatedStratifiedKFold` 5-fold × 2 pengulangan dan inner `StratifiedKFold` 3-fold. PR-AUC (`average_precision`) menjadi metrik tuning utama. M7 menggunakan split stratified 75/25 dengan seed 42 untuk interpretasi dan error analysis tambahan. Split M7 adalah **diagnostik retrospektif, bukan holdout independen**, karena data dan berbagai hasilnya telah dilihat selama proyek.

## 3. Baseline dan Pengembangan Model

### Ringkasan perjalanan M1–M5

| Milestone | Kontribusi pada proyek | Temuan/konteks utama |
|---|---|---|
| M1 - Analisis awal dan baseline | Pembersihan data, EDA, baseline mayoritas, Logistic Regression, KNN, Decision Tree, Random Forest, dan HistGradientBoosting | Churn sekitar 26,5%; baseline mayoritas mencapai akurasi sekitar 73,5% tetapi tidak mendeteksi churn. Random Forest mencatat PR-AUC sekitar 0,662; perbedaannya dengan Logistic Regression kecil. |
| M2 - Eksperimen model dan validasi | Membandingkan kandidat tambahan dengan repeated stratified CV dan tuning nested pada model tambahan | Random Forest memiliki PR-AUC rata-rata 0,6621; LinearSVC balanced memiliki recall lebih tinggi (0,8027) dengan precision lebih rendah. |
| M3 - Eksperimen fitur | Membandingkan fitur asli, engineered, serta seleksi fitur | Penambahan `TotalServices`/`TenureGroup` tidak menunjukkan peningkatan PR-AUC yang meyakinkan. Ada catatan metodologis mengenai batas `TenureGroup` dan pemilihan fitur berdasarkan EDA. |
| M4 - Pengembangan model | Membandingkan Random Forest dengan HistGradientBoosting yang dituning | HGB mencatat PR-AUC outer-CV sekitar 0,6625 dan RF sekitar 0,6615; selisih kecil. |
| M5 - Evaluasi lanjutan | Menganalisis distribusi error, segmen, threshold, kurva, learning curve, dan robustness | Menunjukkan trade-off threshold dan variasi kesalahan antarsegmen. Uji split/noise bersifat eksploratif, bukan validasi temporal. |

Rincian desain dan tabel per milestone tersedia di [README M1](../final_report/Milestone1_Reference.md), [README M2](../M2/README.md), [README M3](../M3/README.md), [README M4](../M4/README.md), dan [README M5](../M5/README.md).

## 4. Penalaan Hyperparameter

M6 mempertahankan Logistic Regression sebagai baseline tetap dan menala dua keluarga pohon yang berbeda. Grid Search membandingkan delapan kombinasi untuk setiap kandidat tuning. Inner CV memakai PR-AUC; outer folds mengukur hasil pemilihan. Preprocessing dijalankan dalam pipeline.

**Tabel 1. Ringkasan strategi tuning M6**

| Model | Metode | Ruang pencarian utama | Kombinasi |
|---|---|---|---:|
| Logistic Regression | Baseline tetap, tidak dituning | Parameter baseline yang ditetapkan | 1 |
| Random Forest | `GridSearchCV`, nested CV | `n_estimators` 150/300; `max_depth` 8/tanpa batas; `min_samples_leaf` 5/10 | 8 |
| HistGradientBoosting | `GridSearchCV`, nested CV | `max_iter` 100/150; `max_leaf_nodes` 7/15; `learning_rate` 0,05/0,1 | 8 |

Parameter HGB terpilih setelah tuning pada data pengembangan adalah `max_iter=150`, `max_leaf_nodes=7`, dan `learning_rate=0.05`. Konfigurasi dasar `min_samples_leaf=30`, `l2_regularization=1.0`, dan `random_state=42` dipertahankan. Random Forest memakai `class_weight="balanced_subsample"`, sedangkan HGB tidak memakai bobot kelas eksplisit. Perbedaan ini penting saat membandingkan metrik pada threshold 0,5.

Detail metode dan tabel hasil per fold ada di [notebook M6](../../notebooks/07_hyperparameter_tuning.ipynb) dan [laporan M6](../M6/README.md).

## 5. Perbandingan dan Pemilihan Model

**Tabel 2. Hasil outer CV M6 (rata-rata ± simpangan baku dari 10 fold)**

| Model | PR-AUC | ROC-AUC | Recall pada threshold 0,5 | Waktu fit ulang rata-rata |
|---|---:|---:|---:|---:|
| Logistic Regression (baseline) | 0,6559 ± 0,0230 | 0,8449 ± 0,0132 | 0,5521 ± 0,0314 | 0,22 detik |
| Random Forest | 0,6614 ± 0,0222 | 0,8476 ± 0,0120 | 0,7713 ± 0,0237 | 5,03 detik |
| HistGradientBoosting | **0,6628 ± 0,0204** | **0,8481 ± 0,0126** | 0,5318 ± 0,0266 | **1,09 detik** |

Di setiap outer fold, M6 memilih kandidat berdasarkan inner CV. HGB terpilih pada 6 dari 10 fold dan RF pada 4 fold, sehingga HGB digunakan sebagai model final untuk analisis M7. Rata-rata PR-AUC kedua model berdekatan; hasil ini tidak membuktikan keunggulan statistik HGB. RF memiliki recall lebih tinggi pada threshold 0,5, jadi pilihan operasional perlu mempertimbangkan biaya false positive dan false negative serta kapasitas tim retensi.

Simpangan baku fold berulang bersifat deskriptif, bukan interval kepercayaan independen. Threshold 0,5 tidak ditetapkan sebagai threshold operasional.

## 6. Evaluasi Diagnostik Model Final

Model final M6 dilatih pada bagian training split M7 (5.282 baris). Bagian test diagnostik berisi 1.761 baris. Hasilnya menggambarkan performa pada split tersebut dan **tidak menggantikan outer CV M6 sebagai estimasi utama**.

**Tabel 3. Evaluasi diagnostik M7 pada threshold 0,5**

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,8001 | 0,6611 | 0,5054 | 0,5728 | 0,8480 | 0,6552 | 1.173 | 121 | 231 | 236 |

**Gambar 4. Matriks kebingungan pada split diagnostik M7.** [Lihat gambar](../../results/figures/m7/m7_confusion_matrix.png). Gambar ini menunjukkan jumlah prediksi benar dan kesalahan pada threshold 0,5.

**Gambar 5. Kurva ROC dan precision-recall pada split diagnostik M7.** [Lihat gambar](../../results/figures/m7/m7_roc_pr_curves.png). Kedua kurva memperlihatkan kinerja model pada berbagai threshold.

PR-AUC berada di atas prevalensi churn pada split test (sekitar 0,265), tetapi threshold 0,5 tetap menghasilkan 231 false negative. Ini menunjukkan bahwa kemampuan mengurutkan risiko dan keputusan churn/tidak churn adalah dua hal berbeda.

## 7. Interpretasi Model

Pada test diagnostik, M7 mengacak setiap fitur 10 kali dan mengukur perubahan PR-AUC. Penurunan yang lebih besar menunjukkan bahwa prediksi model pada split ini lebih bergantung pada fitur tersebut.

**Tabel 4. Tiga fitur dengan permutation importance terbesar**

| Fitur | Penurunan PR-AUC mean | SD pengacakan |
|---|---:|---:|
| `Contract` | 0,1345 | 0,0193 |
| `tenure` | 0,1313 | 0,0116 |
| `InternetService` | 0,0810 | 0,0118 |

Hasil ini menunjukkan bahwa prediksi model pada split tersebut paling sensitif terhadap pengacakan fitur-fitur tersebut. Ini bukan bukti bahwa fitur menyebabkan churn. Korelasi atau redundansi antarfitur dapat membagi atau menyamarkan kepentingan; permutation importance juga bergantung pada model, metrik, dan data yang digunakan.

**Gambar 6. Permutation importance pada split diagnostik M7.** [Lihat gambar](../../results/figures/m7/m7_permutation_importance.png). Nilai menunjukkan penurunan PR-AUC saat satu fitur diacak; ini bukan bukti sebab-akibat.

## 8. Analisis Kesalahan dan Keterbatasan

Pada threshold 0,5 terdapat 121 false positive dan 231 false negative. Artinya, pada split ini model melewatkan lebih banyak pelanggan yang benar-benar churn daripada pelanggan yang keliru ditandai akan churn. Informasi biaya bisnis belum tersedia, jadi hasil ini belum cukup untuk menentukan threshold yang tepat.

**Tabel 5. False-negative rate per segmen pada split diagnostik**

| Dimensi | Segmen | Pelanggan | Churn aktual | Recall | FN | FNR |
|---|---|---:|---:|---:|---:|---:|
| Kontrak | Month-to-month | 968 | 414 | 0,5700 | 178 | 0,4300 |
| Kontrak | One year | 366 | 43 | 0,0000 | 43 | 1,0000 |
| Kontrak | Two year | 427 | 10 | 0,0000 | 10 | 1,0000 |
| Internet | DSL | 605 | 116 | 0,2845 | 83 | 0,7155 |
| Internet | Fiber optic | 773 | 321 | 0,6324 | 118 | 0,3676 |
| Internet | No internet | 383 | 30 | 0,0000 | 30 | 1,0000 |
| Tenure | 0–12 bulan | 534 | 251 | 0,7092 | 73 | 0,2908 |
| Tenure | 13–24 bulan | 272 | 89 | 0,3820 | 55 | 0,6180 |
| Tenure | 25–48 bulan | 387 | 83 | 0,2410 | 63 | 0,7590 |
| Tenure | 49–72 bulan | 568 | 44 | 0,0909 | 40 | 0,9091 |

Rate 100% pada segmen kontrak dua tahun berasal dari 10 churn aktual; jumlah kasus harus dibaca bersama rate. Perbedaan segmen merupakan sinyal untuk pemeriksaan lanjutan, bukan penjelasan kausal atau bukti bias tertentu.

### Keterbatasan utama

1. Dataset adalah satu snapshot tanpa horizon prediksi atau data waktu untuk validasi temporal.
2. Dataset, fitur, dan hasilnya digunakan di milestone sebelumnya; M7 tidak menyediakan holdout yang benar-benar belum pernah dilihat.
3. `TenureGroup` ditentukan setelah EDA target sehingga dikeluarkan dari model M6/M7.
4. Selisih PR-AUC M6 antara HGB dan RF kecil; fold repeated CV saling terkait.
5. Metrik threshold bergantung pada threshold, sedangkan biaya intervensi/kapasitas tim retensi tidak tersedia.
6. Permutation importance dan pola segmen adalah asosiasi prediktif, bukan sebab-akibat.

## 9. Uji Ketahanan Model

### Perturbasi numerik sintetis

**Tabel 6. Hasil uji perturbasi pada split diagnostik**

| Noise (% SD training) | PR-AUC | ROC-AUC | Precision | Recall |
|---:|---:|---:|---:|---:|
| 0% | 0,6552 | 0,8480 | 0,6611 | 0,5054 |
| 5% | 0,6497 | 0,8427 | 0,6535 | 0,4968 |
| 10% | 0,6493 | 0,8409 | 0,6609 | 0,4925 |
| 20% | 0,6454 | 0,8396 | 0,6657 | 0,4946 |

Pada noise 20%, PR-AUC turun sekitar 0,0098 dan ROC-AUC sekitar 0,0084 dibanding tanpa noise. Ini simulasi penambahan noise pada fitur numerik, bukan simulasi lengkap perubahan pola pelanggan dari waktu ke waktu.

### Variasi random split

Untuk konfigurasi yang sama pada lima split stratified 75/25, PR-AUC mean adalah **0,6749** dengan SD sampel **0,0184**; rentang hasilnya 0,6552–0,6990. ROC-AUC mean adalah 0,8522 ± 0,0085. Split saling tumpang tindih, sehingga SD ini deskriptif dan bukan interval kepercayaan independen. Rata-rata variasi split ini tidak boleh dicampur dengan estimasi nested outer-CV M6.

## 10. Reproduksibilitas

### Menjalankan eksperimen

1. Clone repository dan pastikan `data/raw/Churn_Customer_telco.zip` tersedia.
2. Buat environment Python terpisah lalu pasang paket dari `requirements.txt`.
3. Jalankan JupyterLab dari root repository dan buka `notebooks/09_final_model_evaluation.ipynb`.
4. Jalankan seluruh sel dari atas ke bawah. Notebook akan memvalidasi konfigurasi M6, mencetak versi paket dan hash dataset, lalu menulis artefak ke `results/evaluation/m7/`.
5. Cocokkan output notebook, CSV, JSON, dan plot yang dihasilkan oleh run yang sama.

### Bukti reproduksibilitas dan status environment

- Project ID: A06; seed split diagnostik: 42; seed perturbasi: 42; seed variasi split: 42, 17, 29, 53, 71.
- Dataset SHA-256 pada run M7: `82ff113a9c3e57e7293f4712bd4e95b01dc7d08deb4ec05faef8d1e42e83ea9d`.
- Runtime run M7: Python 3.11.9, scikit-learn 1.9.1, pandas 3.0.6, NumPy 2.4.6, SciPy 1.15.2, Matplotlib 3.11.2.
- Versi NumPy, pandas, scikit-learn, SciPy, dan Matplotlib pada run tersebut dicatat secara eksplisit di `requirements.txt`. Gunakan Python 3.11.9 agar runtime sejalan dengan run yang dirangkum di laporan.

### Artefak M7

- [Notebook M7](../../notebooks/09_final_model_evaluation.ipynb)
- [Evaluasi final diagnostik](../../results/evaluation/m7/m7_final_evaluation.csv)
- [Permutation importance](../../results/tables/m7/m7_permutation_importance.csv)
- [Analisis kesalahan](../../results/error_analysis/m7/m7_error_analysis.csv) dan [metrik segmen](../../results/error_analysis/m7/m7_segment_metrics.csv)
- [Robustness perturbasi](../../results/evaluation/m7/m7_robustness_perturbation.csv) dan [sensitivitas split](../../results/evaluation/m7/m7_split_sensitivity.csv)
- [Konfigurasi dan runtime](../../results/evaluation/m7/m7_configuration.json)
- Gambar: [confusion matrix](../../results/figures/m7/m7_confusion_matrix.png), [kurva ROC/PR](../../results/figures/m7/m7_roc_pr_curves.png), dan [permutation importance](../../results/figures/m7/m7_permutation_importance.png)

## 11. Kesimpulan dan Langkah Berikutnya

Dengan aturan seleksi M6, HistGradientBoosting dipilih sebagai model final proyek: model ini terpilih pada 6 dari 10 outer fold dan memperoleh PR-AUC outer CV 0,6628 ± 0,0204. Pada split diagnostik retrospektif M7 (seed 42), PR-AUC adalah 0,6552; pada threshold 0,5 terdapat 231 FN dan 121 FP. `Contract`, `tenure`, dan `InternetService` menghasilkan penurunan PR-AUC terbesar saat diacak pada split tersebut.

Kesimpulan ini terbatas pada dataset dan eksperimen yang tersedia. Model belum diuji pada periode baru, belum menetapkan kebijakan retensi, dan belum membuktikan bahwa tindakan berdasarkan prediksi akan mengurangi churn.

Langkah berikut yang disarankan:

1. Dapatkan data periode baru dan lakukan validasi temporal yang dikunci sebelum melihat hasil.
2. Tetapkan biaya relatif FP/FN dan kapasitas tim retensi sebelum memilih threshold atau top-k.
3. Periksa stabilitas performa dan error pada segmen dengan jumlah kasus memadai.
4. Gunakan environment yang tercatat di `requirements.txt` saat mengulang notebook atau memperbarui artefak.
5. Tinjau ulang sitasi dan tautan repository sebelum mengekspor laporan dan menyiapkan slide.

## 12. Referensi

1. IBM/Kaggle, [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
2. scikit-learn, [Pipeline and composite estimators](https://scikit-learn.org/stable/modules/compose.html).
3. scikit-learn, [Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html).
4. scikit-learn, [Permutation feature importance](https://scikit-learn.org/stable/modules/permutation_importance.html).
5. Repository eksperimen dan notebook: [carlos1739/IF2116-ML-Project-A06](https://github.com/carlos1739/IF2116-ML-Project-A06).

## Lampiran: Artefak per Milestone

Berkas pendukung disimpan terpisah agar hasil setiap tahap mudah diperiksa:

- [Hasil M1](../../results/tables/m1)
- [Hasil M2](../../results/tables/m2)
- [Hasil M3](../../results/tables/m3)
- [Hasil M4](../../results/tables/m4)
- [Hasil M5](../../results/error_analysis/m5)
- [Hasil M6](../../results/tables/m6)
- [Hasil M7](../../results/evaluation/m7)

## Pertanyaan untuk Latihan Sidang

Setiap anggota perlu memahami seluruh proyek, bukan hanya bagian yang dikerjakannya.

- Mengapa PR-AUC dipilih sebagai metrik utama pada dataset dengan churn sekitar 26,5%?
- Apa risiko menggunakan dataset satu snapshot yang tidak memiliki urutan waktu?
- Apa perbedaan peran inner CV dan outer CV pada M6?
- Mengapa kelompok memilih Logistic Regression, Random Forest, dan HistGradientBoosting?
- Hyperparameter mana yang diuji, dan mengapa rentang nilainya dipilih?
- Mengapa menggunakan Grid Search? Bagaimana pilihan ini berbeda dari Random Search atau Optuna?
- Bagaimana Pipeline mencegah data leakage, dan apakah test fold dipakai untuk memilih hyperparameter?
- Mengapa HGB dipilih meski selisih PR-AUC dengan Random Forest kecil?
- Apakah model dengan skor tertinggi selalu menjadi pilihan terbaik? Bagaimana membaca rata-rata dan simpangan baku CV?
- Apa arti permutation importance dan mengapa nilainya bukan bukti sebab-akibat?
- Apakah fitur yang paling berpengaruh masuk akal untuk masalah churn? Apa kelemahan model yang ditemukan?
- Mengapa hasil split M7 tidak boleh disebut holdout independen?
- Apa fungsi `random_state`, dan bagaimana cara menjalankan ulang eksperimen?
- Bagaimana memeriksa bahwa hasil berasal dari konfigurasi dan versi paket yang sama?
- Apa kontribusi setiap anggota, keputusan teknis yang dibuat, dan kesulitan yang diatasi?
- Apa konsekuensi false negative/false positive pada threshold 0,5 dan informasi bisnis apa yang masih dibutuhkan?
