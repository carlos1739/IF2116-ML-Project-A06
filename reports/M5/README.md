# Milestone 5: Evaluasi Lanjutan dan Analisis Diagnostik

M5 melihat lebih dekat kesalahan model: segmen mana yang sering luput, bagaimana hasil berubah saat threshold digeser, dan seberapa besar variasi skor pada percobaan tambahan. Angka dan grafik di bawah berasal dari [notebook M5](../../notebooks/09_final_model_evaluation.ipynb).

## Identitas proyek

| Informasi | Nilai |
|---|---|
| Project ID | A06 |
| Judul | Analisis dan Prediksi Churn Pelanggan Telekomunikasi |
| Kelas | IF-A |
| Kelompok | Telco |
| Anggota | Carlos Leonardo J. Dongoran (231111859); Yohanes Cornelius Willfredi Simanjuntak (231111676); Radhit Maulana (231110680) |
| Dataset | Telco Customer Churn, 7.043 pelanggan |

## Desain eksperimen

M5 menggunakan dataset yang sama dengan milestone sebelumnya: 7.043 pelanggan dan 21 fitur, termasuk `TenureGroup` serta `TotalServices`. Model yang diuji adalah `HistGradientBoostingClassifier` dengan `max_iter=100`, `max_leaf_nodes=7`, `learning_rate=0.05`, `min_samples_leaf=30`, dan `l2_regularization=1.0`. Pada tahap ini parameter tidak dituning ulang.

Notebook membagi data secara stratified: 5.282 baris untuk training dan 1.761 untuk test diagnostik (seed 42). `StandardScaler` dan `OneHotEncoder` berada di dalam pipeline dan hanya di-fit pada bagian training. PR-AUC (`average_precision`) menjadi metrik ranking utama; metrik klasifikasi pada threshold 0,5 hanya menggambarkan satu titik keputusan.

**Batas evaluasi:** split M5 bukan holdout independen karena dataset, fitur, dan hasilnya telah ditinjau pada tahap sebelumnya. Analisis threshold dan robustness juga memakai bagian test yang sama. Karena itu, hasil ini bersifat diagnostik; hasil tersebut tidak membuktikan kinerja pada periode baru atau dampak bisnis.

## Ringkasan performa pada threshold 0,5

| Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN | FP | FN | TP |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,7990 | 0,6638 | 0,4904 | 0,5640 | 0,8486 | 0,6546 | 1.178 | 116 | 238 | 229 |

Model menghasilkan lebih banyak false negative daripada false positive pada threshold 0,5. Precision sekitar 0,664 disertai recall sekitar 0,490: cukup banyak prediksi churn yang benar, tetapi lebih dari separuh pelanggan churn pada test diagnostik tidak terdeteksi pada titik operasi tersebut.

## Hasil enam area diagnostik

### 1. Distribusi kesalahan

| Jenis hasil | Jumlah |
|---|---:|
| True Positive | 229 |
| True Negative | 1.178 |
| False Positive | 116 |
| False Negative | 238 |

Notebook juga menampilkan distribusi skor berdasarkan kelas aktual dan contoh pelanggan dengan skor tertinggi di antara false positive maupun false negative. Contoh kasus membantu inspeksi lebih lanjut, tetapi tidak membuktikan penyebab kesalahan.

### 2. Analisis segmen

Angka di bawah dihitung pada split test diagnostik dan threshold 0,5. FNR adalah false-negative rate; segmen dengan sedikit churn aktual perlu ditafsirkan hati-hati.

**Berdasarkan kontrak**

| Kontrak | Pelanggan | Churn aktual | Churn rate | Recall | FNR |
|---|---:|---:|---:|---:|---:|
| Month-to-month | 968 | 414 | 42,8% | 55,3% | 44,7% |
| One year | 366 | 43 | 11,7% | 0,0% | 100,0% |
| Two year | 427 | 10 | 2,3% | 0,0% | 100,0% |

**Berdasarkan kelompok tenure**

| Tenure | Pelanggan | Churn aktual | Recall | FNR |
|---|---:|---:|---:|---:|
| 0–12 bulan | 534 | 251 | 70,1% | 29,9% |
| 13–24 bulan | 272 | 89 | 37,1% | 62,9% |
| 25–48 bulan | 387 | 83 | 20,5% | 79,5% |
| 49–72 bulan | 568 | 44 | 6,8% | 93,2% |

**Berdasarkan layanan internet**

| InternetService | Pelanggan | Churn aktual | Recall | FNR |
|---|---:|---:|---:|---:|
| Fiber optic | 773 | 321 | 61,7% | 38,3% |
| DSL | 605 | 116 | 26,7% | 73,3% |
| No | 383 | 30 | 0,0% | 100,0% |

Pada split ini, kesalahan FN tersebar tidak merata. FNR tinggi tampak pada kontrak satu/dua tahun, tenure 25 bulan ke atas, serta pelanggan tanpa layanan internet. Jumlah churn aktual pada kontrak dua tahun (10) dan kategori tanpa internet (30) lebih kecil; pola tersebut adalah sinyal untuk diteliti, bukan kesimpulan bahwa atribut itu menyebabkan model gagal.

**Penjelasan global fitur (permutation importance):** satu kolom diacak bergantian pada data test, lalu perubahan PR-AUC dirata-ratakan dari 10 pengacakan. Tiga penurunan terbesar pada run notebook adalah `Contract` (0,1417), `tenure` (0,1275), dan `InternetService` (0,0874). Nilai ini menunjukkan ketergantungan prediksi model pada fitur di data diagnostik ini, bukan pengaruh sebab-akibat. Fitur berkorelasi dapat saling menggantikan; hasil ini tidak digunakan untuk memilih fitur atau model.

### 3. Sensitivitas threshold

| Threshold | Accuracy | Precision | Recall | F1 | Prediksi churn | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,20 | 0,7144 | 0,4785 | 0,8587 | 0,6146 | 47,6% | 437 | 66 |
| 0,40 | 0,7944 | 0,6061 | 0,6424 | 0,6237 | 28,1% | 195 | 167 |
| 0,50 | 0,7990 | 0,6638 | 0,4904 | 0,5640 | 19,6% | 116 | 238 |
| 0,60 | 0,7905 | 0,7269 | 0,3362 | 0,4597 | 12,3% | 59 | 310 |
| 0,80 | 0,7507 | 0,8889 | 0,0685 | 0,1272 | 2,0% | 4 | 435 |

Threshold rendah menangkap lebih banyak churn, tetapi menaikkan false positive. Pada threshold 0,20, recall mencapai 0,8587 dengan 437 FP; pada threshold 0,80, precision mencapai 0,8889 tetapi recall turun menjadi 0,0685 dan 435 churn terlewat. Tidak ada threshold operasional yang direkomendasikan dari eksperimen ini; keputusan memerlukan biaya FP/FN dan kapasitas tindak lanjut retensi.

ROC-AUC 0,8486 dan PR-AUC 0,6546 tidak berubah saat threshold digeser karena keduanya menghitung kemampuan ranking dari skor probabilitas, bukan label hasil threshold.

### 4. Kurva diagnostik

Notebook menghasilkan ROC curve dan Precision–Recall curve pada split diagnostik. Ringkasannya adalah ROC-AUC **0,8486** dan average precision / PR-AUC **0,6546**. Baseline PR ditampilkan sebesar prevalensi churn pada test, yaitu sekitar **0,2652**. Kurva membantu melihat trade-off pada rentang threshold, tetapi tidak menggantikan pemilihan keputusan berdasarkan kebutuhan bisnis.

### 5. Learning curve

Skor berikut adalah mean average precision dari 5-fold stratified CV pada bagian training.

| Sampel training | Train AP | Validasi AP |
|---:|---:|---:|
| 845 | 0,7960 | 0,6283 |
| 1.690 | 0,7702 | 0,6590 |
| 2.535 | 0,7449 | 0,6637 |
| 3.380 | 0,7222 | 0,6673 |
| 4.225 | 0,7107 | 0,6696 |

Validation AP meningkat saat jumlah data bertambah, sedangkan train AP menurun. Jarak train-validation mengecil dari sekitar 0,168 pada ukuran terkecil menjadi 0,041 pada ukuran terbesar. Ini menunjukkan generalization gap yang mengecil pada kurva ini; validation AP masih sedikit meningkat di titik terakhir, sehingga manfaat data tambahan belum dapat dikesampingkan. Kurva ini sendiri bukan diagnosis definitif underfitting atau overfitting.

### 6. Robustness dan stabilitas

**Perturbasi numerik sintetis** menambahkan noise Gaussian sebesar persentase simpangan baku fitur numerik training ke data test. Skor dihitung pada threshold 0,5.

| Noise | PR-AUC | ROC-AUC | Precision | Recall | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0,6546 | 0,8486 | 0,6638 | 0,4904 | 116 | 238 |
| 5% | 0,6506 | 0,8451 | 0,6599 | 0,4861 | 117 | 240 |
| 10% | 0,6489 | 0,8429 | 0,6598 | 0,4818 | 116 | 242 |
| 20% | 0,6459 | 0,8415 | 0,6785 | 0,4925 | 109 | 237 |

Pada noise 20%, PR-AUC turun 0,0087 dan ROC-AUC turun 0,0071 dibanding kondisi tanpa noise. Ini hanya uji stres sintetis pada fitur numerik; hasilnya tidak mewakili semua bentuk perubahan distribusi data.

**Variasi split:** lima pembagian train/test terstratifikasi menggunakan seed berbeda memberikan ringkasan berikut.

| Metrik | Mean | Std |
|---|---:|---:|
| PR-AUC | 0,6757 | 0,0179 |
| ROC-AUC | 0,8527 | 0,0081 |
| Precision | 0,6780 | 0,0167 |
| Recall | 0,5161 | 0,0295 |
| F1 | 0,5858 | 0,0231 |

SD dihitung dengan `ddof=1`. Nilainya bersifat deskriptif, bukan interval kepercayaan: split memakai dataset yang sama dan saling tumpang tindih. PR-AUC antar split berkisar dari 0,6546 sampai 0,6979.

## Kesimpulan dan arah M6

1. Pada threshold 0,5, model memiliki recall 0,4904 dan menghasilkan 238 FN dibanding 116 FP; trade-off perlu dinilai menurut tujuan retensi.
2. Recall berbeda besar antar segmen. Prioritas investigasi meliputi FNR pada kontrak satu/dua tahun dan kelompok tenure lebih panjang, dengan perhatian pada jumlah churn aktual masing-masing segmen.
3. Threshold 0,20 mengurangi FN menjadi 66 tetapi menaikkan FP menjadi 437; threshold 0,80 menekan FP menjadi 4 tetapi melewatkan 435 churn. Biaya dan kapasitas intervensi harus menentukan kebijakan, bukan satu metrik terbaik.
4. Learning curve menunjukkan validasi AP meningkat dan jarak train-validation menyempit saat sampel bertambah. Uji perturbasi memperlihatkan penurunan AP kecil pada skenario noise yang dicoba; hasil split bervariasi dan tetap eksploratif.
5. Untuk M6, tetapkan biaya kesalahan dan kapasitas retensi, evaluasi kebijakan threshold/top-k di data pengembangan, lalu ukur keputusan final pada holdout independen (idealnya temporal). Perubahan model, fitur, atau kalibrasi sebaiknya diuji satu per satu dengan validasi yang konsisten.

## Keterbatasan

- Data merupakan satu snapshot; notebook belum menguji generalisasi temporal, ke perusahaan lain, atau dampak intervensi retensi.
- Dataset dan keputusan fitur `TenureGroup` telah digunakan dalam milestone sebelumnya; hasil ini bukan konfirmasi independen.
- Threshold sweep dan perturbasi menggunakan split diagnostik yang sama. Hasilnya membantu diagnosis, tetapi tidak digunakan sebagai evaluasi akhir yang tak tersentuh.
- FNR pada segmen kecil dapat berubah besar jika hanya beberapa pelanggan salah klasifikasi; selalu baca jumlah churn aktual bersama rate.
- Perturbasi Gaussian adalah skenario buatan, bukan jaminan robustness terhadap drift nyata.

## Menjalankan notebook

Pasang dependensi dari `requirements.txt`, jalankan JupyterLab dari root repository, buka [notebooks/09_final_model_evaluation.ipynb](../../notebooks/09_final_model_evaluation.ipynb), lalu jalankan semua sel dari atas ke bawah. Dataset dibaca langsung dari `data/raw/Churn_Customer_telco.zip`; notebook menampilkan tabel dan visualisasi secara inline.

**Catatan reproduksibilitas:** notebook dijalankan dengan Python 3.11.9, NumPy 2.4.6, pandas 3.0.6, scikit-learn 1.9.1, SciPy 1.15.2, dan Matplotlib 3.11.2. Versi paket tercatat di `requirements.txt` dan [`reproducibility/environment.txt`](../../reproducibility/environment.txt).
