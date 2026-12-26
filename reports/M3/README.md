# Milestone 3: Analisis dan Eksperimen Fitur Churn Telco

Pada M3, kami menguji apakah rekayasa dan seleksi fitur mengubah hasil Random Forest. Eksperimen dijalankan di [notebook M3](../../notebooks/06_advanced_experiments.ipynb) dan melanjutkan pekerjaan pada [M1](../final_report/Milestone1_Reference.md) serta [M2](../M2/README.md).

## Identitas proyek

| Informasi | Nilai |
|---|---|
| Project ID | A06 |
| Judul | Analisis dan Prediksi Churn Pelanggan Telekomunikasi |
| Kelas | IF-A |
| Kelompok | Telco |
| Anggota | Carlos Leonardo J. Dongoran (231111859); Yohanes Cornelius Willfredi Simanjuntak (231111676); Radhit Maulana (231110680) |
| Dataset | Telco Customer Churn, 7.043 pelanggan |

## Tujuan

Kami membandingkan beberapa konfigurasi fitur pada Random Forest. Model, preprocessing, seed, validasi, dan metrik dibuat sama; yang berubah hanya fitur masukan.

## Temuan sebelumnya

- Dataset Telco Customer Churn berisi 7.043 pelanggan dengan target churn biner.
- Milestone 1 membuat `TenureGroup` dan `TotalServices`; identifier `customerID` tidak digunakan sebagai prediktor.
- Milestone 2 membandingkan model dengan repeated stratified cross-validation. Pada run terbaru, Random Forest memperoleh PR-AUC tertinggi (0,6621), sedangkan LinearSVC balanced memiliki Recall tertinggi (0,8027). Hasil ini dipakai untuk memilih Random Forest sebagai kandidat tetap pada eksperimen fitur, bukan sebagai klaim model produksi.
- `tenure` dan `TotalCharges` memiliki korelasi yang perlu dipertimbangkan. Korelasi memberi konteks analisis, tetapi tidak sendirinya menentukan fitur yang dihapus.

## Karakteristik, perubahan, dan alasan fitur

| Fitur | Sebelum | Sesudah | Alasan |
|---|---|---|---|
| `customerID` | Identifier unik | Dikeluarkan dari prediktor | Bukan karakteristik pelanggan yang layak dipelajari model |
| `TenureGroup` | Tidak ada; tersedia `tenure` numerik | 4 rentang: 0–12, 13–24, 25–48, 49–72 bulan | Menguji representasi kategorikal lama berlangganan |
| `TotalServices` | 8 kolom indikator layanan | Jumlah layanan bernilai `Yes` (0–8); delapan kolom asli tetap dipertahankan | Menguji ringkasan intensitas penggunaan layanan |
| Kategori | Kategori mentah | One-hot encoding di dalam pipeline | Menangani input kategorikal tanpa kebocoran fold |
| Numerik | Skala asli | Standardisasi di dalam pipeline | Menyamakan skala numerik; scaler di-fit pada training fold |

Notebook merangkum tipe data, kategori, nilai kosong, distribusi, korelasi numerik, dan churn per kategori. Ringkasan tersebut digunakan untuk memahami data, bukan untuk menyaring fitur sebelum cross-validation.

## Desain perbandingan

| Konfigurasi | Definisi |
|---|---|
| A - Original | Fitur asli selain `customerID` dan target |
| B - Engineered | A ditambah `TenureGroup` dan `TotalServices` |
| C - Engineered + Selected | B, lalu `SelectKBest(mutual_info_classif)` memilih 20 kolom setelah preprocessing pada setiap training fold |

**Model tetap:** Random Forest dengan `n_estimators=200`, `max_depth=10`, `min_samples_leaf=10`, `class_weight='balanced_subsample'`, dan seed 42. Tidak dilakukan tuning ulang supaya perbedaan eksperimen berfokus pada fitur.

**Evaluasi:** `RepeatedStratifiedKFold` 5-fold × 3 pengulangan dengan seed 42. Ketiga konfigurasi memakai fold yang sama. Metrik: Accuracy, Precision, Recall, F1, dan PR-AUC. PR-AUC menjadi metrik utama karena distribusi target tidak seimbang.

Preprocessing dan selector dibungkus dalam `Pipeline`; pada konfigurasi C, pemilihan fitur di-fit ulang hanya pada data latih setiap fold. Ini mencegah informasi dari fold validasi memengaruhi pemilihan fitur.

**Batas evaluasi:** batas `TenureGroup` diwarisi dari analisis EDA pada seluruh dataset, yang sudah melihat target churn. Walaupun preprocessing dan selector di-fit per fold, hasil A/B/C masih bersifat eksploratif; konfirmasi perlu menggunakan batas fitur yang ditetapkan hanya dari training fold atau holdout yang belum dilihat.

**Catatan seleksi fitur:** preprocessing menghasilkan matriks dense (`sparse_threshold=0`), sedangkan `mutual_info_classif` memakai `discrete_features='auto'` secara default. Pada input dense, fitur one-hot dan fitur diskret lainnya ikut diperlakukan sebagai kontinu. Ini tidak menyebabkan kebocoran data, tetapi dapat memengaruhi estimasi mutual information dan kolom yang terpilih. Karena itu, hasil konfigurasi C masih bersifat eksploratif; konfirmasi dengan mask `discrete_features` yang sesuai sebelum menarik kesimpulan final.

## Hasil aktual

Notebook sudah dijalankan pada dataset proyek (7.043 pelanggan; 19 fitur asli, 21 fitur setelah engineering; proporsi churn 26,537%). Ringkasan hasil aktual:

| Konfigurasi | Fitur input | Accuracy | Precision | Recall | F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| A - Original | 19 | 0,7659 ± 0,0088 | 0,5420 ± 0,0120 | 0,7612 ± 0,0290 | 0,6330 ± 0,0158 | 0,6614 ± 0,0207 |
| B - Engineered | 21 | 0,7654 ± 0,0091 | 0,5413 ± 0,0128 | 0,7626 ± 0,0276 | 0,6330 ± 0,0149 | **0,6621 ± 0,0195** |
| C - Engineered + Selected | 21 input; 20 kolom setelah encoding dipilih | 0,7640 ± 0,0082 | 0,5393 ± 0,0111 | 0,7615 ± 0,0262 | 0,6313 ± 0,0140 | 0,6585 ± 0,0209 |

Angka ditulis sebagai mean ± standar deviasi dari 15 fold per konfigurasi. Berdasarkan mean CSV sebelum pembulatan, PR-AUC B lebih tinggi daripada A sebesar 0,000757 (sekitar 0,0008). Jika selisih dihitung dari mean yang sudah dibulatkan pada tabel (0,6621 − 0,6614), hasil tampilannya 0,0007. Untuk konsistensi, interpretasi di sini memakai selisih dari angka CSV sebelum pembulatan. Peningkatan ini **belum menunjukkan perbaikan yang meyakinkan**. Recall juga hanya naik sekitar 0,0014. C tidak mengungguli B pada metrik utama. Dengan demikian, hasil saat ini mendukung B sebagai konfigurasi terbaik secara nominal menurut PR-AUC, tetapi A tetap pilihan yang lebih ringkas bila kesederhanaan lebih diprioritaskan; seleksi C belum memberi alasan untuk mengurangi fitur.

Pada C, fitur tertransformasi seperti `tenure`, `MonthlyCharges`, `TotalCharges`, kelompok tenure, kategori kontrak, internet, metode pembayaran, dan paperless billing kerap dipilih oleh selector. Ini merupakan sinyal asosiasi dalam dataset tersebut, bukan sebab-akibat atau bukti kepentingan pada pelanggan masa depan.

**Catatan lingkungan run:** notebook telah dijalankan ulang tanpa error dengan Python 3.11.9, scikit-learn 1.7.2, pandas 2.3.3, NumPy 1.26.4, dan SciPy 1.17.1. Versi inti tersebut dicatat dalam JSON konfigurasi dan `reproducibility/environment.txt`. Versi visualisasi/notebook pada run historis tidak seluruhnya tercatat.

Hasil tabel dan visualisasi dapat direproduksi dengan menjalankan semua sel di notebook. CSV serta parameter konfigurasi hasil eksekusi disimpan di:

- [results/tables/m3/perbandingan_fitur_milestone3.csv](../../results/tables/m3/perbandingan_fitur_milestone3.csv)
- [results/evaluation/m3/konfigurasi_fitur_milestone3.json](../../results/evaluation/m3/konfigurasi_fitur_milestone3.json)

Saat membahas hasil, bandingkan mean dan standar deviasi, PR-AUC bersama Recall/Precision, serta jumlah fitur. Jangan menganggap perbedaan kecil sebagai bukti kemenangan yang meyakinkan: fold pada repeated CV saling berkaitan dan simpangan antar-fold bukan interval kepercayaan independen. Keputusan konfigurasi lanjutan sebaiknya mengikuti hasil run notebook dan kebutuhan trade-off deteksi churn.

## Menjalankan notebook

Ikuti penyiapan Python dari [README Milestone 1](../final_report/Milestone1_Reference.md#12-menjalankan-notebook), lalu jalankan dari root repository:

```powershell
jupyter lab
```

Buka `notebooks/06_advanced_experiments.ipynb` dengan environment proyek dari `requirements.txt` dan jalankan seluruh sel dari atas ke bawah. Notebook membaca `data/raw/Churn_Customer_telco.zip` secara langsung; tidak perlu mengekstrak atau mengubah dataset.

## Keterbatasan dan langkah selanjutnya

- Dataset merupakan satu snapshot dan belum menguji generalisasi ke periode mendatang atau perusahaan lain.
- Mutual information memilih kolom hasil one-hot encoding; satu fitur kategorikal sumber dapat terwakili oleh beberapa kolom indikator.
- Matriks masukan selector bersifat dense, sehingga `mutual_info_classif` dengan pengaturan default memperlakukan kolom one-hot dan fitur diskret sebagai kontinu. Tetapkan `discrete_features` secara eksplisit, jalankan ulang konfigurasi A/B/C, lalu perbarui hasil sebelum menganggap seleksi fitur sudah tervalidasi.
- `TenureGroup` berbagi informasi dengan `tenure`; eksperimen mengukur pengaruh performa, bukan hubungan kausal.
- Hasil CV bukan evaluasi independen pada data baru. Simpan satu holdout periode baru untuk evaluasi akhir setelah fitur/model dipilih.
- Sebelum memilih threshold/top-k, sepakati biaya churn yang terlewat dan kapasitas tindak lanjut retensi. Evaluasi keputusan tersebut pada holdout yang tidak dipakai dalam pemilihan.
- Eksperimen lanjutan yang mungkin: bandingkan jumlah fitur terpilih, uji fitur interaksi, dan lakukan tuning model sebagai eksperimen terpisah dengan prosedur validasi yang mencegah kebocoran.

## Struktur laporan Milestone 3

Notebook dan dokumen ini mencakup project overview/temuan terdahulu, karakteristik fitur, analisis fitur, strategi feature engineering, metode seleksi, desain eksperimen, perbandingan, hasil, keterbatasan, rencana berikutnya, dan referensi. Jika laporan PDF diminta untuk pengumpulan, gunakan tabel serta plot hasil eksekusi notebook agar angka yang dilaporkan berasal dari run aktual.

## Referensi

- [Telco Customer Churn - Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- [scikit-learn: Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html)
- [scikit-learn: Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html)
- [scikit-learn: Cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
