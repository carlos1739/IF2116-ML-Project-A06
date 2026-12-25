# Analisis Prediksi Churn Pelanggan Telekomunikasi

Repository ini memuat eksperimen Project A06 tentang churn pelanggan Telco. Data yang digunakan berupa satu snapshot; modelnya belum ditujukan untuk menentukan tindakan retensi.

| Identitas | Nilai |
|---|---|
| Project ID | A06 |
| Kelas / kelompok | IF-A / Telco |
| Anggota | CARLOS LEONARDO J. DONGORAN (231111859); YOHANES CORNELIUS WILLFREDI SIMANJUNTAK (231111676); Radhit Maulana (231110680) |
| Dataset | Telco Customer Churn, 7.043 pelanggan |
| Repository | https://github.com/carlos1739/IF2116-ML-Project-A06 |

## Laporan dan dokumentasi

- **Laporan final PDF (10-15 halaman):** [`reports/final_report/Final_Project_Report_A06.pdf`](reports/final_report/Final_Project_Report_A06.pdf)
- Sumber laporan yang dapat diedit: [`reports/final_report/Final_Project_Report_A06.docx`](reports/final_report/Final_Project_Report_A06.docx)
- Outline presentasi dan latihan defense: [`reports/final_report/Draf_Presentasi_Final.md`](reports/final_report/Draf_Presentasi_Final.md)
- Ringkasan proyek, problem formulation, dataset, dan referensi: folder [`docs/`](docs/)
- Notebook sesuai tahap proyek: lihat [`notebooks/`](notebooks/). Notebook 01–04 memetakan M1, 05 memetakan M2, 06 mencakup M3–M4, 07–08 mencakup M6, dan 09 mencakup diagnosis M5 serta evaluasi M7.

## Menjalankan eksperimen

Gunakan Python **3.11.9** dan environment terpisah. Untuk menjalankan notebook 07–09 serta membuat laporan final:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Gunakan [`requirements.txt`](requirements.txt) untuk memasang dependensi proyek. Versi lingkungan yang digunakan pada run milestone terdahulu dicatat di [`reproducibility/environment.txt`](reproducibility/environment.txt); sebagian run historis memakai versi pustaka berbeda. Petunjuk menjalankan notebook ada di [`reproducibility/run_instructions.md`](reproducibility/run_instructions.md). Dataset mentah tersimpan di `data/raw/Churn_Customer_telco.zip` dan dibaca langsung dari arsip. Jika dataset diganti, perbarui hash dan hasil eksperimen yang bergantung padanya.

## Navigasi

- Notebook per tahap: [`notebooks/`](notebooks/)
- Hasil eksperimen terverifikasi: [`results/`](results/)
- Ringkasan eksperimen berdasarkan jenis: [`experiments/`](experiments/)
- Fungsi untuk preprocessing, pipeline, evaluasi, dan visualisasi: [`src/`](src/)
- Konfigurasi final serta model hasil refit seluruh data: [`models/`](models/)
- Konfigurasi, seed, lingkungan, dan petunjuk reproduksi: [`reproducibility/`](reproducibility/)
- Data dan sumbernya: [`data/README.md`](data/README.md)

## Hasil utama dan batas interpretasi

M6 memilih HistGradientBoosting (`max_iter=150`, `max_leaf_nodes=7`, `learning_rate=0.05`) pada enam dari sepuluh outer fold. Nilai PR-AUC outer CV sebesar `0,6628 ± 0,0204`, berdekatan dengan Random Forest (`0,6614 ± 0,0222`). Hasil M7 bersifat diagnostik dan bukan evaluasi pada data baru. Pipeline di `models/final_model/` dilatih ulang untuk contoh inferensi; pipeline itu belum divalidasi untuk penggunaan operasional.

## Pemetaan terhadap panduan repository

Notebook mengikuti sembilan tahap pada struktur proyek. Hasil dikelompokkan berdasarkan jenis di `results/figures/`, `results/tables/`, `results/evaluation/`, dan `results/error_analysis/`; subfolder M2–M7 menjaga keterkaitan dengan eksperimen asal. Laporan tiap milestone disimpan di `reports/M2/`–`reports/M7/`.

Sebelum mengumpulkan, cocokkan identitas kelompok dan hasil pada PDF dengan dokumen M1–M7. Periksa juga tabel, gambar, dan jumlah halamannya.
