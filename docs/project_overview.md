# Ikhtisar Proyek

| Informasi | Nilai |
|---|---|
| Project ID | A06 |
| Judul | Analisis dan Prediksi Churn Pelanggan Telekomunikasi |
| Kelas / kelompok | IF-A / Telco |
| Anggota | CARLOS LEONARDO J. DONGORAN (231111859); YOHANES CORNELIUS WILLFREDI SIMANJUNTAK (231111676); Radhit Maulana (231110680) |
| Dataset | Telco Customer Churn |
| Repository | https://github.com/carlos1739/IF2116-ML-Project-A06 |

Dalam tujuh milestone, kelompok mengolah data pelanggan, membandingkan beberapa model, lalu menafsirkan hasilnya. Semua eksperimen memakai satu snapshot dataset Telco Customer Churn.

Model yang dipilih pada M6 adalah HistGradientBoosting (`max_iter=150`, `max_leaf_nodes=7`, `learning_rate=0.05`). Nilai PR-AUC outer CV sebesar `0.6628 ± 0.0204`, sedikit di atas Random Forest (`0.6614 ± 0.0222`). Selisih tersebut kecil dan tidak membuktikan bahwa HGB akan selalu lebih baik, terutama pada data dari periode lain.

## Dokumen Presentasi Final

- [PDF laporan presentasi final (13 halaman)](../reports/final_report/Final_Project_Report_A06.pdf)
- [DOCX yang dapat diedit](../reports/final_report/Final_Project_Report_A06.docx)
- [Instruksi menjalankan eksperimen dan membangun ulang laporan](../reproducibility/run_instructions.md)

PDF tersebut adalah laporan presentasi final 10–15 halaman. Arsip laporan milestone gabungan merupakan dokumen berbeda dan tidak menggantikan PDF final ini.

Laporan, notebook, hasil eksperimen, dan petunjuk menjalankan ulang tersedia melalui [README utama](../README.md). Model dibuat untuk keperluan proyek akademik, bukan untuk menentukan tindakan terhadap pelanggan.
