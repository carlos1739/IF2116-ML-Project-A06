# Prediksi Churn Pelanggan Telekomunikasi

Proyek ini mengkaji prediksi churn pelanggan telekomunikasi melalui tujuh milestone. Dokumentasi mengikuti urutan pengerjaan: analisis data dan baseline, perbandingan model dan fitur, pengembangan serta evaluasi model, penalaan dan pemilihan model, lalu interpretasi, uji ketahanan, reproduksibilitas, dan finalisasi.

## Dokumentasi per milestone

- [Milestone 1: Analisis Awal dan Baseline Prediksi Churn Telco](README_Milestone1_Analisis_Churn_Telco.md) - pembersihan data, eksplorasi, rekayasa fitur, dan pengujian model awal.
- [Milestone 2: Eksperimen Model dan Validasi Churn Telco](README_Milestone2_Eksperimen_Model_Churn_Telco.md) - perbandingan model tambahan dengan protokol evaluasi yang konsisten.
- [Milestone 3: Analisis dan Eksperimen Fitur Churn Telco](README_Milestone3_Analisis_Eksperimen_Fitur_Churn_Telco.md) - pengujian fitur hasil rekayasa dan seleksi fitur.
- [Milestone 4: Pengembangan Model Churn Telco](README_Milestone4_Pengembangan_Model_Churn_Telco.md) - perbandingan Random Forest dengan HistGradientBoosting yang dituning.
- [Milestone 5: Evaluasi Lanjutan dan Analisis Diagnostik](README_Milestone5_Evaluasi_Lanjutan_Analisis_Diagnostik.md) - hasil analisis distribusi error, segmen, threshold, kurva diagnostik, learning curve, dan robustness.
- [Milestone 6: Penalaan Hyperparameter dan Pemilihan Model](README_Milestone6_Tuning_dan_Model_Selection.md) - nested cross-validation, penalaan dua keluarga model, perbandingan kandidat, dan alasan pemilihan model.
- [Milestone 7: Interpretasi Model dan Finalisasi Proyek](README_Milestone7_Project_Finalization.md) - interpretasi model, analisis kesalahan, uji ketahanan, dan reproduksibilitas.

## Notebook

Notebook untuk setiap tahap tersedia di folder `notebook/`:

- [Milestone 1: Analisis Awal dan Baseline Prediksi Churn Telco](notebook/milestone1_churn_baseline.ipynb)
- [Milestone 2: Eksperimen Model dan Validasi Churn Telco](notebook/milestone2_model_experiments.ipynb)
- [Milestone 3: Analisis dan Eksperimen Fitur Churn Telco](notebook/milestone3_feature_experiments.ipynb)
- [Milestone 4: Pengembangan Model Churn Telco](notebook/milestone4_advanced_model_experiments.ipynb)
- [Milestone 5: Evaluasi Lanjutan dan Analisis Diagnostik](notebook/milestone5_diagnostic_analysis.ipynb)
- [Milestone 6: Penalaan Hyperparameter dan Pemilihan Model](notebook/milestone6_hyperparameter_tuning.ipynb)
- [Milestone 7: Interpretasi Model dan Finalisasi Proyek](notebook/milestone7_project_finalization.ipynb)

## Hasil per milestone

Artefak hasil disimpan terpisah agar mudah ditemukan:

- [M1 - hasil notebook](results/m1/)
- [M2 - hasil eksperimen model](results/m2/)
- [M3 - hasil eksperimen fitur](results/m3/)
- [M4 - hasil pengembangan model dan laporan](results/m4/)
- [M5 - hasil diagnostik](results/m5/)
- [M6 - hasil tuning dan seleksi model](results/m6/)
- [M7 - interpretasi, error analysis, dan robustness](results/m7/)

M1 dan M5 belum mengekspor tabel/konfigurasi sebagai file terpisah; catatan di folder masing-masing mengarahkan ke notebook dan laporan sumber.

## Draf presentasi final

- [Outline presentasi dan catatan defense](Draf_Presentasi_Final.md) - draf editable; PDF dan slide final belum dibuat.
