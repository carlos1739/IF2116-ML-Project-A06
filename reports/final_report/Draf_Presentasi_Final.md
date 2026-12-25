# Draf Presentasi Final - Project A06

Gunakan susunan ini untuk menyiapkan presentasi dan latihan tanya jawab. Laporan tertulisnya ada di `reports/final_report/Final_Project_Report_A06.pdf`.

**Judul:** Analisis dan Prediksi Churn Pelanggan Telekomunikasi  
**Project ID:** A06  
**Kelas:** IF-A  
**Kelompok:** Telco  
**Anggota:** CARLOS LEONARDO J. DONGORAN (231111859); YOHANES CORNELIUS WILLFREDI SIMANJUNTAK (231111676); Radhit Maulana (231110680)  
**Dataset:** Telco Customer Churn
**Repository:** https://github.com/carlos1739/IF2116-ML-Project-A06

## Susunan presentasi

1. **Identitas dan tujuan.** Perkenalkan anggota, Project ID A06, dataset, dan pertanyaan yang ingin dijawab.
2. **Masalah dan batas klaim.** Model memeringkat risiko churn pada snapshot historis; hasil tidak mengukur waktu churn, sebab-akibat, atau dampak intervensi.
3. **Data dan EDA.** Dataset berisi 7.043 pelanggan; 1.869 (26,54%) berlabel churn. Tampilkan distribusi kelas serta pola menurut kontrak atau layanan.
4. **Preprocessing dan fitur.** Hapus `customerID`, konversi `TotalCharges`, rapikan kategori, hitung `TotalServices`; jelaskan alasan `TenureGroup` tidak dipakai di M6/M7.
5. **Rancangan eksperimen.** Logistic Regression menjadi baseline; Random Forest dan HistGradientBoosting menjadi kandidat. M6 memakai nested repeated stratified CV dengan PR-AUC sebagai metrik utama.
6. **Tuning dan perbandingan.** Jelaskan grid delapan kombinasi per model pohon serta hasil outer CV. Selisih HGB dan RF kecil; jangan menyebutnya bukti keunggulan statistik.
7. **Model final dan evaluasi.** HGB dipilih oleh aturan M6. Pisahkan estimasi outer CV M6 dari evaluasi diagnostik retrospektif M7.
8. **Interpretasi dan kesalahan.** Tampilkan permutation importance dan confusion matrix. Ingatkan bahwa hasil bergantung pada split dan threshold, serta tidak membuktikan sebab-akibat.
9. **Keterbatasan dan reproduksibilitas.** Jelaskan tidak ada validasi temporal independen, biaya FP/FN belum tersedia, serta cara menjalankan notebook.
10. **Kesimpulan dan tanya jawab.** Jawab pertanyaan proyek. Setiap anggota perlu siap menjelaskan metode, hasil, kontribusi, dan keterbatasannya.

## Angka utama untuk latihan defense

- M6 outer-CV PR-AUC: HGB `0,6628 ± 0,0204`; Random Forest `0,6614 ± 0,0222`; Logistic Regression `0,6559 ± 0,0230`.
- HGB terpilih di 6 dari 10 outer fold; RF di 4. Pilihan final mengikuti aturan seleksi M6, bukan klaim signifikansi statistik.
- M7 diagnostik (split stratified 75/25, seed 42): PR-AUC `0,6552`, ROC-AUC `0,8480`, recall `0,5054`; 231 FN dan 121 FP pada threshold deskriptif 0,5.
- M7 bukan holdout independen: dataset dan hasil telah ditinjau pada milestone sebelumnya.

## Pertanyaan latihan

- Mengapa PR-AUC lebih sesuai daripada akurasi sebagai metrik utama?
- Apa perbedaan inner CV dan outer CV pada M6?
- Mengapa HGB dipilih meskipun selisih PR-AUC dengan RF kecil?
- Apa arti threshold 0,5, false positive, dan false negative bagi keputusan retensi?
- Mengapa permutation importance tidak membuktikan sebab-akibat?
- Bagaimana tiap anggota dapat menjelaskan keseluruhan proyek saat individual defense?

**Catatan:** samakan nomor tabel, gambar, dan angka di slide dengan PDF final. Jelaskan bahwa hasil M5/M7 bukan evaluasi independen.
