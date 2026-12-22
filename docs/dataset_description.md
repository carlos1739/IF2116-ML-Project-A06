# Deskripsi Dataset

## Sumber dan isi

Kelompok menggunakan dataset Telco Customer Churn dari [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). Salinan yang dipakai tersimpan di `data/raw/Churn_Customer_telco.zip`, berisi satu file CSV. Notebook membaca CSV langsung dari arsip. Setiap baris mewakili satu pelanggan pada satu snapshot; tidak ada kolom tanggal maupun horizon prediksi.

Dataset memiliki 7.043 baris dan 21 kolom, termasuk target `Churn` serta identifier `customerID`. Sebanyak 1.869 baris (26,54%) berlabel churn, sedangkan 5.174 (73,46%) tidak churn. Model M6 tidak memakai `customerID` dan menambahkan fitur `TotalServices`, sehingga menggunakan 20 fitur.

## Pemahaman dan temuan EDA

Kolom mencatat demografi, layanan, kontrak, metode pembayaran, masa berlangganan, biaya bulanan dan total, serta label churn. Tingkat churn pada data ini sekitar 42,7% untuk kontrak month-to-month, 11,3% untuk one-year, dan 2,8% untuk two-year. Angka ini menggambarkan data yang diamati, bukan bukti bahwa jenis kontrak menyebabkan churn. EDA M1 juga menemukan asosiasi kategorikal yang relatif kuat pada `Contract`, `InternetService`, dan `PaymentMethod`.

Distribusi dan perbandingan EDA untuk laporan final dihitung dari arsip lokal saat laporan dibangun. Lihat [laporan final](../reports/final_report/Final_Project_Report_A06.pdf) dan [notebook M1](../notebooks/04_baseline_model.ipynb).

## Pembersihan dan batas data

Dalam preprocessing, `TotalCharges` diubah ke numerik dan nilai yang gagal dikonversi diisi dengan 0. Notebook juga merapikan kategori, menghapus `customerID` dari fitur, dan mengubah label menjadi `Yes=1` serta `No=0`. Sebelum membagikan arsip dataset di luar repository, periksa ketentuan penggunaan pada halaman sumber.
