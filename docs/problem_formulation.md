# Rumusan Masalah

## Latar belakang

Pelanggan yang berhenti menggunakan layanan dapat berdampak pada usaha penyedia telekomunikasi. Kelompok menggunakan dataset Telco Customer Churn untuk melihat apakah informasi pelanggan yang tersedia dapat membantu mengurutkan risiko churn.

## Pertanyaan proyek

1. Seberapa baik model membedakan dan mengurutkan pelanggan yang berlabel churn dari pelanggan lainnya?
2. Bagaimana hasil baseline dan model kandidat jika dibandingkan dengan rancangan evaluasi yang sama?
3. Fitur mana yang paling memengaruhi skor model final menurut permutation importance?

## Tujuan dan batas klaim

- Memeriksa distribusi label dan pola pada fitur.
- Membandingkan baseline dengan model kandidat menggunakan PR-AUC.
- Memilih konfigurasi lewat nested cross-validation serta mencatat kesalahan dan keterbatasan model.

Data yang tersedia tidak mencatat urutan waktu ataupun kapan churn terjadi. Karena itu, hasil hanya menggambarkan pola prediksi pada dataset ini. Hasil tidak menunjukkan penyebab churn, kinerja pada periode mendatang, atau dampak tindakan retensi.
