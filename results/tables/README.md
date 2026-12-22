# Tabel Hasil

Tabel disimpan sebagai CSV dan dikelompokkan menurut milestone asal:

- `m1/`: belum ada tabel terpisah; hasil validasi M1 tercantum di notebook 04.
- `m2/` dan `m3/`: perbandingan kandidat model dan fitur.
- `m4/`: perbandingan model dan skor outer fold.
- `m6/`: hasil tuning, skor outer fold, seleksi, dan perbandingan model final.
- `m7/`: permutation importance untuk analisis diagnostik.

Konfigurasi eksperimen ada di `results/evaluation/`; analisis kesalahan ada di `results/error_analysis/`; grafik ada di `results/figures/`. Nilai utama pemilihan model berasal dari [perbandingan M6](m6/perbandingan_model_milestone6.csv).
