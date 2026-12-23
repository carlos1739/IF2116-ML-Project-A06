# Instruksi Menjalankan Ulang

## Menyiapkan environment

Gunakan Python 3.11.9 dan pasang dependensi dari satu manifest proyek:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name a06-final --display-name "Python 3.11.9 A06 final"
```

Versi pustaka yang tercatat untuk run milestone sebelumnya tersedia di `reproducibility/environment.txt`. Beberapa hasil historis dijalankan dengan versi berbeda; memasang dependensi saat ini tidak menjamin reproduksi bit-per-bit atas run tersebut.

## Menjalankan notebook

Dari root repository, aktifkan environment lalu jalankan JupyterLab:

```powershell
python -m jupyter lab
```

Buka notebook bernomor di `notebooks/`, pilih kernel **Python 3.11.9 A06 final**, lalu jalankan sel dari atas ke bawah. Jalankan 07 sebelum 08 karena notebook perbandingan membaca tabel outer-fold yang dihasilkan proses tuning. Notebook 09 menyatukan analisis diagnostik M5 dan evaluasi retrospektif M7; hasil M7 bukan holdout independen.

## Refit model dan laporan

```powershell
python -m src.models
python reports/final_report/build_final_report.py
```

Perintah kedua membuat DOCX dan PDF laporan final. Perintah pertama melatih ulang pipeline dengan seluruh data untuk menghasilkan artefak inferensi; hasilnya bukan evaluasi. Untuk evaluasi, gunakan outer CV M6.

Jika eksperimen dijalankan ulang, cocokkan hash dataset, versi pustaka, seed, konfigurasi, dan berkas CSV/JSON/gambar di `results/`. Jangan gabungkan hasil dari run yang berbeda.
