# Artefak Pipeline Final

Dari root repository, jalankan `python -m src.models` untuk membuat `hgb_churn_pipeline.joblib` dan metadata run.

Pipeline menggunakan konfigurasi terpilih M6 dan dilatih ulang pada seluruh dataset. Hasil pada data latih bukan ukuran kinerja. Model juga belum siap dipakai untuk keputusan retensi; perlu validasi temporal, kalibrasi, dan kebijakan bisnis terlebih dahulu.
