# Model Final

`model_config.json` menyimpan parameter model yang dipilih di M6. Untuk membuat pipeline dengan parameter tersebut, jalankan `python -m src.models`. File hasilnya tersimpan di `models/final_model/`.

Pipeline dilatih ulang menggunakan seluruh dataset untuk keperluan inferensi; hasil training ini bukan evaluasi. Ringkasan evaluasi ada di outer CV M6. Split M7 hanya digunakan untuk diagnosis retrospektif.
