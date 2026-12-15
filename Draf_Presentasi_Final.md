# Draf Presentasi Final - Project A06

> Outline editable untuk menyusun slide dan latihan defense. Bukan file presentasi final atau PDF. Periksa kelas dan identitas anggota sebelum dipakai.

**Judul:** Analisis dan Prediksi Churn Pelanggan Telekomunikasi  
**Project ID:** A06  
**Kelas:** IF-A  
**Kelompok:** Telco  
**Anggota:** CARLOS LEONARDO J. DONGORAN (231111859); YOHANES CORNELIUS WILLFREDI SIMANJUNTAK (231111676); Radhit Maulana (231110680)  
**Repository:** https://github.com/carlos1739/analisis_telco

## Slide 1 - Judul dan identitas (30 detik)

- Project A06: prediksi churn pelanggan telekomunikasi.
- Perkenalkan anggota dan pembagian kontribusi masing-masing.
- Dataset publik Telco Customer Churn; eksperimen akademik, bukan sistem produksi.

## Slide 2 - Rumusan Masalah (1 menit)

- Churn dapat berdampak pada pendapatan. Proyek ini mempelajari pola churn dan membandingkan model untuk memeringkat risikonya.
- Pertanyaan utama: seberapa baik model memeringkat risiko churn, dan fitur apa yang paling berpengaruh pada prediksi?
- Dataset hanya berupa satu snapshot, jadi hasilnya tidak menunjukkan kapan pelanggan akan churn atau apakah suatu fitur menyebabkan churn.

## Slide 3 - Dataset dan Eksplorasi Data (1,5 menit)

- Dataset berisi 7.043 pelanggan: 1.869 churn (26,54%) dan 5.174 tidak churn (73,46%).
- Karena jumlah pelanggan churn lebih sedikit, akurasi saja tidak cukup untuk menilai model.
- Pada eksplorasi awal, churn tampak berbeda menurut lama berlangganan, jenis kontrak, layanan internet, dan metode pembayaran. Ini adalah pola pada data historis, bukan bukti penyebab.

## Slide 4 - Pra-pemrosesan dan Rekayasa Fitur (1 menit)

- Menghapus ID `customerID`; mengubah `TotalCharges` ke numerik dan membersihkan kategori layanan.
- `TotalServices` dihitung tanpa menggunakan target.
- Scaling numerik dan one-hot encoding kategorikal dilakukan di dalam pipeline.
- `TenureGroup` dikeluarkan dari M6/M7 karena batasnya ditentukan setelah EDA melihat label.

## Slide 5 - Rancangan Eksperimen dan Baseline (1 menit)

- M1–M5 membangun baseline, membandingkan model dan fitur, lalu menambah analisis diagnostik.
- PR-AUC merangkum hubungan precision dan recall saat ambang prediksi berubah. Metrik ini dipakai karena pelanggan churn jumlahnya lebih sedikit.
- M6 memakai nested repeated stratified CV: inner 3-fold memilih parameter, sedangkan outer 5-fold dengan 2 pengulangan mengukur hasilnya.
- Pipeline mencegah scaler dan encoder mempelajari informasi dari fold validasi.

## Slide 6 - Pengembangan Model dan Tuning (2 menit)

- M6 membandingkan Logistic Regression sebagai baseline dengan Random Forest dan HistGradientBoosting.
- Random Forest dan HistGradientBoosting masing-masing diuji pada 8 kombinasi parameter; pemilihan memakai PR-AUC inner CV.
- Konfigurasi HGB terpilih: 150 iterasi, maksimal 7 daun per pohon, dan laju belajar 0,05.
- Sederhananya, iterasi mengatur jumlah pohon, jumlah daun membatasi kerumitan tiap pohon, dan laju belajar mengatur besar kontribusi tiap pohon.

## Slide 7 - Perbandingan dan Pemilihan Model (2 menit)

- Rata-rata PR-AUC outer CV (± simpangan baku): Logistic Regression 0,6559 ± 0,0230; RF 0,6614 ± 0,0222; HGB 0,6628 ± 0,0204. Skor outer fold hanya mengukur performa, bukan memilih parameter; simpangan baku menunjukkan variasi antar-fold.
- Inner CV memilih HGB pada 6 dari 10 outer fold dan RF pada 4 fold. Selisih skornya kecil dan bukan bukti bahwa HGB selalu lebih baik.
- Threshold 0,5 adalah batas untuk mengubah skor risiko menjadi prediksi churn/tidak churn. Pada batas ini RF memiliki recall lebih tinggi; biaya FP/FN perlu dipertimbangkan sebelum memilih model untuk retensi.

## Slide 8 - Evaluasi Diagnostik dan Analisis Kesalahan (1,5 menit)

- Split diagnostik M7 75/25, seed 42: PR-AUC 0,6552, ROC-AUC 0,8480, recall 0,5054.
- Matriks kebingungan: 1.173 pelanggan tidak churn dikenali dengan benar (TN), 121 keliru ditandai churn (FP), 231 pelanggan churn terlewat (FN), dan 236 churn dikenali (TP).
- Pada kontrak satu tahun dan dua tahun, semua churn aktual terlewat (masing-masing 43 dan 10 kasus). Jumlah kasusnya kecil, jadi baca temuan ini dengan hati-hati.
- Hasil M7 bersifat diagnostik; split ini bukan pengujian independen pada data baru karena dataset sudah digunakan pada milestone sebelumnya.

## Slide 9 - Interpretasi Model (1,5 menit)

- Permutation importance mengukur perubahan PR-AUC setelah satu fitur diacak. Penurunan lebih besar berarti model lebih bergantung pada fitur itu di split ini, bukan berarti fitur tersebut menyebabkan churn.
- Tiga fitur dengan penurunan terbesar: Contract (0,1345), tenure (0,1313), dan InternetService (0,0810).
- Grafik tersedia di `results/m7/m7_permutation_importance.png`.

## Slide 10 - Batasan, Reproduksibilitas, dan Kesimpulan (1 menit)

- Data hanya satu snapshot dan belum ada validasi pada periode baru. Uji noise M7 adalah simulasi, bukan pengganti validasi temporal.
- Untuk mengulang hasil, jalankan notebook dan cocokkan versi paket serta artefak di `results/m7/`. Runtime saat ini memakai beberapa versi di luar batas `requirement.txt`.
- HGB dipilih dengan aturan seleksi M6, tetapi belum siap dipakai untuk tindakan pelanggan. Langkah berikutnya adalah validasi pada data baru dan penetapan threshold berdasarkan biaya FP/FN serta kapasitas retensi.

**Estimasi durasi total: 13 menit.**

## Pertanyaan Latihan untuk Sidang

Setiap anggota perlu memahami seluruh proyek, bukan hanya bagian yang dikerjakannya.

### Masalah dan data

- Mengapa kelompok memilih dataset ini, dan masalah apa yang ingin dijawab?
- Apa risiko atau keterbatasan yang muncul dari karakteristik dataset?

### Model dan tuning

- Mengapa Logistic Regression, Random Forest, dan HistGradientBoosting dipilih?
- Hyperparameter mana yang diuji, dan mengapa rentang nilainya dipilih?
- Mengapa memakai Grid Search, bukan Random Search atau Optuna?
- Bagaimana Pipeline dan cross-validation membantu mencegah data leakage?

### Pemilihan dan interpretasi model

- Mengapa HGB dipilih sebagai model final? Apakah skor tertinggi selalu berarti model terbaik?
- Apa arti rata-rata dan simpangan baku pada hasil cross-validation?
- Fitur apa yang paling memengaruhi prediksi, dan apa kelemahan model yang ditemukan?

### Reproduksibilitas dan kontribusi

- Bagaimana menjalankan ulang eksperimen, dan apa fungsi `random_state`?
- Bagaimana memeriksa bahwa hasil berasal dari konfigurasi dan versi paket yang sama?
- Apa kontribusi setiap anggota, keputusan teknis yang dibuat, dan kesulitan yang diatasi?
