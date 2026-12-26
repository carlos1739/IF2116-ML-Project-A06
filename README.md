<div align="center">

# Analisis Prediksi Churn Pelanggan Telekomunikasi

Eksperimen Machine Learning untuk mengurutkan risiko churn pelanggan Telco dengan data tabular dan model klasifikasi yang dapat direproduksi.

![Project](https://img.shields.io/badge/Project-A06-2563EB?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.0.6-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.4.6-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

[![Final Report](https://img.shields.io/badge/Laporan-Final_Project_Report_A06.pdf-DC2626?style=for-the-badge&logo=adobeacrobatreader&logoColor=white)](reports/final_report/Final_Project_Report_A06.pdf)
[![DOCX](https://img.shields.io/badge/Source-Final_Project_Report_A06.docx-2563EB?style=for-the-badge&logo=microsoftword&logoColor=white)](reports/final_report/Final_Project_Report_A06.docx)
[![Notebook](https://img.shields.io/badge/Notebook-M7-EF6C00?style=for-the-badge&logo=jupyter&logoColor=white)](notebooks/09_final_model_evaluation.ipynb)

</div>

---

## Identitas Proyek

| Informasi | Keterangan |
|---|---|
| **Project ID** | **A06** |
| **Judul** | Analisis dan Prediksi Churn Pelanggan Telekomunikasi |
| **Kelas / Kelompok** | IF-A / Telco |
| **Anggota** | Carlos Leonardo J. Dongoran (231111859); Yohanes Cornelius Willfredi Simanjuntak (231111676); Radhit Maulana (231110680) |
| **Mata Kuliah** | Pembelajaran Mesin (IF2116) |
| **Repository** | [carlos1739/IF2116-ML-Project-A06](https://github.com/carlos1739/IF2116-ML-Project-A06) |

---

## Gambaran Proyek

Setiap pelanggan telekomunikasi yang berhenti berlangganan dapat berdampak pada pendapatan penyedia layanan. Proyek ini membangun sistem klasifikasi biner untuk:

- Mengurutkan pelanggan berdasarkan risiko churn.
- Membandingkan model baseline dan model lanjutan.
- Menentukan model final melalui nested cross-validation.
- Menjelaskan fitur yang berpengaruh, jenis kesalahan, dan keterbatasan model.

**Pertanyaan proyek:** bagaimana model klasifikasi dapat membedakan dan memeringkat pelanggan churn, serta fitur apa yang paling memengaruhi prediksi model final?

> [!NOTE]
> Hasil proyek merupakan eksperimen akademik pada satu snapshot data. Model belum dibuktikan untuk peramalan periode baru atau penggunaan sebagai sistem keputusan retensi otomatis.

---

## Pipeline Eksperimen

```mermaid
flowchart LR
    A["Raw Dataset<br/>7.043 pelanggan"] --> B["Data Understanding<br/>Cleaning dan EDA"]
    B --> C["Preprocessing<br/>Scaler dan One-Hot Encoding"]
    C --> D["Feature Engineering<br/>TotalServices"]
    D --> E["Baseline dan Kandidat Model"]
    E --> F["Hyperparameter Tuning<br/>Nested Cross-Validation"]
    F --> G["Pemilihan Model Final<br/>HistGradientBoosting"]
    G --> H["Evaluasi Diagnostik<br/>Interpretasi dan Error Analysis"]

    style A fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A
    style B fill:#E0E7FF,stroke:#4F46E5,color:#312E81
    style C fill:#FCE7F3,stroke:#DB2777,color:#831843
    style D fill:#FFEDD5,stroke:#EA580C,color:#7C2D12
    style E fill:#DCFCE7,stroke:#16A34A,color:#14532D
    style F fill:#FEF3C7,stroke:#D97706,color:#78350F
    style G fill:#CCFBF1,stroke:#0D9488,color:#134E4A
    style H fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D
```

---

## Dataset

Dataset yang digunakan adalah [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), dengan satu baris untuk setiap pelanggan.

| Properti | Nilai |
|---|---:|
| Observasi | 7.043 |
| Fitur asli | 19 |
| Fitur numerik | `tenure`, `MonthlyCharges`, `TotalCharges` |
| Target | `Churn`: 1 untuk Yes; 0 untuk No |
| Pelanggan churn | 1.869 (26,54%) |
| Pelanggan tidak churn | 5.174 (73,46%) |
| Duplikat | Tidak ditemukan |

<div align="center">

| Bagian data | Jumlah sampel | Proporsi | Penggunaan |
|---|---:|---:|---|
| **Training split M7** | **5.282** | **75%** | Fit model diagnostik |
| **Test split M7** | **1.761** | **25%** | Evaluasi diagnostik |
| **Validation** | 3-fold inner CV | - | Pemilihan hyperparameter M6 |
| **Outer evaluation** | 10 outer fold | - | Estimasi performa M6 |

</div>

> [!TIP]
> Dataset mentah tersedia di `data/raw/Churn_Customer_telco.zip`. Hash SHA-256 yang digunakan pada run M7 adalah `82ff113a9c3e57e7293f4712bd4e95b01dc7d08deb4ec05faef8d1e42e83ea9d`.

---

## Preprocessing dan Rekayasa Fitur

- `customerID` dikeluarkan karena hanya merupakan identifier.
- `TotalCharges` dikonversi menjadi numerik dan nilai kosong diisi `0`.
- `SeniorCitizen` diperlakukan sebagai fitur kategorikal.
- `StandardScaler` diterapkan pada fitur numerik.
- `OneHotEncoder(handle_unknown="ignore")` diterapkan pada fitur kategorikal.
- `TotalServices` dihitung sebagai jumlah layanan bernilai `Yes`.
- `TenureGroup` digunakan pada eksperimen M3 tetapi dikeluarkan dari model final karena batas kategori ditentukan setelah EDA melihat target.
- Tidak ada penghapusan outlier berdasarkan IQR.

---

## Perbandingan Model

M6 membandingkan Logistic Regression, Random Forest, dan HistGradientBoosting menggunakan nested cross-validation. **PR-AUC** dipakai sebagai metrik utama karena kelas churn tidak seimbang.

| Model | PR-AUC ± SD | ROC-AUC ± SD | Recall @0.5 | Precision @0.5 | F1 @0.5 | Accuracy @0.5 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,6559 ± 0,0230 | 0,8449 ± 0,0132 | 0,5521 | 0,6571 | 0,5998 | 0,8047 |
| Random Forest | 0,6614 ± 0,0222 | 0,8476 ± 0,0120 | **0,7713** | 0,5369 | **0,6330** | 0,7627 |
| **HistGradientBoosting** | **0,6628 ± 0,0204** | **0,8481 ± 0,0126** | 0,5318 | **0,6635** | 0,5901 | **0,8041** |

### Model Final

```text
HistGradientBoostingClassifier
├── max_iter = 150
├── max_leaf_nodes = 7
├── learning_rate = 0.05
├── min_samples_leaf = 30
├── l2_regularization = 1.0
└── random_state = 42
```

HistGradientBoosting terpilih pada **6 dari 10 outer fold** dan memperoleh PR-AUC tertinggi pada outer CV M6. Pemilihan tersebut didasarkan pada metrik, stabilitas, kompleksitas, dan efisiensi. Selisih performanya dengan Random Forest relatif kecil dan tidak membuktikan keunggulan statistik.

---

## Evaluasi Diagnostik

Split 75/25 dengan seed `42` pada M7 hanya digunakan sebagai evaluasi diagnostik. Hasilnya bukan holdout independen.

| Metrik | Hasil |
|---|---:|
| Accuracy | 0,8001 |
| Precision | 0,6611 |
| Recall | 0,5054 |
| F1-score | 0,5728 |
| ROC-AUC | 0,8480 |
| **PR-AUC** | **0,6552** |
| True Negative | 1.173 |
| False Positive | 121 |
| False Negative | 231 |
| True Positive | 236 |

Pada threshold `0,5`, model menemukan sekitar separuh pelanggan churn. Menurunkan threshold dapat meningkatkan Recall tetapi menambah False Positive.

---

## Interpretasi Model

Permutation importance dihitung dengan mengacak setiap fitur 10 kali dan mengukur penurunan PR-AUC pada split diagnostik.

| Peringkat | Fitur | Penurunan PR-AUC |
|---:|---|---:|
| 1 | `Contract` | **0,1345** |
| 2 | `tenure` | **0,1313** |
| 3 | `InternetService` | **0,0810** |
| 4 | `TotalCharges` | 0,0166 |

Tiga fitur teratas sejalan dengan temuan EDA:

- Kontrak bulanan memiliki tingkat churn lebih tinggi.
- Pelanggan dengan tenure pendek lebih sering churn.
- Pengguna fiber optic memiliki tingkat churn lebih tinggi.

> [!WARNING]
> Permutation importance menunjukkan asosiasi prediktif, bukan hubungan sebab-akibat.

---

## Galeri Hasil

<div align="center">
<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/m7/m7_confusion_matrix.png" width="100%" alt="Confusion Matrix M7"/>
      <br/><b>Confusion Matrix Model Final</b>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/m7/m7_roc_pr_curves.png" width="100%" alt="ROC dan Precision-Recall M7"/>
      <br/><b>Kurva ROC dan Precision-Recall</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/figures/m6/perbandingan_model_milestone6.png" width="100%" alt="Perbandingan Model M6"/>
      <br/><b>Perbandingan Model M6</b>
    </td>
    <td align="center" width="50%">
      <img src="results/figures/m7/m7_permutation_importance.png" width="100%" alt="Permutation Importance M7"/>
      <br/><b>Permutation Importance M7</b>
    </td>
  </tr>
</table>
</div>

---

## Struktur Direktori

```text
IF2116-ML-Project-A06/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
├── data/
│   ├── README.md
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_baseline_model.ipynb
│   ├── 05_candidate_models.ipynb
│   ├── 06_advanced_experiments.ipynb
│   ├── 07_hyperparameter_tuning.ipynb
│   ├── 08_model_comparison.ipynb
│   └── 09_final_model_evaluation.ipynb
├── src/
├── experiments/
├── results/
│   ├── figures/
│   ├── tables/
│   ├── evaluation/
│   └── error_analysis/
├── models/
│   ├── final_model/
│   └── model_config.json
├── reports/
│   ├── M2/
│   ├── M3/
│   ├── M4/
│   ├── M5/
│   ├── M6/
│   ├── M7/
│   └── final_report/
└── reproducibility/
    ├── environment.txt
    ├── random_state.md
    ├── experiment_config.json
    └── run_instructions.md
```

---

## Instalasi

### 1. Clone Repository

```bash
git clone https://github.com/carlos1739/IF2116-ML-Project-A06.git
cd IF2116-ML-Project-A06
```

### 2. Buat Environment

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name a06-final --display-name "Python 3.11.9 A06 final"
```

**Linux/macOS**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name a06-final --display-name "Python 3.11.9 A06 final"
```

> [!TIP]
> Gunakan Python `3.11.9` agar runtimenya sesuai dengan eksperimen yang tercatat. GPU tidak diwajibkan karena model dan pipeline memakai eksekusi CPU scikit-learn.

### 3. Jalankan Notebook

```bash
jupyter lab
```

Pilih kernel **Python 3.11.9 A06 final**, lalu jalankan notebook dari folder `notebooks/`. Urutan yang disarankan:

```text
01 → 02 → 03 → 04 → 05 → 06 → 07 → 08 → 09
```

Untuk memperbarui laporan final:

```bash
python reports/final_report/build_final_report.py
```

> [!WARNING]
> Pastikan data mentah `data/raw/Churn_Customer_telco.zip` tersedia sebelum menjalankan notebook.

---

## Reproduksibilitas

- **Project ID:** A06
- **Random seed:** 42 untuk outer CV, inner CV, split diagnostik, dan uji perturbasi
- **Split sensitivity:** 42, 17, 29, 53, dan 71
- **Dataset SHA-256:** `82ff113a9c3e57e7293f4712bd4e95b01dc7d08deb4ec05faef8d1e42e83ea9d`
- **Konfigurasi:** [`reproducibility/experiment_config.json`](reproducibility/experiment_config.json)
- **Seed dan random state:** [`reproducibility/random_state.md`](reproducibility/random_state.md)
- **Petunjuk run:** [`reproducibility/run_instructions.md`](reproducibility/run_instructions.md)

Milestone 1–4 dijalankan dengan versi pustaka historis yang berbeda. Jalankan ulang seluruh eksperimen pada environment terbaru dapat menghasilkan selisih kecil pada waktu eksekusi atau hasil numerik.

---

## Keterbatasan

- Dataset hanya satu snapshot tanpa urutan waktu atau horizon prediksi.
- Split M7 bersifat diagnostik dan bukan holdout independen.
- Recall sekitar `0,5054` pada threshold `0,5`.
- Biaya False Positive, False Negative, dan kapasitas tim retensi belum tersedia.
- Probabilitas model belum dikalibrasi.
- Permutation importance dan analisis segmen tidak membuktikan sebab-akibat.

---

## Dokumentasi dan Artefak

| Artefak | Lokasi |
|---|---|
| Laporan PDF final | [`reports/final_report/Final_Project_Report_A06.pdf`](reports/final_report/Final_Project_Report_A06.pdf) |
| Sumber DOCX final | [`reports/final_report/Final_Project_Report_A06.docx`](reports/final_report/Final_Project_Report_A06.docx) |
| Ringkasan M6 | [`reports/M6/README.md`](reports/M6/README.md) |
| Ringkasan M7 | [`reports/M7/README.md`](reports/M7/README.md) |
| Notebook M6 | [`notebooks/07_hyperparameter_tuning.ipynb`](notebooks/07_hyperparameter_tuning.ipynb) |
| Notebook M7 | [`notebooks/09_final_model_evaluation.ipynb`](notebooks/09_final_model_evaluation.ipynb) |
| Model final | [`models/final_model/`](models/final_model/) |
| Hasil M6 | [`results/evaluation/m6/`](results/evaluation/m6/) |
| Hasil M7 | [`results/evaluation/m7/`](results/evaluation/m7/) |

---

## Kesimpulan

HistGradientBoosting memperoleh PR-AUC outer CV `0,6628 ± 0,0204` pada M6 dan terpilih pada 6 dari 10 outer fold. Pada split diagnostik M7, model memperoleh PR-AUC `0,6552` dan ROC-AUC `0,8480`. Fitur `Contract`, `tenure`, dan `InternetService` paling sensitif terhadap perubahan pada interpretasi model.

Model layak digunakan sebagai objek studi dan pemeringkatan risiko pada dataset ini, tetapi belum layak menjadi sistem keputusan retensi tanpa validasi temporal, penetapan threshold berbasis biaya, dan pengujian pada data baru.

---

## Lisensi dan Referensi

Silakan merujuk pada [`docs/references.md`](docs/references.md) dan [`reproducibility/`](reproducibility/) untuk daftar referensi serta konfigurasi eksperimen.
