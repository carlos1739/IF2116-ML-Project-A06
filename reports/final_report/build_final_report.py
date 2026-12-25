"""Buat laporan A06 dari artefak eksperimen yang tersimpan di repository."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as PdfImage
from reportlab.platypus import PageBreak, Paragraph as PdfParagraph, SimpleDocTemplate
from reportlab.platypus import Spacer, Table as PdfTable, TableStyle
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import load_raw_telco_data

REPORT_DIR = ROOT / "reports" / "final_report"
FIGURE_DIR = ROOT / "results" / "figures"
DATA_PATH = ROOT / "data" / "raw" / "Churn_Customer_telco.zip"


def generate_figures() -> dict[str, Path]:
    """Buat grafik laporan dari dataset dan hasil eksperimen."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    data = load_raw_telco_data(DATA_PATH)
    data["ChurnFlag"] = data["Churn"].map({"No": 0, "Yes": 1})

    figure, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    counts = data["Churn"].value_counts().reindex(["No", "Yes"])
    axes[0].bar(["Tidak churn", "Churn"], counts.values, color=["#477A9E", "#D47757"])
    axes[0].set_ylabel("Jumlah pelanggan")
    axes[0].set_title("Distribusi label")
    for index, value in enumerate(counts.values):
        axes[0].text(index, value + 60, f"{value:,}", ha="center", fontsize=9)
    contract_rates = (
        data.groupby("Contract", sort=False)["ChurnFlag"].mean().sort_values(ascending=False)
    )
    axes[1].bar(contract_rates.index, contract_rates.values, color="#477A9E")
    axes[1].set_ylabel("Proporsi churn")
    axes[1].set_ylim(0, 0.55)
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].set_title("Proporsi churn menurut kontrak")
    figure.tight_layout()
    eda_path = FIGURE_DIR / "final_eda.png"
    figure.savefig(eda_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    comparison = pd.read_csv(ROOT / "results" / "tables" / "m6" / "perbandingan_model_milestone6.csv")
    figure, axis = plt.subplots(figsize=(7, 3.4))
    axis.bar(
        comparison["Model"],
        comparison["PR-AUC mean"],
        yerr=comparison["PR-AUC std"],
        capsize=5,
        color=["#8998A5", "#D47757", "#477A9E"],
    )
    axis.set_ylabel("PR-AUC outer CV (mean ± SD)")
    axis.set_ylim(0.60, 0.70)
    axis.tick_params(axis="x", rotation=8)
    axis.set_title("Perbandingan model final M6")
    figure.tight_layout()
    comparison_path = FIGURE_DIR / "final_model_comparison.png"
    figure.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    diagnostic = pd.read_csv(ROOT / "results" / "evaluation" / "m7" / "m7_final_evaluation.csv").iloc[0]
    matrix = np.array([[diagnostic["TN"], diagnostic["FP"]], [diagnostic["FN"], diagnostic["TP"]]])
    figure, axis = plt.subplots(figsize=(5.5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["Tidak churn", "Churn"])
    axis.set_yticks([0, 1], labels=["Tidak churn", "Churn"])
    axis.set_xlabel("Prediksi")
    axis.set_ylabel("Aktual")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{int(matrix[row, column]):,}", ha="center", va="center")
    figure.colorbar(image, ax=axis, label="Jumlah pelanggan")
    figure.tight_layout()
    confusion_path = FIGURE_DIR / "final_confusion_matrix.png"
    figure.savefig(confusion_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    importance = pd.read_csv(ROOT / "results" / "tables" / "m7" / "m7_permutation_importance.csv")
    importance = importance.head(10).sort_values("penurunan_PR_AUC_mean")
    figure, axis = plt.subplots(figsize=(7, 4.2))
    axis.barh(
        importance["fitur"],
        importance["penurunan_PR_AUC_mean"],
        xerr=importance["penurunan_PR_AUC_std"],
        color="#477A9E",
        capsize=3,
    )
    axis.axvline(0, color="grey", linewidth=0.8)
    axis.set_xlabel("Penurunan PR-AUC setelah fitur diacak")
    axis.set_title("Permutation importance pada split diagnostik M7")
    figure.tight_layout()
    importance_path = FIGURE_DIR / "final_permutation_importance.png"
    figure.savefig(importance_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    return {
        "eda": eda_path,
        "comparison": comparison_path,
        "confusion": confusion_path,
        "importance": importance_path,
    }


def shade_cell(cell, color: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color)
    properties.append(shading)


def add_table(document, caption: str, headers: list[str], rows: list[list[object]]) -> None:
    caption_paragraph = document.add_paragraph()
    caption_paragraph.paragraph_format.space_before = Pt(5)
    caption_paragraph.paragraph_format.space_after = Pt(3)
    run = caption_paragraph.add_run(caption)
    run.bold = True
    run.font.size = Pt(9)
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for index, header in enumerate(headers):
        cell = table.rows[0].cells[index]
        cell.text = str(header)
        shade_cell(cell, "DCE6F1")
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = str(value)
    for row_index, row in enumerate(table.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.name = "Arial"
                    run.font.size = Pt(8)
                    if row_index == 0:
                        run.bold = True
    document.add_paragraph()


def add_figure(document, path: Path, caption: str, explanation: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Inches(6.35))
    caption_paragraph = document.add_paragraph()
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption_paragraph.paragraph_format.space_after = Pt(2)
    run = caption_paragraph.add_run(caption)
    run.bold = True
    run.font.size = Pt(8.5)
    explanation_paragraph = document.add_paragraph(explanation)
    explanation_paragraph.paragraph_format.space_after = Pt(4)


def add_bullet(document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.add_run(text)


def add_page_title(document, title: str) -> None:
    heading = document.add_heading(title, level=1)
    heading.paragraph_format.space_after = Pt(7)


def set_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instruction)
    run._r.append(end)


def build_document(figures: dict[str, Path]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    document = Document()
    section = document.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.62)
    section.bottom_margin = Inches(0.62)
    section.left_margin = Inches(0.72)
    section.right_margin = Inches(0.72)
    section.header_distance = Inches(0.3)
    section.footer_distance = Inches(0.3)

    normal = document.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(9.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.04
    for style_name, size, color in [
        ("Title", 25, "234A67"),
        ("Heading 1", 17, "234A67"),
        ("Heading 2", 12, "315A7D"),
    ]:
        style = document.styles[style_name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)

    header = section.header.paragraphs[0]
    header.text = "PROJECT A06 | ANALISIS CHURN TELCO"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in header.runs:
        run.font.name = "Arial"
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor(90, 100, 110)
    set_page_number(section.footer.paragraphs[0])

    # Page 1: project identity and executive summary.
    title = document.add_paragraph()
    title.paragraph_format.space_before = Pt(82)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("LAPORAN PRESENTASI FINAL")
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor.from_string("315A7D")
    identity_heading = document.add_paragraph()
    identity_heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    identity_heading.paragraph_format.space_before = Pt(18)
    identity_run = identity_heading.add_run("1. PROJECT IDENTITY")
    identity_run.bold = True
    identity_run.font.size = Pt(12)
    identity_run.font.color.rgb = RGBColor.from_string("315A7D")
    project_title = document.add_paragraph()
    project_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    project_title.paragraph_format.space_before = Pt(15)
    run = project_title.add_run("Analisis dan Prediksi Churn\nPelanggan Telekomunikasi")
    run.bold = True
    run.font.size = Pt(24)
    run.font.color.rgb = RGBColor.from_string("234A67")
    identity = document.add_paragraph()
    identity.alignment = WD_ALIGN_PARAGRAPH.CENTER
    identity.paragraph_format.space_before = Pt(25)
    identity.add_run(
        "Project ID: A06\nKelas: IF-A | Kelompok: Telco\n"
        "Dataset: Telco Customer Churn\n\n"
        "CARLOS LEONARDO J. DONGORAN (231111859)\n"
        "YOHANES CORNELIUS WILLFREDI SIMANJUNTAK (231111676)\n"
        "Radhit Maulana (231110680)\n\n"
        "Repository: https://github.com/carlos1739/IF2116-ML-Project-A06"
    )
    summary = document.add_paragraph()
    summary.paragraph_format.space_before = Pt(28)
    summary.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    summary.add_run(
        "Ringkasan. Proyek membandingkan model untuk memeringkat risiko churn pada "
        "7.043 pelanggan. HistGradientBoosting dipilih oleh aturan inner-CV M6 pada "
        "6 dari 10 outer fold dan memperoleh PR-AUC outer CV 0,6628 ± 0,0204. "
        "Evaluasi M7 adalah diagnostik retrospektif, bukan holdout independen. "
        "Temuan dan model tidak dimaksudkan untuk keputusan operasional tanpa "
        "validasi temporal dan kebijakan bisnis."
    )
    document.add_page_break()

    # Page 2: problem formulation.
    add_page_title(document, "2. Problem Formulation")
    document.add_paragraph(
        "Churn pelanggan dapat berdampak pada keberlanjutan hubungan pelanggan dan "
        "pendapatan penyedia layanan. Proyek ini mempelajari apakah atribut demografi, "
        "layanan, kontrak, pembayaran, dan biaya yang tersedia pada satu snapshot dapat "
        "digunakan untuk memeringkat pelanggan menurut label churn historis."
    )
    document.add_heading("Pertanyaan proyek", level=2)
    add_bullet(document, "Seberapa baik model memeringkat pelanggan berlabel churn dibanding pelanggan tidak churn?")
    add_bullet(document, "Bagaimana baseline dan kandidat dibandingkan di bawah rancangan evaluasi yang konsisten?")
    add_bullet(document, "Fitur apa yang paling berkaitan dengan prediksi model final menurut permutation importance?")
    document.add_heading("Tujuan", level=2)
    add_bullet(document, "Memahami distribusi target dan pola eksploratif pada data.")
    add_bullet(document, "Membangun preprocessing pipeline, membandingkan kandidat, dan menala model.")
    add_bullet(document, "Menjelaskan kinerja, kesalahan, interpretasi, keterbatasan, dan cara reproduksi.")
    document.add_heading("Batas klaim", level=2)
    document.add_paragraph(
        "Dataset tidak menyediakan urutan waktu atau horizon prediksi. Karena itu, "
        "hasil tidak menunjukkan kapan pelanggan akan churn, tidak membuktikan bahwa "
        "fitur menyebabkan churn, dan tidak mengukur dampak intervensi retensi. "
        "Pertanyaan biaya false positive/false negative dan kapasitas tindak lanjut "
        "belum dijawab oleh data yang tersedia."
    )
    document.add_paragraph(
        "Alur M1-M7: EDA dan baseline; penambahan kandidat model; eksperimen fitur; "
        "pengembangan HGB; diagnostik kesalahan; tuning dan seleksi nested CV; lalu "
        "interpretasi, robustness, dan finalisasi reproduksibilitas."
    )
    document.add_page_break()

    # Page 3: dataset and EDA.
    add_page_title(document, "3. Dataset and Data Understanding")
    add_table(
        document,
        "Tabel 1. Profil dataset yang digunakan",
        ["Karakteristik", "Nilai"],
        [
            ["Observasi pelanggan", "7.043"],
            ["Churn / tidak churn", "1.869 (26,54%) / 5.174 (73,46%)"],
            ["Kolom sumber", "21 termasuk customerID dan target"],
            ["Fitur model M6", "20 setelah customerID dihapus dan TotalServices ditambahkan"],
            ["Sumber", "Telco Customer Churn, Kaggle; arsip ZIP di repository"],
        ],
    )
    document.add_paragraph(
        "Dataset berisi snapshot demografi, layanan, kontrak, pembayaran, masa "
        "berlangganan, biaya, dan label Churn. Karena kelas churn minoritas, akurasi "
        "saja dapat menyamarkan banyaknya pelanggan churn yang tidak terdeteksi."
    )
    add_figure(
        document,
        figures["eda"],
        "Gambar 1. Distribusi churn dan proporsi churn menurut jenis kontrak.",
        "Grafik dihitung dari arsip dataset yang sama dengan eksperimen. Perbedaan "
        "antar kategori adalah deskriptif, bukan bukti sebab-akibat.",
    )
    document.add_paragraph(
        "Pada EDA M1, Contract, InternetService, dan PaymentMethod termasuk kategori "
        "dengan asosiasi kategorikal relatif kuat terhadap target. Sebagai contoh, "
        "tingkat churn pada snapshot ini sekitar 42,7% untuk month-to-month, 11,3% "
        "untuk kontrak satu tahun, dan 2,8% untuk dua tahun. Nilai ini tidak boleh "
        "ditafsirkan sebagai efek kausal."
    )
    document.add_page_break()

    # Page 4: preprocessing and features.
    add_page_title(document, "4. Preprocessing and Feature Engineering")
    add_table(
        document,
        "Tabel 2. Persiapan data dan fitur",
        ["Tahap", "Perlakuan"],
        [
            ["Identifier", "customerID dikeluarkan dari prediktor."],
            ["TotalCharges", "Dikonversi ke numerik; 11 nilai kosong hasil konversi diisi 0."],
            ["Kategori layanan", "No phone service / No internet service diseragamkan menjadi No."],
            ["Target", "Churn dipetakan menjadi Yes=1 dan No=0."],
            ["TotalServices", "Jumlah delapan indikator layanan bernilai Yes; tidak memakai target."],
            ["TenureGroup", "Hanya untuk diagnostik; dikecualikan dari M6/M7 karena batas grup dipilih setelah melihat label."],
        ],
    )
    document.add_paragraph(
        "StandardScaler untuk fitur numerik dan OneHotEncoder(handle_unknown='ignore') "
        "untuk fitur kategorikal ditempatkan dalam ColumnTransformer/Pipeline. "
        "Pada setiap fold, preprocessing dipelajari hanya dari bagian training. "
        "Langkah ini mengurangi risiko leakage dari scaler dan encoder, tetapi tidak "
        "menghapus keterbatasan keputusan fitur yang sudah dibuat setelah EDA."
    )
    document.add_paragraph(
        "Model M6 menggunakan 20 prediktor: empat numerik dan enam belas kategorikal "
        "setelah SeniorCitizen diperlakukan sebagai kategori. Nilai TotalServices "
        "direkayasa per pelanggan; TenureGroup tidak digunakan oleh classifier final."
    )
    document.add_page_break()

    # Page 5: experimental design.
    add_page_title(document, "5. Experimental Design")
    add_table(
        document,
        "Tabel 3. Rancangan evaluasi final M6",
        ["Komponen", "Rancangan"],
        [
            ["Baseline", "Logistic Regression; parameter baseline tetap."],
            ["Kandidat", "Random Forest dan HistGradientBoosting."],
            ["Outer CV", "RepeatedStratifiedKFold: 5 fold × 2 pengulangan (10 evaluasi)."],
            ["Inner CV", "StratifiedKFold 3 fold; tuning dan pemilihan kandidat."],
            ["Metrik utama", "PR-AUC / average_precision."],
            ["Metrik tambahan", "ROC-AUC, precision, recall, F1, waktu refit."],
            ["Random state", "42 untuk pembagian dan komponen acak yang dicatat."],
        ],
    )
    document.add_paragraph(
        "Outer test fold hanya digunakan untuk mengukur hasil pemilihan yang dilakukan "
        "inner CV. PR-AUC dipilih karena churn berjumlah sekitar 26,5%; metrik ini "
        "menggambarkan ranking precision-recall pada berbagai threshold. Metrik "
        "berbasis label pada threshold 0,5 hanya bersifat deskriptif."
    )
    document.add_paragraph(
        "M1-M5 memiliki protokol/fitur yang berubah dan berfungsi sebagai riwayat "
        "pengembangan, bukan perbandingan langsung dengan M6. Dataset yang sama "
        "telah ditinjau pada milestone sebelumnya, sehingga outer CV mengukur "
        "prosedur M6 tetapi tidak menyediakan validasi temporal independen."
    )
    document.add_page_break()

    # Page 6: model development and tuning.
    add_page_title(document, "6. Model Development and Tuning")
    add_table(
        document,
        "Tabel 4. Ruang pencarian hyperparameter M6",
        ["Model", "Parameter yang diuji", "Jumlah kombinasi"],
        [
            ["Logistic Regression", "Baseline tidak dituning", "1"],
            ["Random Forest", "n_estimators 150/300; max_depth 8/tanpa batas; min_samples_leaf 5/10", "8"],
            ["HistGradientBoosting", "max_iter 100/150; max_leaf_nodes 7/15; learning_rate 0,05/0,1", "8"],
        ],
    )
    document.add_paragraph(
        "Grid Search dipakai karena masing-masing ruang pencarian hanya berisi delapan "
        "kombinasi. Untuk setiap outer split, kombinasi tuning dibandingkan pada "
        "inner CV dengan PR-AUC. Parameter HGB yang dihasilkan pada refit seluruh "
        "data pengembangan adalah max_iter=150, max_leaf_nodes=7, learning_rate=0,05; "
        "min_samples_leaf=30 dan l2_regularization=1,0 dipertahankan."
    )
    document.add_paragraph(
        "Random Forest memakai class_weight='balanced_subsample'; HGB tidak memakai "
        "bobot kelas eksplisit. Perbedaan ini perlu dipertimbangkan ketika membaca "
        "precision/recall pada threshold tetap. Tidak ada tuning threshold berbasis "
        "biaya bisnis karena biaya dan kapasitas intervensi belum tersedia."
    )
    document.add_page_break()

    # Page 7: comparison and selection.
    add_page_title(document, "7. Model Comparison and Selection")
    comparison = pd.read_csv(ROOT / "results" / "tables" / "m6" / "perbandingan_model_milestone6.csv")
    rows = []
    for _, model in comparison.iterrows():
        rows.append(
            [
                model["Model"],
                f'{model["PR-AUC mean"]:.4f} ± {model["PR-AUC std"]:.4f}',
                f'{model["ROC-AUC mean"]:.4f}',
                f'{model["Recall mean"]:.4f}',
            ]
        )
    add_table(
        document,
        "Tabel 5. Hasil outer CV M6 (10 fold berulang)",
        ["Model", "PR-AUC mean ± SD", "ROC-AUC mean", "Recall @ 0,5"],
        rows,
    )
    add_figure(
        document,
        figures["comparison"],
        "Gambar 2. Perbandingan PR-AUC outer CV dengan simpangan baku antar-fold.",
        "HGB dipilih pada 6 dari 10 outer fold dan RF pada 4 fold. Selisih PR-AUC "
        "keduanya kecil; simpangan baku deskriptif, bukan interval kepercayaan "
        "independen atau bukti keunggulan statistik.",
    )
    document.add_paragraph(
        "HGB menjadi model final sesuai aturan frekuensi pemilihan inner CV M6. "
        "Random Forest memiliki recall lebih tinggi pada threshold 0,5, sementara "
        "HGB memiliki PR-AUC rata-rata tertinggi dan waktu refit lebih rendah pada "
        "run ini. Model terbaik untuk operasi belum dapat diputuskan tanpa biaya "
        "kesalahan dan kapasitas retensi."
    )
    document.add_page_break()

    # Page 8: final evaluation.
    add_page_title(document, "8. Final Model Evaluation")
    diagnostic = pd.read_csv(ROOT / "results" / "evaluation" / "m7" / "m7_final_evaluation.csv").iloc[0]
    add_table(
        document,
        "Tabel 6. Evaluasi diagnostik M7 pada threshold deskriptif 0,5",
        ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
        [[
            f'{diagnostic["Accuracy"]:.4f}',
            f'{diagnostic["Precision"]:.4f}',
            f'{diagnostic["Recall"]:.4f}',
            f'{diagnostic["F1"]:.4f}',
            f'{diagnostic["ROC-AUC"]:.4f}',
            f'{diagnostic["PR-AUC"]:.4f}',
        ]],
    )
    add_figure(
        document,
        figures["confusion"],
        "Gambar 3. Confusion matrix pada split diagnostik M7 (75/25, seed 42).",
        f'Terdapat {int(diagnostic["TN"]):,} TN, {int(diagnostic["FP"]):,} FP, '
        f'{int(diagnostic["FN"]):,} FN, dan {int(diagnostic["TP"]):,} TP. '
        "Split ini retrospektif karena data telah digunakan pada milestone sebelumnya.",
    )
    document.add_paragraph(
        "Estimasi pemilihan model yang utama tetap outer CV M6. M7 memakai model "
        "dengan konfigurasi terpilih yang dilatih pada 5.282 baris dan dinilai pada "
        "1.761 baris di split diagnostik. M7 bukan holdout independen dan tidak "
        "boleh menggantikan estimasi M6 atau disebut validasi pada data baru."
    )
    document.add_page_break()

    # Page 9: interpretation.
    add_page_title(document, "9. Model Interpretation")
    importance = pd.read_csv(ROOT / "results" / "tables" / "m7" / "m7_permutation_importance.csv")
    top_three = importance.head(3)
    add_table(
        document,
        "Tabel 7. Tiga permutation importance tertinggi pada split M7",
        ["Fitur", "Penurunan PR-AUC mean", "SD pengacakan"],
        [
            [
                row["fitur"],
                f'{row["penurunan_PR_AUC_mean"]:.4f}',
                f'{row["penurunan_PR_AUC_std"]:.4f}',
            ]
            for _, row in top_three.iterrows()
        ],
    )
    add_figure(
        document,
        figures["importance"],
        "Gambar 4. Permutation importance pada split diagnostik M7.",
        "Fitur diacak satu per satu sebanyak 10 kali dan dampaknya diukur pada PR-AUC. "
        "Penurunan lebih besar berarti model pada split tersebut lebih bergantung "
        "pada informasi fitur itu.",
    )
    document.add_paragraph(
        "Contract, tenure, dan InternetService memiliki penurunan rata-rata tertinggi. "
        "Permutation importance bergantung pada model, metrik, dan sampel. Korelasi "
        "antarfitur dapat membuat kontribusi dibagi atau tersamarkan; hasil ini "
        "bukan bukti kausal dan bukan dasar tunggal untuk kebijakan pelanggan."
    )
    document.add_page_break()

    # Page 10: error and limitations.
    add_page_title(document, "10. Error and Limitation Analysis")
    segments = pd.read_csv(ROOT / "results" / "error_analysis" / "m7" / "m7_segment_metrics.csv")
    key_segments = segments[
        segments["fitur_segment"].eq("Contract")
        | segments["fitur_segment"].eq("InternetService")
    ]
    segment_rows = [
        [
            row["fitur_segment"],
            row["segmen"],
            int(row["pelanggan"]),
            int(row["churn_aktual"]),
            int(row["false_negative"]),
            f'{row["false_negative_rate"]:.1%}',
        ]
        for _, row in key_segments.iterrows()
    ]
    add_table(
        document,
        "Tabel 8. False negative menurut segmen pada split M7",
        ["Dimensi", "Segmen", "N", "Churn aktual", "FN", "FNR"],
        segment_rows,
    )
    document.add_paragraph(
        "Pada threshold 0,5, total FN (231) lebih banyak daripada FP (121). FNR 100% "
        "untuk kontrak satu tahun, dua tahun, dan kategori tanpa internet harus dibaca "
        "bersama jumlah churn aktual yang kecil, terutama 10 pada kontrak dua tahun. "
        "Ini adalah sinyal pemeriksaan, bukan bukti bias atau sebab model gagal."
    )
    document.add_heading("Keterbatasan", level=2)
    add_bullet(document, "Data satu snapshot; belum ada validasi temporal atau horizon prediksi.")
    add_bullet(document, "Dataset dan keputusan analisis telah digunakan pada milestone sebelumnya.")
    add_bullet(document, "Selisih PR-AUC HGB dan RF kecil; repeated folds saling berkaitan.")
    add_bullet(document, "Biaya FP/FN, threshold operasional, dan kapasitas retensi belum ditetapkan.")
    add_bullet(document, "Perturbasi Gaussian adalah simulasi, bukan bukti ketahanan terhadap drift nyata.")
    document.add_page_break()

    # Page 11: reproducibility.
    add_page_title(document, "11. Reproducibility")
    document.add_paragraph(
        "Repository: https://github.com/carlos1739/IF2116-ML-Project-A06. Arsip dataset "
        "dicatat dengan SHA-256 "
        "82ff113a9c3e57e7293f4712bd4e95b01dc7d08deb4ec05faef8d1e42e83ea9d. "
        "Versi rujukan: Python 3.11.9, NumPy 2.4.6, pandas 3.0.6, scikit-learn "
        "1.9.1, SciPy 1.15.2, Matplotlib 3.11.2, JupyterLab 4.4.1."
    )
    add_table(
        document,
        "Tabel 9. Ringkasan artefak reproduksibilitas",
        ["Artefak", "Fungsi"],
        [
            ["requirements.txt", "Versi dependency proyek yang dikunci."],
            ["notebooks/01-09", "Sumber eksperimen per tahap."],
            ["results/", "CSV, JSON, dan gambar dikelompokkan berdasarkan jenis."],
            ["models/model_config.json", "Konfigurasi HGB final yang dipilih M6."],
            ["src/models.py", "Pipeline dan perintah refit model final."],
            ["reproducibility/run_instructions.md", "Instruksi notebook, refit, dan ekspor laporan."],
        ],
    )
    document.add_paragraph("Perintah setup dan menjalankan ulang:")
    code = document.add_paragraph()
    code.paragraph_format.left_indent = Inches(0.2)
    code_run = code.add_run(
        "py -3.11 -m venv .venv\n"
        ".\\.venv\\Scripts\\Activate.ps1\n"
        "python -m pip install -r requirements.txt\n"
        "python -m src.models"
    )
    code_run.font.name = "Consolas"
    code_run.font.size = Pt(8.5)
    document.add_paragraph(
        "Pipeline yang di-refit pada seluruh data bukan evaluasi. Untuk angka model, "
        "gunakan outer CV M6; evaluasi M7 tetap diagnostik retrospektif."
    )
    document.add_page_break()

    # Page 12: conclusion.
    add_page_title(document, "12. Conclusion")
    document.add_paragraph(
        "Pada dataset Telco Customer Churn ini, HistGradientBoosting terpilih menurut "
        "aturan inner-CV M6 pada 6 dari 10 outer fold dan memperoleh PR-AUC outer-CV "
        "0,6628 ± 0,0204. Random Forest memperoleh 0,6614 ± 0,0222, sehingga "
        "perbedaan keduanya kecil dan tidak membuktikan keunggulan statistik."
    )
    document.add_paragraph(
        "Pada split diagnostik retrospektif M7, PR-AUC sebesar 0,6552; threshold "
        "deskriptif 0,5 menghasilkan 231 false negative dan 121 false positive. "
        "Contract, tenure, dan InternetService memberi penurunan PR-AUC terbesar "
        "ketika diacak. Temuan itu menerangkan sensitivitas prediksi model pada split "
        "tersebut, bukan hubungan sebab-akibat."
    )
    document.add_heading("Jawaban terhadap pertanyaan proyek", level=2)
    add_bullet(document, "Model mampu memberi ranking di atas baseline prevalensi pada eksperimen yang dilaporkan, tetapi generalisasi independen belum dibuktikan.")
    add_bullet(document, "HGB dipilih oleh aturan seleksi M6; selisih dengan RF kecil dan keputusan operasi membutuhkan biaya kesalahan.")
    add_bullet(document, "Permutation importance menempatkan Contract, tenure, dan InternetService sebagai fitur paling sensitif pada split M7.")
    document.add_heading("Langkah berikut", level=2)
    add_bullet(document, "Kunci evaluasi temporal pada periode baru sebelum melakukan pemilihan ulang.")
    add_bullet(document, "Tentukan biaya FP/FN dan kapasitas retensi sebelum menetapkan threshold atau top-k.")
    add_bullet(document, "Audit performa segmen dengan jumlah kasus memadai dan validasi independen.")
    document.add_page_break()

    # Page 13: references.
    add_page_title(document, "13. References")
    references = [
        "IBM/Kaggle. Telco Customer Churn dataset. https://www.kaggle.com/datasets/blastchar/telco-customer-churn",
        "scikit-learn. Pipeline and composite estimators. https://scikit-learn.org/stable/modules/compose.html",
        "scikit-learn. Cross-validation. https://scikit-learn.org/stable/modules/cross_validation.html",
        "scikit-learn. Permutation feature importance. https://scikit-learn.org/stable/modules/permutation_importance.html",
        "Project A06. Repository, notebooks, and experiment artifacts. https://github.com/carlos1739/IF2116-ML-Project-A06",
    ]
    for reference in references:
        paragraph = document.add_paragraph(style="List Number")
        paragraph.paragraph_format.space_after = Pt(8)
        paragraph.add_run(reference)
    document.add_paragraph(
        "Seluruh angka eksperimen dalam laporan bersumber dari notebook dan artefak "
        "CSV/JSON pada repository. Dataset dan hasil tidak menggantikan validasi "
        "independen untuk penggunaan operasional."
    )

    output_path = REPORT_DIR / "Final_Project_Report_A06.docx"
    document.save(output_path)
    return output_path


def register_pdf_fonts() -> tuple[str, str]:
    """Register a Unicode font available on Windows or common Linux runners."""
    font_pairs = [
        (Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")),
        (
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ),
        (
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
        ),
    ]
    for regular, bold in font_pairs:
        if regular.is_file() and bold.is_file():
            pdfmetrics.registerFont(TTFont("ProjectSans", str(regular)))
            pdfmetrics.registerFont(TTFont("ProjectSans-Bold", str(bold)))
            pdfmetrics.registerFontFamily(
                "ProjectSans",
                normal="ProjectSans",
                bold="ProjectSans-Bold",
                italic="ProjectSans",
                boldItalic="ProjectSans-Bold",
            )
            return "ProjectSans", "ProjectSans-Bold"
    raise FileNotFoundError("A Unicode TrueType font is required to build the PDF.")


def _paragraph_markup(paragraph: DocxParagraph, base_font: str) -> tuple[str, ParagraphStyle]:
    chunks = []
    run_sizes = []
    for run in paragraph.runs:
        if not run.text:
            continue
        text = escape(run.text).replace("\n", "<br/>")
        run_font = base_font
        if run.font.name == "Consolas":
            run_font = "Courier"
        size = run.font.size.pt if run.font.size else None
        if size:
            run_sizes.append(size)
            text = f'<font size="{size:.1f}">{text}</font>'
        if run.bold:
            text = f"<b>{text}</b>"
        if run.italic:
            text = f"<i>{text}</i>"
        if run_font != base_font:
            text = f'<font name="{run_font}">{text}</font>'
        chunks.append(text)

    style_name = paragraph.style.name if paragraph.style else "Normal"
    font_size = max(run_sizes, default=9.5)
    alignment = {
        WD_ALIGN_PARAGRAPH.CENTER: TA_CENTER,
        WD_ALIGN_PARAGRAPH.RIGHT: TA_RIGHT,
        WD_ALIGN_PARAGRAPH.JUSTIFY: TA_JUSTIFY,
    }.get(paragraph.alignment, TA_LEFT)
    if style_name == "Title":
        font_size = max(font_size, 25)
        font_name = "ProjectSans-Bold"
        color = colors.HexColor("#234A67")
        space_after = 10
    elif style_name.startswith("Heading 1"):
        font_size = max(font_size, 17)
        font_name = "ProjectSans-Bold"
        color = colors.HexColor("#234A67")
        space_before, space_after = 5, 7
    elif style_name.startswith("Heading 2"):
        font_size = max(font_size, 12)
        font_name = "ProjectSans-Bold"
        color = colors.HexColor("#315A7D")
        space_before, space_after = 5, 4
    else:
        font_name = base_font
        color = colors.black
        space_after = 4
    if style_name.startswith("List "):
        chunks.insert(0, "&bull; ")
    leading = max(font_size * 1.18, 10)
    style = ParagraphStyle(
        "ProjectParagraph",
        fontName=font_name,
        fontSize=font_size,
        leading=leading,
        alignment=alignment,
        textColor=color,
        spaceAfter=space_after,
        spaceBefore=locals().get("space_before", 0),
        allowWidows=0,
        allowOrphans=0,
    )
    return "".join(chunks), style


def build_pdf_from_docx(docx_path: Path, pdf_path: Path) -> int:
    """Ekspor DOCX ke PDF dan pertahankan pemisah halaman laporan."""
    regular_font, bold_font = register_pdf_fonts()
    word_document = Document(docx_path)
    body = word_document.element.body
    story = []
    page_counter = {"pages": 0}

    for block in body.iterchildren():
        if block.tag == qn("w:p"):
            paragraph = DocxParagraph(block, word_document)
            page_breaks = block.xpath(".//w:br[@w:type='page']")
            if page_breaks:
                story.append(PageBreak())
                continue
            image_ids = [
                blip.get(qn("r:embed")) for blip in block.xpath(".//a:blip")
            ]
            if image_ids:
                for relationship_id in image_ids:
                    image_part = word_document.part.related_parts[relationship_id]
                    image = PdfImage(BytesIO(image_part.blob), width=6.35 * inch)
                    image._restrictSize(6.35 * inch, 4.7 * inch)
                    story.append(image)
                continue
            markup, style = _paragraph_markup(paragraph, regular_font)
            if markup.strip():
                story.append(PdfParagraph(markup, style))
            continue

        if block.tag == qn("w:tbl"):
            table = DocxTable(block, word_document)
            rows = []
            for row in table.rows:
                cells = []
                for cell in row.cells:
                    cell_text = "<br/>".join(
                        escape(p.text).replace("\n", "<br/>")
                        for p in cell.paragraphs
                    )
                    cells.append(
                        PdfParagraph(
                            cell_text,
                            ParagraphStyle(
                                "ProjectCell",
                                fontName=regular_font,
                                fontSize=7.2,
                                leading=8.5,
                                textColor=colors.black,
                            ),
                        )
                    )
                rows.append(cells)
            if rows:
                column_count = len(rows[0])
                available_width = A4[0] - 1.44 * inch
                pdf_table = PdfTable(
                    rows,
                    colWidths=[available_width / column_count] * column_count,
                    repeatRows=1,
                    hAlign="LEFT",
                )
                pdf_table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#234A67")),
                            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#8998A5")),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 4),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                            ("TOPPADDING", (0, 0), (-1, -1), 3),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                        ]
                    )
                )
                story.extend([pdf_table, Spacer(1, 4)])

    def draw_page(canvas, document_template):
        page_counter["pages"] = canvas.getPageNumber()
        canvas.saveState()
        canvas.setFont(regular_font, 7.5)
        canvas.setFillColor(colors.HexColor("#5A646E"))
        canvas.drawRightString(
            A4[0] - 0.72 * inch,
            A4[1] - 0.35 * inch,
            "PROJECT A06 | ANALISIS CHURN TELCO",
        )
        canvas.drawCentredString(A4[0] / 2, 0.32 * inch, str(canvas.getPageNumber()))
        canvas.restoreState()

    pdf_document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=0.72 * inch,
        leftMargin=0.72 * inch,
        topMargin=0.62 * inch,
        bottomMargin=0.62 * inch,
        title="Laporan Presentasi Final Project A06",
        author="Kelompok Telco",
    )
    pdf_document.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    page_count = page_counter["pages"]
    if not 10 <= page_count <= 15:
        raise ValueError(
            f"Final report has {page_count} pages; the requirement is 10-15 pages."
        )
    return page_count


def main() -> None:
    required = [
        ROOT / "results" / "tables" / "m6" / "perbandingan_model_milestone6.csv",
        ROOT / "results" / "evaluation" / "m7" / "m7_final_evaluation.csv",
        ROOT / "results" / "tables" / "m7" / "m7_permutation_importance.csv",
        ROOT / "results" / "error_analysis" / "m7" / "m7_segment_metrics.csv",
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required report artifacts are missing: {missing}")
    figures = generate_figures()
    report_path = build_document(figures)
    pdf_path = REPORT_DIR / "Final_Project_Report_A06.pdf"
    page_count = build_pdf_from_docx(report_path, pdf_path)
    print(f"Built editable report: {report_path}")
    print(f"Built final PDF: {pdf_path} ({page_count} pages).")


if __name__ == "__main__":
    main()
