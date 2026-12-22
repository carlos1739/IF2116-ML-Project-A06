"""Fungsi untuk membaca dan membersihkan dataset Telco."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pandas as pd


def load_raw_telco_data(archive_path: str | Path) -> pd.DataFrame:
    """Baca satu file CSV di dalam arsip ZIP dataset."""
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {archive_path}")

    with ZipFile(archive_path) as archive:
        csv_members = [
            name for name in archive.namelist() if name.lower().endswith(".csv")
        ]
        if len(csv_members) != 1:
            raise ValueError(
                f"Arsip {archive_path} harus berisi satu CSV; ditemukan: {csv_members}"
            )
        with archive.open(csv_members[0]) as csv_file:
            return pd.read_csv(csv_file)


def clean_telco_data(data: pd.DataFrame) -> pd.DataFrame:
    """Terapkan pembersihan yang dipakai pada model M6 dan evaluasi M7."""
    required = {"Churn", "TotalCharges"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    cleaned = data.copy()
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip(), errors="coerce"
    ).fillna(0)

    for column in cleaned.select_dtypes(exclude="number").columns:
        cleaned[column] = cleaned[column].astype("string").str.strip()

    cleaned = cleaned.drop(columns=["customerID"], errors="ignore")
    cleaned["MultipleLines"] = cleaned["MultipleLines"].replace(
        "No phone service", "No"
    )
    service_columns = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    for column in service_columns:
        cleaned[column] = cleaned[column].replace("No internet service", "No")

    if "SeniorCitizen" in cleaned:
        cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype("object")
    if not cleaned["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Label Churn hanya boleh berisi 'Yes' atau 'No'.")
    return cleaned
