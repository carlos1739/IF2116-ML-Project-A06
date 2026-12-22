"""Rekayasa fitur yang dipakai dalam eksperimen churn."""

from __future__ import annotations

import pandas as pd

SERVICE_COLUMNS = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


def add_total_services(data: pd.DataFrame) -> pd.DataFrame:
    """Hitung jumlah layanan yang digunakan, tanpa memakai label churn."""
    missing = sorted(set(SERVICE_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Kolom layanan berikut tidak ditemukan: {missing}")
    featured = data.copy()
    featured["TotalServices"] = featured[list(SERVICE_COLUMNS)].eq("Yes").sum(axis=1)
    return featured


def add_tenure_group(data: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan kelompok tenure untuk analisis kesalahan M5 dan M7."""
    if "tenure" not in data:
        raise ValueError("Kolom 'tenure' tidak ditemukan.")
    featured = data.copy()
    featured["TenureGroup"] = pd.cut(
        featured["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12 bulan", "13-24 bulan", "25-48 bulan", "49-72 bulan"],
    )
    return featured
