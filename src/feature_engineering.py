"""Rekayasa fitur yang dipakai dalam eksperimen churn."""

from __future__ import annotations

from typing import NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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


class M1FeatureSplit(NamedTuple):
    model_data: pd.DataFrame
    encoded_features: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    numerical_columns: list[str]
    scaler: StandardScaler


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


def prepare_m1_feature_split(data: pd.DataFrame) -> M1FeatureSplit:
    """Build the shared M1 feature matrix and stratified, scaled train/test split."""
    service_columns = list(SERVICE_COLUMNS)
    required = {
        "Churn",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "gender",
        *service_columns,
    }
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Kolom wajib untuk preprocessing M1 tidak ditemukan: {missing}")

    def categorize_tenure(tenure: int) -> str:
        if tenure <= 12:
            return "0-1 Tahun"
        if tenure <= 24:
            return "1-2 Tahun"
        if tenure <= 48:
            return "2-4 Tahun"
        return ">4 Tahun"

    model_data = data.copy()
    model_data["TenureGroup"] = model_data["tenure"].apply(categorize_tenure)
    model_data["TotalServices"] = model_data[service_columns].apply(
        lambda row: row.eq("Yes").sum(), axis=1
    )
    model_data = model_data.drop(columns=["gender"])
    model_data["Churn"] = (model_data["Churn"] == "Yes").astype(int)

    target = model_data["Churn"]
    features = model_data.drop(columns=["Churn"])
    encoded_features = pd.get_dummies(features, drop_first=True, dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        encoded_features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
    X_train, X_test = X_train.copy(), X_test.copy()

    numerical_columns = ["tenure", "MonthlyCharges", "TotalCharges", "TotalServices"]
    scaler = StandardScaler()
    X_train[numerical_columns] = scaler.fit_transform(X_train[numerical_columns])
    X_test[numerical_columns] = scaler.transform(X_test[numerical_columns])

    return M1FeatureSplit(
        model_data,
        encoded_features,
        X_train,
        X_test,
        y_train,
        y_test,
        numerical_columns,
        scaler,
    )
