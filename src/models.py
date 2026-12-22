"""Pembuatan pipeline preprocessing dan model final Project A06."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import platform
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_MODEL_CONFIG = {
    "max_iter": 150,
    "max_leaf_nodes": 7,
    "learning_rate": 0.05,
    "min_samples_leaf": 30,
    "l2_regularization": 1.0,
    "random_state": 42,
}


def build_final_pipeline(
    features: pd.DataFrame, model_config: Mapping[str, object] | None = None
) -> Pipeline:
    """Build the M6-selected HistGradientBoosting preprocessing pipeline."""
    config = dict(DEFAULT_MODEL_CONFIG)
    if model_config is not None:
        config.update(model_config)

    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
    if not numeric_columns and not categorical_columns:
        raise ValueError("Model memerlukan setidaknya satu fitur.")

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_columns),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns,
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )
    classifier = HistGradientBoostingClassifier(**config)
    return Pipeline([("preprocess", preprocessor), ("model", classifier)])


def train_final_model() -> Path:
    """Refit the M6-selected pipeline on all available data for inference."""
    from src.data_preprocessing import clean_telco_data, load_raw_telco_data
    from src.feature_engineering import add_total_services

    root = Path(__file__).resolve().parents[1]
    data_path = root / "data" / "raw" / "Churn_Customer_telco.zip"
    output_dir = root / "models" / "final_model"
    output_path = output_dir / "hgb_churn_pipeline.joblib"
    model_config_path = root / "models" / "model_config.json"
    m6_config_path = root / "results" / "evaluation" / "m6" / "konfigurasi_milestone6.json"

    model_config = json.loads(model_config_path.read_text(encoding="utf-8"))
    m6_config = json.loads(m6_config_path.read_text(encoding="utf-8"))
    if model_config["selected_model"] != m6_config["selected_final_model"]:
        raise ValueError("Model pada model_config.json berbeda dari pilihan M6.")
    tuned_parameters = m6_config["final_best_parameters"]
    for parameter in ("max_iter", "max_leaf_nodes", "learning_rate"):
        if model_config["parameters"][parameter] != tuned_parameters[f"model__{parameter}"]:
            raise ValueError(
                f"Parameter {parameter} di model_config.json tidak sesuai dengan hasil M6."
            )

    data = add_total_services(clean_telco_data(load_raw_telco_data(data_path)))
    target = data.pop("Churn").map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("Label target tidak sesuai setelah pembersihan.")

    pipeline = build_final_pipeline(data, model_config["parameters"])
    pipeline.fit(data, target.astype(int))
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)

    metadata = {
        "project_id": "A06",
        "model": "HistGradientBoosting",
        "parameters": model_config["parameters"],
        "training_rows": int(len(data)),
        "features": data.columns.tolist(),
        "training_scope": "Seluruh baris; model dilatih ulang untuk inferensi, bukan evaluasi.",
        "evaluation_reference": "Evaluasi model memakai nested CV M6; M7 hanya untuk diagnosis.",
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "runtime": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
        },
        "artifact": output_path.name,
    }
    (output_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Pipeline final disimpan di: {output_path}")
    return output_path


if __name__ == "__main__":
    train_final_model()
