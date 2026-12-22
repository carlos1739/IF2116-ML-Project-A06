"""Seleksi fitur berbasis mutual information untuk eksperimen."""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import SelectKBest, mutual_info_classif


def select_by_mutual_information(matrix, target, k: int = 20, random_state: int = 42):
    """Pilih k fitur terbaik dari matriks numerik yang sudah di-encode."""
    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        raise ValueError("Matriks fitur harus memiliki dua dimensi.")
    if not 1 <= k <= matrix.shape[1]:
        raise ValueError(f"k harus antara 1 dan {matrix.shape[1]}; nilai yang diterima: {k}.")
    selector = SelectKBest(
        score_func=lambda features, labels: mutual_info_classif(
            features, labels, random_state=random_state
        ),
        k=k,
    )
    return selector.fit_transform(matrix, target), selector
