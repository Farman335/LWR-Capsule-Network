"""Data loading, preprocessing, and evaluation utilities for HBP classification."""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

# Clean filenames inside data/ mapped by embedding key
DATASET_FILES: Dict[str, Tuple[str, str]] = {
    "progen2": (
        "progen2-medium_embeddings_train.csv",
        "progen2-medium_embeddings_test.csv",
    ),
    "unirep": (
        "unirep_embeddings_train.csv",
        "unirep_embeddings_test.csv",
    ),
    "protbert": (
        "protbert_features_train.csv",
        "protbert_features_test.csv",
    ),
    "prott5_bfd": (
        "ProtT5_BFD_embeddings_train.csv",
        "ProtT5_BFD_embeddings_test.csv",
    ),
}

# Fallback filenames for raw source directories that contain a trailing space before .csv
_LEGACY_FALLBACKS: Dict[str, str] = {
    "protbert_features_train.csv": "protbert_features_train .csv",
    "protbert_features_test.csv": "protbert_features_test .csv",
}

_ID_COLUMN_CANDIDATES = {"sequence_id", "sequence id", "seq_id", "id"}


def _resolve_csv_path(data_dir: Path, filename: str) -> Path:
    """Resolve a dataset CSV path, falling back to legacy spaced filenames if needed."""
    primary = data_dir / filename
    if primary.exists():
        return primary
    legacy_name = _LEGACY_FALLBACKS.get(filename)
    if legacy_name:
        legacy = data_dir / legacy_name
        if legacy.exists():
            return legacy
    raise FileNotFoundError(
        f"Dataset file not found: '{primary}'"
        + (f" (also checked '{data_dir / legacy_name}')" if legacy_name else "")
    )


def load_csv_features(csv_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load feature matrix X and binary label vector y from a PLM embedding CSV.

    Automatically detects and drops sequence ID columns (`Sequence_ID`, `Sequence ID`,
    or any non-numeric first column) and reads `Label` (or the final column) as target y.
    """
    df = pd.read_csv(csv_path)
    if df.shape[1] < 2:
        raise ValueError(f"Expected at least 2 columns in {csv_path}, got {df.shape[1]}")

    # Identify target column
    label_col = None
    for col in df.columns:
        if str(col).strip().lower() == "label":
            label_col = col
            break
    if label_col is None:
        label_col = df.columns[-1]

    y = df[label_col].values.astype(np.float32)

    # Drop target and any known/non-numeric ID columns
    feature_df = df.drop(columns=[label_col])
    drop_cols = []
    for col in feature_df.columns:
        if str(col).strip().lower() in _ID_COLUMN_CANDIDATES:
            drop_cols.append(col)
    if not drop_cols:
        first_col = feature_df.columns[0]
        if not pd.api.types.is_numeric_dtype(feature_df[first_col]):
            drop_cols.append(first_col)

    if drop_cols:
        feature_df = feature_df.drop(columns=drop_cols)

    # Ensure remaining columns are strictly numeric
    non_numeric = [c for c in feature_df.columns if not pd.api.types.is_numeric_dtype(feature_df[c])]
    if non_numeric:
        feature_df = feature_df.drop(columns=non_numeric)

    X = feature_df.values.astype(np.float32)
    return X, y


def load_dataset(
    embedding_name: str,
    data_dir: str | Path = "data",
    scale: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load train and independent test splits for a given PLM embedding key.

    If `scale=True`, fits StandardScaler strictly on X_train to avoid data leakage.
    """
    key = embedding_name.strip().lower()
    if key not in DATASET_FILES:
        valid = ", ".join(sorted(DATASET_FILES.keys()))
        raise ValueError(f"Unknown embedding '{embedding_name}'. Choose one of: {valid}")

    data_path = Path(data_dir)
    train_name, test_name = DATASET_FILES[key]
    train_csv = _resolve_csv_path(data_path, train_name)
    test_csv = _resolve_csv_path(data_path, test_name)

    X_train, y_train = load_csv_features(train_csv)
    X_test, y_test = load_csv_features(test_csv)

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            f"Feature dimension mismatch between train ({X_train.shape[1]}) "
            f"and test ({X_test.shape[1]}) for embedding '{key}'."
        )

    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

    return X_train, y_train, X_test, y_test


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute binary classification metrics used in the paper."""
    y_true_int = np.asarray(y_true).astype(int).ravel()
    y_prob_arr = np.asarray(y_prob).astype(np.float64).ravel()
    y_pred = (y_prob_arr >= threshold).astype(int)

    acc = accuracy_score(y_true_int, y_pred) * 100.0
    prec = precision_score(y_true_int, y_pred, zero_division=0) * 100.0
    sens = recall_score(y_true_int, y_pred, zero_division=0) * 100.0

    cm = confusion_matrix(y_true_int, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = (tn / (tn + fp) * 100.0) if (tn + fp) > 0 else 0.0

    f1 = f1_score(y_true_int, y_pred, zero_division=0) * 100.0
    mcc = matthews_corrcoef(y_true_int, y_pred)
    try:
        auc = roc_auc_score(y_true_int, y_prob_arr)
    except ValueError:
        auc = float("nan")

    return {
        "Accuracy (%)": float(acc),
        "Precision (%)": float(prec),
        "Sensitivity (%)": float(sens),
        "Specificity (%)": float(spec),
        "F1-Score (%)": float(f1),
        "MCC": float(mcc),
        "AUC": float(auc),
    }


def format_metrics_table(df: pd.DataFrame) -> str:
    """Format a metrics DataFrame as Markdown, falling back to plain text if tabulate is absent."""
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)
