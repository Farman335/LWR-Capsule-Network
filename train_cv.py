"""Stratified K-Fold cross-validation script for HBP classification."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models import build_model
from utils import DATASET_FILES, compute_metrics, format_metrics_table, load_dataset


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Stratified K-Fold cross-validation on HBP embeddings."
    )
    parser.add_argument(
        "--embedding",
        default="progen2",
        choices=sorted(DATASET_FILES.keys()),
        help="PLM embedding dataset to evaluate.",
    )
    parser.add_argument(
        "--model",
        default="lwr",
        choices=["lwr", "cnn", "bilstm", "gru"],
        help="Model architecture.",
    )
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds.")
    parser.add_argument("--epochs", type=int, default=20, help="Epochs per fold.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--scale",
        dest="scale",
        action="store_true",
        default=True,
        help="Fit StandardScaler inside each fold on train split only (default: True).",
    )
    parser.add_argument(
        "--no-scale",
        dest="scale",
        action="store_false",
        help="Disable per-fold StandardScaler.",
    )
    parser.add_argument("--data-dir", default="data", help="Directory containing CSV datasets.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X_train_all, y_train_all, _, _ = load_dataset(
        args.embedding, data_dir=args.data_dir, scale=False
    )
    input_dim = X_train_all.shape[1]
    print(
        f"Loaded '{args.embedding}' training cohort: {X_train_all.shape} "
        f"| Model: {args.model.upper()} | Folds: {args.folds} | Scale: {args.scale}"
    )

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_metrics = []

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train_all, y_train_all), start=1):
        set_seed(args.seed + fold_idx)

        X_tr, y_tr = X_train_all[tr_idx], y_train_all[tr_idx]
        X_val, y_val = X_train_all[val_idx], y_train_all[val_idx]

        # Fit scaler strictly on training fold to prevent data leakage
        if args.scale:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr).astype(np.float32)
            X_val = scaler.transform(X_val).astype(np.float32)

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32).unsqueeze(-1)
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
        X_val_t = torch.tensor(X_val, dtype=torch.float32).unsqueeze(-1)

        loader = DataLoader(
            TensorDataset(X_tr_t, y_tr_t),
            batch_size=args.batch_size,
            shuffle=True,
        )

        model = build_model(args.model, input_dim).to(device)
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.BCELoss()

        t0 = time.time()
        model.train()
        for _ in range(args.epochs):
            for bx, by in loader:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                loss = criterion(model(bx), by)
                loss.backward()
                optimizer.step()

        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, len(X_val_t), args.batch_size):
                bx = X_val_t[i : i + args.batch_size].to(device)
                probs.append(model(bx).cpu().numpy())
        y_prob = np.concatenate(probs)

        metrics = compute_metrics(y_val, y_prob)
        fold_metrics.append(metrics)
        elapsed = time.time() - t0
        print(
            f"Fold {fold_idx}/{args.folds} ({elapsed:.1f}s) -> "
            f"Acc: {metrics['Accuracy (%)']:.2f}%, F1: {metrics['F1-Score (%)']:.2f}%, "
            f"MCC: {metrics['MCC']:.4f}, AUC: {metrics['AUC']:.4f}"
        )

    df_folds = pd.DataFrame(fold_metrics)
    df_display = df_folds.copy()
    df_display.insert(0, "Fold", [f"Fold {i}" for i in range(1, args.folds + 1)])

    summary_row = {"Fold": "Mean ± SD"}
    for col in df_folds.columns:
        mean_val = df_folds[col].mean()
        std_val = df_folds[col].std(ddof=1) if args.folds > 1 else 0.0
        if col in ("MCC", "AUC"):
            summary_row[col] = f"{mean_val:.4f} ± {std_val:.4f}"
        else:
            summary_row[col] = f"{mean_val:.2f} ± {std_val:.2f}"

    for col in df_folds.columns:
        if col in ("MCC", "AUC"):
            df_display[col] = df_display[col].map(lambda v: f"{v:.4f}")
        else:
            df_display[col] = df_display[col].map(lambda v: f"{v:.2f}")

    df_out = pd.concat([df_display, pd.DataFrame([summary_row])], ignore_index=True)
    print(f"\n===== {args.folds}-FOLD STRATIFIED CV RESULTS ({args.model.upper()} + {args.embedding}) =====")
    print(format_metrics_table(df_out))


if __name__ == "__main__":
    main()
