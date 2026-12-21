"""Component-wise ablation study for the Lightweight Residual-Capsule Network (LWR)."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from models import (
    LWRModel,
    NoCapsModel,
    NoConvModel,
    NoLayerNormModel,
    NoResModel,
)
from utils import DATASET_FILES, compute_metrics, format_metrics_table, load_dataset


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_configuration(
    model_cls,
    name: str,
    input_dim: int,
    train_loader: DataLoader,
    X_test_t: torch.Tensor,
    y_test: np.ndarray,
    device: torch.device,
    epochs: int,
    lr: float,
    seed: int,
    batch_size: int,
) -> dict:
    print(f"\n[Training] {name}...")
    set_seed(seed)

    model = model_cls(input_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    start = time.time()
    model.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    elapsed = time.time() - start
    print(f"Completed in {elapsed:.2f}s")

    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_test_t), batch_size):
            bx = X_test_t[i : i + batch_size].to(device)
            probs.append(model(bx).cpu().numpy())
    y_prob = np.concatenate(probs)

    metrics = compute_metrics(y_test, y_prob)
    return {
        "Configuration": name,
        "Accuracy (%)": f"{metrics['Accuracy (%)']:.2f}%",
        "Precision (%)": f"{metrics['Precision (%)']:.2f}%",
        "Sensitivity (%)": f"{metrics['Sensitivity (%)']:.2f}%",
        "Specificity (%)": f"{metrics['Specificity (%)']:.2f}%",
        "F1-Score (%)": f"{metrics['F1-Score (%)']:.2f}%",
        "MCC": f"{metrics['MCC']:.4f}",
        "AUC": f"{metrics['AUC']:.4f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ablation study for the LWR-Capsule Network."
    )
    parser.add_argument(
        "--embedding",
        default="unirep",
        choices=sorted(DATASET_FILES.keys()),
        help="PLM embedding dataset to use.",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Epochs per configuration.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size.")
    parser.add_argument("--lr", type=float, default=0.0005, help="Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--data-dir", default="data", help="Directory containing CSV datasets.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    X_train, y_train, X_test, y_test = load_dataset(
        args.embedding, data_dir=args.data_dir, scale=False
    )
    input_dim = X_train.shape[1]

    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=args.batch_size,
        shuffle=True,
    )

    configs = [
        (LWRModel, "Proposed Model (LWR)"),
        (NoResModel, "w/o Skip Connections"),
        (NoCapsModel, "w/o Capsule Layer"),
        (NoConvModel, "w/o Convolutional Layers"),
        (NoLayerNormModel, "w/o Layer Normalization"),
    ]

    results = [
        run_configuration(
            cls,
            name,
            input_dim,
            train_loader,
            X_test_t,
            y_test,
            device,
            args.epochs,
            args.lr,
            args.seed,
            args.batch_size,
        )
        for cls, name in configs
    ]

    df_results = pd.DataFrame(results)
    print(f"\n===== ABLATION STUDY RESULTS ({args.embedding.upper()}) =====")
    print(format_metrics_table(df_results))


if __name__ == "__main__":
    main()
