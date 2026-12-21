"""Train a model on the full training set and evaluate on the independent test set."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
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
        description="Train and evaluate HBP classification models."
    )
    parser.add_argument(
        "--embedding",
        default="unirep",
        choices=sorted(DATASET_FILES.keys()),
        help="PLM embedding dataset to use.",
    )
    parser.add_argument(
        "--model",
        default="lwr",
        choices=["lwr", "cnn", "bilstm", "gru"],
        help="Model architecture to train.",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=0.001, help="Adam learning rate.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--scale",
        action="store_true",
        help="Apply StandardScaler (fit on training set only).",
    )
    parser.add_argument("--data-dir", default="data", help="Directory containing CSV datasets.")
    parser.add_argument(
        "--save-weights",
        default="weights/lwr_model.pth",
        help="Output path to save trained model state_dict.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    X_train, y_train, X_test, y_test = load_dataset(
        args.embedding, data_dir=args.data_dir, scale=args.scale
    )
    input_dim = X_train.shape[1]
    print(
        f"Loaded '{args.embedding}': train={X_train.shape}, test={X_test.shape}, "
        f"scale={args.scale}"
    )

    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model = build_model(args.model, input_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model.upper()} | Trainable parameters: {n_params:,}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    start_time = time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
        avg_loss = running_loss / len(train_loader.dataset)
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"Epoch [{epoch:02d}/{args.epochs:02d}] - Loss: {avg_loss:.4f}")

    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed:.2f}s")

    # Independent test evaluation
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_test_t), args.batch_size):
            batch_x = X_test_t[i : i + args.batch_size].to(device)
            probs.append(model(batch_x).cpu().numpy())
    y_prob = np.concatenate(probs)

    metrics = compute_metrics(y_test, y_prob)
    row = {
        "Model": args.model.upper(),
        "Embedding": args.embedding,
        "Accuracy (%)": f"{metrics['Accuracy (%)']:.2f}%",
        "Precision (%)": f"{metrics['Precision (%)']:.2f}%",
        "Sensitivity (%)": f"{metrics['Sensitivity (%)']:.2f}%",
        "Specificity (%)": f"{metrics['Specificity (%)']:.2f}%",
        "F1-Score (%)": f"{metrics['F1-Score (%)']:.2f}%",
        "MCC": f"{metrics['MCC']:.4f}",
        "AUC": f"{metrics['AUC']:.4f}",
    }
    print("\n===== INDEPENDENT TEST RESULTS =====")
    print(format_metrics_table(pd.DataFrame([row])))

    if args.save_weights:
        save_path = Path(args.save_weights)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_path)
        print(f"\nModel weights saved to: {save_path}")


if __name__ == "__main__":
    main()
