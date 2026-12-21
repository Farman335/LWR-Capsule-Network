"""Evaluate a saved LWR-Capsule Network checkpoint on the independent test set."""

import argparse

import numpy as np
import pandas as pd
import torch

from models import LWRModel
from utils import DATASET_FILES, compute_metrics, format_metrics_table, load_dataset


def _load_state_dict(weights_path: str, device: torch.device) -> dict:
    try:
        return torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(weights_path, map_location=device)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved LWR-Capsule Network weights on the test set."
    )
    parser.add_argument(
        "--embedding",
        default="unirep",
        choices=sorted(DATASET_FILES.keys()),
        help="PLM embedding dataset matching the checkpoint.",
    )
    parser.add_argument(
        "--weights",
        default="weights/residual_capsule_model.pth",
        help="Path to the saved PyTorch state_dict (.pth).",
    )
    parser.add_argument("--data-dir", default="data", help="Directory containing CSV datasets.")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument(
        "--scale",
        action="store_true",
        help="Apply StandardScaler (fit on training set only).",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    _, _, X_test, y_test = load_dataset(
        args.embedding, data_dir=args.data_dir, scale=args.scale
    )
    input_dim = X_test.shape[1]
    print(f"Loaded '{args.embedding}' test set: {X_test.shape}")

    model = LWRModel(input_dim).to(device)
    state_dict = _load_state_dict(args.weights, device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Successfully loaded weights from: {args.weights}")

    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)
    probs = []
    with torch.no_grad():
        for i in range(0, len(X_test_t), args.batch_size):
            batch_x = X_test_t[i : i + args.batch_size].to(device)
            probs.append(model(batch_x).cpu().numpy())
    y_prob = np.concatenate(probs)

    metrics = compute_metrics(y_test, y_prob)
    row = {
        "Model": "LWR-Capsule",
        "Embedding": args.embedding,
        "Accuracy (%)": f"{metrics['Accuracy (%)']:.2f}%",
        "Precision (%)": f"{metrics['Precision (%)']:.2f}%",
        "Sensitivity (%)": f"{metrics['Sensitivity (%)']:.2f}%",
        "Specificity (%)": f"{metrics['Specificity (%)']:.2f}%",
        "F1-Score (%)": f"{metrics['F1-Score (%)']:.2f}%",
        "MCC": f"{metrics['MCC']:.4f}",
        "AUC": f"{metrics['AUC']:.4f}",
    }
    print("\n===== EVALUATION RESULTS =====")
    print(format_metrics_table(pd.DataFrame([row])))


if __name__ == "__main__":
    main()
