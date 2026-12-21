# LWR-Capsule-Network

**Identification of Heparin-Binding Proteins Using Pretrained Protein Language Models and a Lightweight Residual-Capsule Network**

This repository provides the PyTorch implementation, pretrained model checkpoint, TensorFlow/Keras reference implementation, and precomputed protein language model (PLM) feature descriptor datasets used for binary classification of heparin-binding proteins (HBPs) vs. non-HBPs.

---

## Repository Structure

```text
LWR-Capsule-Network/
├── README.md
├── requirements.txt
├── .gitignore
├── models/
│   ├── __init__.py
│   └── lwr_capsule.py          # LWR-Capsule, ablation variants, CNN/BiLSTM/GRU baselines
├── utils/
│   ├── __init__.py
│   └── data_loader.py          # Schema-safe CSV loader, leak-free scaler, metrics
├── train_cv.py                 # Stratified K-Fold cross-validation
├── train_and_test.py           # Full train + independent test + weight saving
├── evaluate.py                 # Evaluate saved .pth checkpoint on test set
├── ablation_study.py           # Component-wise ablation study
├── keras_reference/
│   └── lwr_keras.py            # TensorFlow/Keras reference implementation
├── weights/
│   └── residual_capsule_model.pth   # Saved LWR-Capsule weights (UniRep)
└── data/
    ├── progen2-medium_embeddings_train.csv
    ├── progen2-medium_embeddings_test.csv
    ├── unirep_embeddings_train.csv
    ├── unirep_embeddings_test.csv
    ├── protbert_features_train.csv
    ├── protbert_features_test.csv
    ├── ProtT5_BFD_embeddings_train.csv
    └── ProtT5_BFD_embeddings_test.csv
```

---

## Dataset Summary

All benchmark splits contain **2,105 training sequences** (1,069 HBP / 1,036 non-HBP) and **564 independent test sequences** (289 HBP / 275 non-HBP):

| Embedding Key (`--embedding`) | PLM Backbone | Feature Dim | Train CSV | Test CSV |
| :--- | :--- | :---: | :--- | :--- |
| `progen2` | ProGen2-Medium | 1,536 | `progen2-medium_embeddings_train.csv` | `progen2-medium_embeddings_test.csv` |
| `unirep` | UniRep | 1,900 | `unirep_embeddings_train.csv` | `unirep_embeddings_test.csv` |
| `protbert` | ProtBERT | 1,024 | `protbert_features_train.csv` | `protbert_features_test.csv` |
| `prott5_bfd` | ProtT5-BFD | 1,024 | `ProtT5_BFD_embeddings_train.csv` | `ProtT5_BFD_embeddings_test.csv` |

> `utils/data_loader.py` automatically detects and drops sequence ID columns (`Sequence_ID` / `Sequence ID`) when present and extracts `Label` as the binary target.

---

## Installation

```bash
pip install -r requirements.txt
```

For CUDA GPU acceleration on Windows/Linux, install the PyTorch build matching your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).

> **Note:** On native Windows, TensorFlow >= 2.11 only executes on CPU. The main scripts use PyTorch for native GPU support. A Keras/TensorFlow reference is provided in `keras_reference/lwr_keras.py`.

---

## Usage

### 1. Evaluate the Pretrained Checkpoint (UniRep)

```bash
python evaluate.py --embedding unirep --weights weights/residual_capsule_model.pth
```

### 2. Train & Evaluate on the Independent Test Set

```bash
# Train proposed LWR model on UniRep embeddings (matches saved checkpoint setup)
python train_and_test.py --embedding unirep --model lwr --epochs 30 --lr 0.001 --seed 0 --save-weights weights/lwr_unirep.pth

# Train on ProGen2-Medium with Z-score scaling (fit on train set only)
python train_and_test.py --embedding progen2 --model lwr --epochs 30 --scale --save-weights weights/lwr_progen2.pth

# Train baseline models: cnn | bilstm | gru
python train_and_test.py --embedding progen2 --model bilstm --epochs 50 --scale
```

### 3. Stratified 5-Fold Cross-Validation

```bash
python train_cv.py --embedding progen2 --model lwr --folds 5 --epochs 20
```

`StandardScaler` is fit strictly inside each training fold to prevent data leakage (pass `--no-scale` to disable).

### 4. Component-Wise Ablation Study

```bash
python ablation_study.py --embedding unirep --epochs 30 --lr 0.0005 --seed 42
```

Evaluates five configurations:
1. Proposed Model (LWR)
2. w/o Skip Connections
3. w/o Capsule Layer
4. w/o Convolutional Layers
5. w/o Layer Normalization

### 5. Keras / TensorFlow Reference

```bash
pip install tensorflow
python keras_reference/lwr_keras.py --embedding unirep --epochs 20
```

---

## GitHub Upload Guide

All individual files in this repository are **under 50 MB** (the largest file is `unirep_embeddings_train.csv` at ~45.5 MB), so **`git push` works directly without Git LFS**.

> **Important:** GitHub's *browser drag-and-drop uploader* has a strict **25 MB per-file limit**, so the larger training CSVs (`unirep_embeddings_train.csv`, `progen2-medium_embeddings_train.csv`, and `protbert_features_train.csv`) must be uploaded via Git on the command line rather than the web UI.

```bash
# 1. Unzip the archive and enter the project folder
cd LWR-Capsule-Network

# 2. Initialize Git and commit all files
git init
git add .
git commit -m "Initial commit: LWR-Capsule Network code, weights, and PLM datasets"

# 3. Link to your empty GitHub repository and push
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

---

## Citation

If you use this code or dataset in your research, please cite the accompanying manuscript:

*Identification of Heparin-Binding Proteins Using Pretrained Protein Language Models and a Lightweight Residual-Capsule Network.*
