"""PyTorch implementations of the LWR-Capsule Network, ablation variants, and baselines."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PyTorchCapsuleLayer(nn.Module):
    """Dynamic routing-by-agreement capsule layer (Sabour et al., 2017)."""

    def __init__(
        self,
        input_num_capsules: int,
        input_dim: int,
        num_capsules: int = 10,
        dim_capsule: int = 8,
        routings: int = 3,
    ) -> None:
        super().__init__()
        self.num_capsules = num_capsules
        self.dim_capsule = dim_capsule
        self.routings = routings
        self.W = nn.Parameter(
            torch.empty(input_num_capsules, num_capsules, dim_capsule, input_dim)
        )
        nn.init.xavier_uniform_(self.W)

    def squash(self, s: torch.Tensor, dim: int = -1) -> torch.Tensor:
        s_squared_norm = torch.sum(s ** 2, dim=dim, keepdim=True)
        scale = s_squared_norm / (1.0 + s_squared_norm)
        return scale * s / torch.sqrt(s_squared_norm + 1e-8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, input_num_capsules, input_dim]
        batch_size = x.size(0)
        x_expand = x.unsqueeze(2).unsqueeze(-1)
        W_expanded = self.W.unsqueeze(0)
        u_hat = torch.matmul(W_expanded, x_expand).squeeze(-1)

        b = torch.zeros(batch_size, x.size(1), self.num_capsules, device=x.device)

        for i in range(self.routings):
            c = F.softmax(b, dim=2)
            s = torch.sum(c.unsqueeze(-1) * u_hat, dim=1)
            v = self.squash(s)

            if i < self.routings - 1:
                b = b + torch.sum(u_hat * v.unsqueeze(1), dim=-1)
        return v


class LWRModel(nn.Module):
    """Proposed Lightweight Residual-Capsule Network (LWR).

    Attribute names match the saved checkpoint `weights/residual_capsule_model.pth`.
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.conv1 = nn.Conv1d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, 3, padding=1)
        self.shortcut = nn.Conv1d(1, 64, 1)
        self.layer_norm = nn.LayerNorm([64, input_dim])
        self.conv_reduce = nn.Conv1d(64, 16, 1)
        self.capsule_layer = PyTorchCapsuleLayer(input_dim, 16, 10, 8)
        self.fc = nn.Linear(80, 1)

        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.xavier_uniform_(self.shortcut.weight)
        nn.init.xavier_uniform_(self.conv_reduce.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: [batch, input_dim, 1]
        x = x.transpose(1, 2)
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        res = x2 + self.shortcut(x)
        res = self.layer_norm(res)
        conv_reduce = F.relu(self.conv_reduce(res))
        caps_input = conv_reduce.transpose(1, 2)
        caps_out = self.capsule_layer(caps_input)
        caps_flat = caps_out.view(caps_out.size(0), -1)
        return torch.sigmoid(self.fc(caps_flat)).squeeze(-1)


# Backwards-compatible alias for the original training script
FullModelProjection = LWRModel


# ------------------- Ablation Study Variants -------------------


class NoResModel(nn.Module):
    """LWR variant without residual skip connection."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, 3, padding=1)
        self.layer_norm = nn.LayerNorm([64, input_dim])
        self.conv_reduce = nn.Conv1d(64, 16, 1)
        self.capsule_layer = PyTorchCapsuleLayer(input_dim, 16, 10, 8)
        self.fc = nn.Linear(80, 1)

        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.xavier_uniform_(self.conv_reduce.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        res = self.layer_norm(x2)
        conv_reduce = F.relu(self.conv_reduce(res))
        caps_input = conv_reduce.transpose(1, 2)
        caps_out = self.capsule_layer(caps_input)
        caps_flat = caps_out.view(caps_out.size(0), -1)
        return torch.sigmoid(self.fc(caps_flat)).squeeze(-1)


class NoCapsModel(nn.Module):
    """LWR variant replacing the capsule layer with an equivalent dense projection."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, 3, padding=1)
        self.shortcut = nn.Conv1d(1, 64, 1)
        self.layer_norm = nn.LayerNorm([64, input_dim])
        self.conv_reduce = nn.Conv1d(64, 16, 1)
        self.fc1 = nn.Linear(input_dim * 16, 80)
        self.fc2 = nn.Linear(80, 1)

        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.xavier_uniform_(self.shortcut.weight)
        nn.init.xavier_uniform_(self.conv_reduce.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        res = x2 + self.shortcut(x)
        res = self.layer_norm(res)
        conv_reduce = F.relu(self.conv_reduce(res))
        flat = conv_reduce.reshape(conv_reduce.size(0), -1)
        dense_match = F.relu(self.fc1(flat))
        return torch.sigmoid(self.fc2(dense_match)).squeeze(-1)


class NoConvModel(nn.Module):
    """LWR variant removing convolutional feature extraction layers."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.capsule_layer = PyTorchCapsuleLayer(input_dim, 1, 10, 8)
        self.fc = nn.Linear(80, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        caps_out = self.capsule_layer(x)
        caps_flat = caps_out.view(caps_out.size(0), -1)
        return torch.sigmoid(self.fc(caps_flat)).squeeze(-1)


class NoLayerNormModel(nn.Module):
    """LWR variant removing Layer Normalization after the residual addition."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, 3, padding=1)
        self.shortcut = nn.Conv1d(1, 64, 1)
        self.conv_reduce = nn.Conv1d(64, 16, 1)
        self.capsule_layer = PyTorchCapsuleLayer(input_dim, 16, 10, 8)
        self.fc = nn.Linear(80, 1)

        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.xavier_uniform_(self.shortcut.weight)
        nn.init.xavier_uniform_(self.conv_reduce.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x1))
        res = x2 + self.shortcut(x)
        conv_reduce = F.relu(self.conv_reduce(res))
        caps_input = conv_reduce.transpose(1, 2)
        caps_out = self.capsule_layer(caps_input)
        caps_flat = caps_out.view(caps_out.size(0), -1)
        return torch.sigmoid(self.fc(caps_flat)).squeeze(-1)


# ------------------- Paper Baseline Models (Table 1) -------------------


class CNNBaseline(nn.Module):
    """1D-CNN baseline matching Table 1 configuration."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.pool1 = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool2 = nn.MaxPool1d(2)
        pooled_len = input_dim // 4
        self.fc1 = nn.Linear(64 * pooled_len, 64)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = x.reshape(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return torch.sigmoid(self.fc2(x)).squeeze(-1)


class BiLSTMBaseline(nn.Module):
    """Stacked BiLSTM baseline matching Table 1 configuration."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.lstm1 = nn.LSTM(
            input_size=1, hidden_size=64, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(
            input_size=128, hidden_size=32, batch_first=True, bidirectional=True
        )
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm1(x)
        out = self.dropout(out)
        out, _ = self.lstm2(out)
        last = out[:, -1, :]
        h = F.relu(self.fc1(last))
        return torch.sigmoid(self.fc2(h)).squeeze(-1)


class GRUBaseline(nn.Module):
    """Stacked GRU baseline matching Table 1 configuration."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.gru1 = nn.GRU(input_size=1, hidden_size=64, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.gru2 = nn.GRU(input_size=64, hidden_size=32, batch_first=True)
        self.fc1 = nn.Linear(32, 32)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru1(x)
        out = self.dropout(out)
        out, _ = self.gru2(out)
        last = out[:, -1, :]
        h = F.relu(self.fc1(last))
        return torch.sigmoid(self.fc2(h)).squeeze(-1)


def build_model(name: str, input_dim: int) -> nn.Module:
    """Factory function returning a model instance by short name."""
    registry = {
        "lwr": LWRModel,
        "no_res": NoResModel,
        "no_caps": NoCapsModel,
        "no_conv": NoConvModel,
        "no_layernorm": NoLayerNormModel,
        "cnn": CNNBaseline,
        "bilstm": BiLSTMBaseline,
        "gru": GRUBaseline,
    }
    key = name.strip().lower()
    if key not in registry:
        valid = ", ".join(sorted(registry.keys()))
        raise ValueError(f"Unknown model '{name}'. Choose one of: {valid}")
    return registry[key](input_dim)
