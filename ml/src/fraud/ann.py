"""PyTorch Deep Learning ANN for imbalanced payment fraud detection."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset


class FraudMLP(nn.Module):
    """Regularized tabular MLP with BatchNorm, SiLU, and Dropout."""

    def __init__(self, in_features: int, hidden_dims: tuple[int, ...] = (128, 64, 32), dropout: float = 0.25) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.SiLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


@dataclass
class ANNTrainResult:
    model: FraudMLP
    history: dict[str, list[float]]
    best_epoch: int
    best_val_pr_auc: float
    device_used: str
    hyperparams: dict[str, Any]


def train_fraud_ann(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_dims: tuple[int, ...] = (128, 64, 32),
    dropout: float = 0.25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    max_epochs: int = 35,
    patience: int = 6,
    seed: int = 42,
) -> ANNTrainResult:
    """Train FraudMLP with class-weighted BCEWithLogitsLoss and early stopping on val PR-AUC."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Compute imbalance weighting from training labels ONLY
    n_pos = float(y_train.sum())
    n_neg = float(len(y_train) - n_pos)
    pos_weight_val = max(1.0, n_neg / max(n_pos, 1.0))
    # Mild square-root dampening often prevents extreme probability collapse on tabular data
    effective_pos_weight = float(np.sqrt(pos_weight_val))
    pos_weight = torch.tensor([effective_pos_weight], dtype=torch.float32, device=device)

    model = FraudMLP(in_features=X_train.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_pr_auc": []}
    best_pr_auc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1

        avg_train_loss = running_loss / max(n_batches, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy()

        val_pr_auc = float(average_precision_score(y_val, val_probs))
        scheduler.step(val_pr_auc)

        history["train_loss"].append(round(avg_train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_pr_auc"].append(round(val_pr_auc, 5))

        if val_pr_auc > best_pr_auc + 1e-5:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    return ANNTrainResult(
        model=model.cpu(),
        history=history,
        best_epoch=best_epoch,
        best_val_pr_auc=round(best_pr_auc, 5),
        device_used=str(device),
        hyperparams={
            "hidden_dims": list(hidden_dims),
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "pos_weight_raw": round(pos_weight_val, 3),
            "pos_weight_effective": round(effective_pos_weight, 3),
        },
    )


def predict_ann_proba(model: FraudMLP, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Predict fraud probabilities in [0, 1] for numpy matrix X."""
    model.eval()
    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.tensor(X[i : i + batch_size], dtype=torch.float32)
            probs = torch.sigmoid(model(batch)).numpy()
            probs_list.append(probs)
    return np.concatenate(probs_list) if probs_list else np.array([], dtype=np.float32)
