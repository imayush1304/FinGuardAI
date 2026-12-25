"""PyTorch + Hugging Face DistilBERT fine-tuning for multi-class complaint classification.

Concepts demonstrated:
- Subword WordPiece tokenization with [CLS] / [SEP], attention_mask & truncation
- Transfer learning: pre-trained DistilBERT encoder + task-specific classification head
- Class-weighted CrossEntropyLoss, AdamW with linear warmup/decay & gradient clipping
- Early stopping on validation Macro-F1 (better than raw accuracy for multi-class balance)
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from .config import DISTILBERT_ARTIFACT_DIR, DISTILBERT_MODEL_NAME


class ComplaintDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer: Any, max_length: int = 192) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(len(self.labels))

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


@dataclass
class DistilBERTTrainOutput:
    val_probs: np.ndarray
    test_probs: np.ndarray
    history: dict[str, list[float]]
    best_epoch: int
    best_val_macro_f1: float
    device: str
    artifact_dir: str


def verify_distilbert_architecture_offline(num_labels: int = 6) -> dict[str, Any]:
    """Run a tiny random-init DistilBERT forward/backward smoke test (no internet required)."""
    cfg = DistilBertConfig(
        vocab_size=256,
        max_position_embeddings=64,
        dim=64,
        n_layers=2,
        n_heads=4,
        hidden_dim=128,
        num_labels=num_labels,
    )
    model = DistilBertForSequenceClassification(cfg)
    input_ids = torch.randint(0, 256, (4, 32))
    attention_mask = torch.ones((4, 32), dtype=torch.long)
    labels = torch.tensor([0, 2, 3, 5], dtype=torch.long)
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    out.loss.backward()
    probs = torch.softmax(out.logits, dim=-1).detach().numpy()
    return {
        "loss": round(float(out.loss.item()), 5),
        "logits_shape": list(out.logits.shape),
        "prob_row_sum_mean": round(float(probs.sum(axis=-1).mean()), 5),
    }


def finetune_distilbert(
    train_texts: list[str],
    y_train: np.ndarray,
    val_texts: list[str],
    y_val: np.ndarray,
    test_texts: list[str],
    categories: list[str],
    *,
    model_name: str = DISTILBERT_MODEL_NAME,
    save_dir: Path = DISTILBERT_ARTIFACT_DIR,
    max_length: int = 192,
    batch_size: int = 16,
    epochs: int = 4,
    lr: float = 2e-5,
    seed: int = 42,
) -> DistilBERTTrainOutput:
    """Fine-tune pre-trained DistilBERT on complaint narratives and save best checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label2id = {c: i for i, c in enumerate(categories)}
    id2label = {i: c for i, c in enumerate(categories)}

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(categories),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    train_loader = DataLoader(
        ComplaintDataset(train_texts, y_train.tolist(), tokenizer, max_length),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        ComplaintDataset(val_texts, y_val.tolist(), tokenizer, max_length),
        batch_size=batch_size * 2,
        shuffle=False,
    )
    test_loader = DataLoader(
        ComplaintDataset(test_texts, [0] * len(test_texts), tokenizer, max_length),
        batch_size=batch_size * 2,
        shuffle=False,
    )

    counts = np.bincount(y_train, minlength=len(categories)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts * len(categories), 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_macro_f1": []}
    best_f1 = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += float(loss.item())

        val_probs, val_loss = _predict_loader(model, val_loader, device, criterion)
        val_preds = val_probs.argmax(axis=-1)
        val_f1 = float(f1_score(y_val, val_preds, average="macro"))

        history["train_loss"].append(round(tr_loss / max(len(train_loader), 1), 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_macro_f1"].append(round(val_f1, 5))

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_probs, _ = _predict_loader(model, val_loader, device, None)
    test_probs, _ = _predict_loader(model, test_loader, device, None)

    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    (save_dir / "labels.json").write_text(json.dumps(categories, indent=2), encoding="utf-8")

    return DistilBERTTrainOutput(
        val_probs=val_probs,
        test_probs=test_probs,
        history=history,
        best_epoch=best_epoch,
        best_val_macro_f1=round(best_f1, 5),
        device=str(device),
        artifact_dir=str(save_dir),
    )


def _predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module | None,
) -> tuple[np.ndarray, float]:
    model.eval()
    all_probs: list[np.ndarray] = []
    total_loss = 0.0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            if criterion is not None:
                total_loss += float(criterion(logits, batch["labels"].to(device)).item())
            all_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    avg_loss = total_loss / max(len(loader), 1)
    return np.vstack(all_probs), avg_loss
