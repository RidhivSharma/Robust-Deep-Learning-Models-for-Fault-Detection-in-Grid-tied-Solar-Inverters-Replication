"""
Track A (paper-matched) training for IEEE GreenTech 2026 Section III.D models.

Architectures (input: batch, 100 timesteps, 11 features; 5 classes):
  lstm     : LSTM(11, 64) -> last timestep -> Dropout(0.3) -> Linear(64, 5)
  bilstm   : BiLSTM(11, 128) -> last timestep -> Linear(256, 5)
  cnn_lstm : Conv1d(11, 16, k=5, p=2) -> ReLU -> LSTM(16, 64) -> last -> Linear(64, 5)

Training settings:
  CrossEntropyLoss, Adam(lr=1e-3), StepLR(step_size=5, gamma=0.5),
  gradient clipping max_norm=1.0, batch=128, drop_last=True, seed=42,
  10 epochs -> 2,812 batches/epoch -> 28,120 iterations.

Data are loaded with mmap_mode='r' from data/processed/track_a_paper_matched/.

Usage:
    python src/train_paper_models.py
    python src/train_paper_models.py --models lstm
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "processed" / "track_a_paper_matched"
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "track_a"
DEFAULT_RESULTS = REPO_ROOT / "results" / "track_a_metrics.json"

NUM_CLASSES = 5
INPUT_SIZE = 11
SEQ_LEN = 100
CLASS_NAMES = {
    0: "Normal",
    1: "SLG A-G",
    2: "SLG B-G",
    3: "SLG C-G",
    4: "Three-phase A-B-C",
}
MODEL_NAMES = ("lstm", "bilstm", "cnn_lstm")
SEED = 42
BATCH_SIZE = 128
EPOCHS = 10


def log(message: str = "") -> None:
    print(message, flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MemmapWindowDataset(Dataset):
    """Sliding-window dataset backed by memory-mapped .npy arrays."""

    def __init__(self, x_path: Path, y_path: Path):
        self.X = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path)
        if len(self.X) != len(self.y):
            raise ValueError(f"X/y length mismatch: {len(self.X)} vs {len(self.y)}")
        if self.X.ndim != 3 or self.X.shape[1:] != (SEQ_LEN, INPUT_SIZE):
            raise ValueError(f"Unexpected X shape: {self.X.shape}")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        window = np.array(self.X[index], dtype=np.float32, copy=True)
        return torch.from_numpy(window), torch.tensor(int(self.y[index]), dtype=torch.long)


class LSTMClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=INPUT_SIZE, hidden_size=64, batch_first=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(64, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.fc(self.dropout(output[:, -1, :]))


class BiLSTMClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=INPUT_SIZE,
            hidden_size=128,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(256, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


class CNNLSTMClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(INPUT_SIZE, 16, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=16, hidden_size=64, batch_first=True)
        self.fc = nn.Linear(64, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 100, 11) -> (B, 11, 100)
        x = x.transpose(1, 2)
        x = self.relu(self.conv(x))
        # (B, 16, 100) -> (B, 100, 16)
        x = x.transpose(1, 2)
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


def build_model(name: str) -> nn.Module:
    if name == "lstm":
        return LSTMClassifier()
    if name == "bilstm":
        return BiLSTMClassifier()
    if name == "cnn_lstm":
        return CNNLSTMClassifier()
    raise ValueError(f"Unknown model: {name}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    t0 = time.perf_counter()
    heartbeat = max(1, len(loader) // 6)

    for step, (xb, yb) in enumerate(loader, start=1):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        batch_size = yb.size(0)
        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == yb).sum().item()
        total += batch_size

        if step % heartbeat == 0 or step == len(loader):
            log(
                f"    epoch {epoch:02d}/{total_epochs:02d} "
                f"batch {step:4d}/{len(loader):4d} "
                f"loss={total_loss / total:.6f} acc={correct / total:.2%} "
                f"({time.perf_counter() - t0:.1f}s)"
            )

    return total_loss / total, correct / total, time.perf_counter() - t0


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        loss = criterion(logits, yb)
        batch_size = yb.size(0)
        total_loss += loss.item() * batch_size
        total += batch_size
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(yb.cpu().numpy())

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    return total_loss / total, accuracy_score(targets, preds), preds, targets


@torch.no_grad()
def measure_inference_latency(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    warmup_batches: int = 5,
) -> tuple[float, float, int]:
    """Mean GPU forward latency over all full 128-window validation batches."""
    model.eval()
    timing_batches = 0
    total_ms = 0.0
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    warmup_done = 0

    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        if warmup_done < warmup_batches:
            model(xb)
            warmup_done += 1
            continue
        torch.cuda.synchronize()
        start_event.record()
        model(xb)
        end_event.record()
        torch.cuda.synchronize()
        total_ms += start_event.elapsed_time(end_event)
        timing_batches += 1

    if timing_batches == 0:
        raise RuntimeError("No full batches available for inference latency measurement.")
    ms_per_batch = total_ms / timing_batches
    return ms_per_batch, ms_per_batch / BATCH_SIZE, timing_batches


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def compute_metrics(
    targets: np.ndarray,
    preds: np.ndarray,
    val_loss: float,
) -> dict:
    labels = list(range(NUM_CLASSES))
    accuracy = accuracy_score(targets, preds)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        targets, preds, labels=labels, average="macro", zero_division=0
    )
    per_class_p, per_class_r, per_class_f1, support = precision_recall_fscore_support(
        targets, preds, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(targets, preds, labels=labels)

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(f1_score(targets, preds, labels=labels, average="weighted")),
        "val_loss": float(val_loss),
        "per_class_f1": {
            str(label): float(per_class_f1[label]) for label in labels
        },
        "per_class_precision": {
            str(label): float(per_class_p[label]) for label in labels
        },
        "per_class_recall": {
            str(label): float(per_class_r[label]) for label in labels
        },
        "per_class_support": {
            str(label): int(support[label]) for label in labels
        },
        "confusion_matrix": {
            "row_order": labels,
            "column_order": labels,
            "orientation": "rows=true label, columns=predicted label",
            "matrix": cm.astype(int).tolist(),
        },
        "n_val_samples": int(len(targets)),
    }


def run_model(
    name: str,
    data_dir: Path,
    model_dir: Path,
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> dict:
    log("")
    log("=" * 90)
    log(f"MODEL: {name}")
    log("=" * 90)

    set_seed(SEED)
    train_dataset = MemmapWindowDataset(data_dir / "X_train.npy", data_dir / "y_train.npy")
    val_dataset = MemmapWindowDataset(data_dir / "X_val.npy", data_dir / "y_val.npy")
    log(f"Train: {train_dataset.X.shape}  Val: {val_dataset.X.shape}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )
    latency_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    batches_per_epoch = len(train_loader)
    expected_batches = 359_984 // batch_size
    if batches_per_epoch != expected_batches:
        raise RuntimeError(
            f"Expected {expected_batches} train batches/epoch, got {batches_per_epoch}."
        )
    log(
        f"{len(train_dataset):,} train windows // {batch_size} = "
        f"{batches_per_epoch:,} batches/epoch x {epochs} epochs = "
        f"{batches_per_epoch * epochs:,} iterations"
    )

    model = build_model(name).to(device)
    n_params = count_parameters(model)
    log(f"Trainable parameters: {n_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history: list[dict] = []
    fit_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        log("")
        log(f"Epoch {epoch:02d}/{epochs:02d} | lr={lr:.6g}")
        epoch_start = time.perf_counter()
        train_loss, train_acc, train_seconds = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, epochs
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        epoch_seconds = time.perf_counter() - epoch_start
        scheduler.step()

        log(
            f"  EPOCH {epoch:02d}/{epochs:02d} SUMMARY | "
            f"train_loss={train_loss:.6f} train_acc={train_acc:.4%} | "
            f"val_loss={val_loss:.6f} val_acc={val_acc:.4%} | "
            f"train {train_seconds:.1f}s | elapsed {epoch_seconds:.1f}s"
        )
        history.append({
            "epoch": epoch,
            "lr": float(lr),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "train_seconds": float(train_seconds),
            "epoch_seconds": float(epoch_seconds),
        })

    training_time = time.perf_counter() - fit_start
    log("")
    log(f"{name} training finished in {training_time:.1f} s ({training_time / 60:.2f} min)")

    # Final evaluation on the held-out validation split with the final weights.
    val_loss, val_acc, preds, targets = evaluate(model, val_loader, criterion, device)
    metrics = compute_metrics(targets, preds, val_loss)
    metrics["trainable_parameters"] = int(n_params)
    metrics["training_time_seconds"] = float(training_time)
    metrics["pure_train_loop_seconds"] = float(sum(h["train_seconds"] for h in history))
    metrics["epochs"] = int(epochs)
    metrics["batches_per_epoch"] = int(batches_per_epoch)
    metrics["iterations"] = int(batches_per_epoch * epochs)

    ms_per_batch, ms_per_window, timed_batches = measure_inference_latency(
        model, latency_loader, device
    )
    metrics["inference_latency_ms_per_batch128"] = float(ms_per_batch)
    metrics["inference_latency_ms_per_window"] = float(ms_per_window)
    metrics["inference_latency_timed_batches"] = int(timed_batches)
    metrics["inference_latency_scope"] = "GPU forward pass only (CUDA events, full 128-window batches)"

    model_path = model_dir / f"{name}.pt"
    torch.save(model.state_dict(), model_path)
    metrics["model_path"] = str(model_path.resolve())

    log("")
    log(f"FINAL VALIDATION - {name}")
    log(f"  Accuracy         : {metrics['accuracy']:.4%}")
    log(f"  Macro Precision  : {metrics['macro_precision']:.4%}")
    log(f"  Macro Recall     : {metrics['macro_recall']:.4%}")
    log(f"  Macro F1         : {metrics['macro_f1']:.4%}")
    log("  Per-class F1     : " + ", ".join(
        f"{label}:{CLASS_NAMES[label]}={metrics['per_class_f1'][str(label)]:.4%}"
        for label in range(NUM_CLASSES)
    ))
    log("  Confusion matrix (rows=true, cols=pred):")
    for label, row in enumerate(metrics["confusion_matrix"]["matrix"]):
        log(f"    {label} {CLASS_NAMES[label]:<18} {row}")
    log(
        f"  Latency          : {metrics['inference_latency_ms_per_batch128']:.3f} ms/batch128 "
        f"({metrics['inference_latency_ms_per_window']:.4f} ms/window)"
    )
    log(f"  Weights          : {model_path}")

    result = {
        "metrics": metrics,
        "history": history,
        "architecture": architecture_description(name),
    }

    del model, optimizer, scheduler, criterion
    del train_loader, val_loader, latency_loader, train_dataset, val_dataset
    gc.collect()
    torch.cuda.empty_cache()
    return result


def architecture_description(name: str) -> dict:
    if name == "lstm":
        return {
            "layers": "LSTM(input_size=11, hidden_size=64, batch_first=True) -> last timestep -> Dropout(0.3) -> Linear(64, 5)",
            "dropout": 0.3,
        }
    if name == "bilstm":
        return {
            "layers": "LSTM(input_size=11, hidden_size=128, batch_first=True, bidirectional=True) -> last timestep -> Linear(256, 5)",
            "dropout": 0.0,
        }
    if name == "cnn_lstm":
        return {
            "layers": "Conv1d(11, 16, kernel_size=5, padding=2) -> ReLU -> LSTM(input_size=16, hidden_size=64, batch_first=True) -> last timestep -> Linear(64, 5)",
            "dropout": 0.0,
            "max_pooling": False,
        }
    raise ValueError(name)


def write_results(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(temp_path, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Track A paper-matched models on GPU.")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--results", type=str, default=str(DEFAULT_RESULTS))
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. Refusing to start CPU training; fix the PyTorch CUDA "
            "installation first."
        )

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    log(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | device {gpu_name} | {vram_gb:.2f} GiB")

    data_dir = Path(args.data_dir).expanduser().resolve()
    model_dir = Path(args.model_dir).expanduser().resolve()
    results_path = Path(args.results).expanduser().resolve()
    model_dir.mkdir(parents=True, exist_ok=True)

    for filename in ("X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy"):
        if not (data_dir / filename).is_file():
            raise FileNotFoundError(f"Missing dataset file: {data_dir / filename}")

    train_rows = len(np.load(data_dir / "y_train.npy", mmap_mode="r"))
    val_rows = len(np.load(data_dir / "y_val.npy", mmap_mode="r"))
    expected_batches = train_rows // args.batch_size
    log(
        f"Dataset: {data_dir}\n"
        f"  train={train_rows:,}  val={val_rows:,}  batch={args.batch_size}  "
        f"batches/epoch={expected_batches:,}  epochs={args.epochs}  "
        f"iterations={expected_batches * args.epochs:,}"
    )
    if expected_batches != 2_812 or args.epochs != 10 or args.batch_size != 128:
        log("WARNING: settings differ from the exact paper-matched 28,120-iteration configuration.")

    set_seed(args.seed)

    existing: dict = {}
    if results_path.is_file():
        try:
            with open(results_path, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
        except (json.JSONDecodeError, OSError):
            existing = {}
    models_payload = existing.get("models", {}) if isinstance(existing, dict) else {}

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "track": "A_paper_matched",
        "device": {
            "name": gpu_name,
            "vram_gib": float(vram_gb),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "dataset": {
            "directory": str(data_dir),
            "train_windows": int(train_rows),
            "val_windows": int(val_rows),
            "input_shape": [SEQ_LEN, INPUT_SIZE],
            "num_classes": NUM_CLASSES,
            "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        },
        "training_config": {
            "loss": "CrossEntropyLoss()",
            "optimizer": "Adam(lr=1e-3)",
            "scheduler": "StepLR(step_size=5, gamma=0.5)",
            "gradient_clipping": "clip_grad_norm_(model.parameters(), max_norm=1.0)",
            "batch_size": int(args.batch_size),
            "drop_last": True,
            "epochs": int(args.epochs),
            "batches_per_epoch": int(expected_batches),
            "iterations": int(expected_batches * args.epochs),
            "seed": int(args.seed),
            "dtype": "float32",
        },
        "evaluation": {
            "split": "X_val / y_val",
            "confusion_matrix_orientation": "rows=true label, columns=predicted label",
            "latency_scope": "GPU forward pass only, full batches of 128",
        },
        "models": models_payload,
    }

    for name in args.models:
        result = run_model(
            name=name,
            data_dir=data_dir,
            model_dir=model_dir,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )
        payload["models"][name] = result
        payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
        write_results(results_path, payload)
        log(f"Updated results: {results_path}")

    log("")
    log("=" * 90)
    log("ALL REQUESTED MODELS COMPLETE")
    log("=" * 90)
    log(f"Results: {results_path}")
    for name in args.models:
        metrics = payload["models"][name]["metrics"]
        log(
            f"  {name:<9} acc={metrics['accuracy']:.4%} "
            f"macro_f1={metrics['macro_f1']:.4%} "
            f"params={metrics['trainable_parameters']:,} "
            f"time={metrics['training_time_seconds'] / 60:.2f} min"
        )


if __name__ == "__main__":
    main()
