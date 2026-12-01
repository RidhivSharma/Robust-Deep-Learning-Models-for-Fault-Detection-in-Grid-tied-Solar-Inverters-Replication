"""
Track C: CNN-LSTM on TRUE fault-active intervals only.

The raw MAT recording is 100 kHz (dt = 1e-5 s) and contains long normal stretches.
This script uses the interval map produced by `src/map_fault_intervals.py` and
builds two diagnostic experiments around the exact fault-active spans:

  C1  : 100 kHz, W=100 samples = 1 ms,  S=20 samples = 0.2 ms
        random stratified 80/20 window split (overlapping windows -> leaky).

  C2  : 10 kHz (raw stream decimated by 10x, `[::10]`), W=100 = 10 ms, S=20 = 2 ms
        C2a: random stratified 80/20 window split (same leaky protocol as C1)
        C2b: strict leak-free chronological split per contiguous interval:
             first 80% of each interval -> train, last 20% -> validation,
             with a 100-sample guard gap between the two.

Classes 1-4 use their own detected fault-active intervals. Class 0 (Normal) uses
the union of those same time spans, so the operating point / ramp-up is matched.

Training is the exact paper CNN-LSTM and exact paper settings:
    Conv1d(11, 16, k=5, p=2) -> ReLU -> LSTM(16, 64) -> last timestep -> Linear(64, 5)
    CrossEntropyLoss, Adam(lr=1e-3), StepLR(step_size=5, gamma=0.5),
    gradient clipping max_norm=1.0, batch=128, 10 epochs,
    5% Gaussian noise on train only, Z-score fit on train only.

Usage
-----
    python src/map_fault_intervals.py          # first, creates interval JSON + cache
    python src/run_track_c_cnnlstm.py
    python src/run_track_c_cnnlstm.py --experiments C2a C2b
    python src/run_track_c_cnnlstm.py --experiments C1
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
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
INTERVALS_JSON = REPO_ROOT / "results" / "fault_intervals.json"
CACHE_DIR = REPO_ROOT / "data" / "processed" / "track_c"
WORK_DIR = CACHE_DIR / "windows"
MODEL_DIR = REPO_ROOT / "models" / "track_c"
RESULTS_PATH = REPO_ROOT / "results" / "track_c_results.json"

NUM_CLASSES = 5
INPUT_SIZE = 11
CLASS_NAMES = {
    0: "Normal",
    1: "SLG A-G",
    2: "SLG B-G",
    3: "SLG C-G",
    4: "Three-phase A-B-C",
}
SEED = 42
BATCH_SIZE = 128
EPOCHS = 10
NOISE_SIGMA = 0.05
WINDOW = 100
STEP = 20
GUARD_SAMPLES = 100
TRAIN_FRACTION = 0.8
EXPERIMENT_NAMES = ("C1", "C2a", "C2b")


def log(message: str = "") -> None:
    print(message, flush=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def close_memmap(array) -> None:
    try:
        array.flush()
    except (AttributeError, ValueError):
        pass
    handle = getattr(array, "_mmap", None)
    if handle is not None:
        try:
            handle.close()
        except (AttributeError, ValueError):
            pass


# ---------------------------------------------------------------------------
# Interval / window construction
# ---------------------------------------------------------------------------


def load_interval_map(path: Path) -> tuple[dict[int, list[tuple[float, float]]], dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `python src/map_fault_intervals.py` first."
        )
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    intervals: dict[int, list[tuple[float, float]]] = {}
    for label in range(1, NUM_CLASSES):
        item = payload["fault_classes"][str(label)]
        intervals[label] = [
            (float(iv["t_start_s"]), float(iv["t_end_s"])) for iv in item["intervals"]
        ]
    intervals[0] = [
        (float(iv["t_start_s"]), float(iv["t_end_s"]))
        for iv in payload["normal_match"]["class_0_matched_normal_intervals"]
    ]
    return intervals, payload


def map_time_interval(times: np.ndarray, start_s: float, end_s: float) -> tuple[int, int]:
    """Half-open sample indices [start, end) for a time interval."""
    start = int(np.searchsorted(times, start_s, side="left"))
    end = int(np.searchsorted(times, end_s, side="left"))
    return start, end


def starts_in_segment(start: int, end: int, window: int = WINDOW,
                      step: int = STEP) -> np.ndarray:
    """All inclusive window starts fully inside [start, end)."""
    last = end - window
    if last < start:
        return np.empty(0, dtype=np.int64)
    return np.arange(start, last + 1, step, dtype=np.int64)


def collect_windows(
    intervals: dict[int, list[tuple[float, float]]],
    times: np.ndarray,
    window: int = WINDOW,
    step: int = STEP,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build window starts/labels for every class, never crossing an interval edge."""
    all_starts: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    segment_details: dict[str, list[dict]] = {}

    for label in range(NUM_CLASSES):
        details: list[dict] = []
        for t_start, t_end in intervals[label]:
            start, end = map_time_interval(times, t_start, t_end)
            starts = starts_in_segment(start, end, window, step)
            if len(starts):
                all_starts.append(starts)
                all_labels.append(np.full(len(starts), label, dtype=np.int32))
            details.append({
                "t_start_s": float(t_start),
                "t_end_s": float(t_end),
                "sample_start": int(start),
                "sample_end_exclusive": int(end),
                "n_samples": int(end - start),
                "windows": int(len(starts)),
            })
        segment_details[str(label)] = details

    starts = np.concatenate(all_starts) if all_starts else np.empty(0, np.int64)
    labels = np.concatenate(all_labels) if all_labels else np.empty(0, np.int32)
    if len(starts) != len(labels):
        raise RuntimeError("Window start/label length mismatch")
    return starts, labels, segment_details


def collect_windows_leak_free(
    intervals: dict[int, list[tuple[float, float]]],
    times: np.ndarray,
    window: int = WINDOW,
    step: int = STEP,
    guard: int = GUARD_SAMPLES,
    train_fraction: float = TRAIN_FRACTION,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Per-interval chronological 80/20 split with a guard gap before validation."""
    train_starts: list[np.ndarray] = []
    train_labels: list[np.ndarray] = []
    val_starts: list[np.ndarray] = []
    val_labels: list[np.ndarray] = []
    segment_details: dict[str, list[dict]] = {}

    for label in range(NUM_CLASSES):
        details: list[dict] = []
        for index, (t_start, t_end) in enumerate(intervals[label], start=1):
            start, end = map_time_interval(times, t_start, t_end)
            n_samples = end - start
            if n_samples < window:
                details.append({
                    "segment": index, "t_start_s": float(t_start),
                    "t_end_s": float(t_end), "n_samples": int(n_samples),
                    "windows_train": 0, "windows_val": 0,
                    "note": "shorter than one window; skipped",
                })
                continue

            split = start + int(round(train_fraction * n_samples))
            split = min(split, end - window)
            train_end = split - guard

            if train_end - start < window:
                # Fall back to holding out the final window only (rare, tiny segment).
                split = max(start + window, end - window)
                train_end = split - guard

            st_train = starts_in_segment(start, train_end, window, step)
            st_val = starts_in_segment(split, end, window, step)
            if len(st_val) == 0:
                raise RuntimeError(
                    f"Class {label} interval {index}: no validation windows after split."
                )
            if len(st_train) == 0:
                raise RuntimeError(
                    f"Class {label} interval {index}: no training windows before guard."
                )

            train_starts.append(st_train)
            train_labels.append(np.full(len(st_train), label, dtype=np.int32))
            val_starts.append(st_val)
            val_labels.append(np.full(len(st_val), label, dtype=np.int32))
            details.append({
                "segment": index,
                "t_start_s": float(t_start),
                "t_end_s": float(t_end),
                "sample_start": int(start),
                "sample_end_exclusive": int(end),
                "n_samples": int(n_samples),
                "split_sample": int(split),
                "split_time_s": float(times[split]),
                "guard_samples": int(guard),
                "train_sample_range": [int(start), int(train_end)],
                "val_sample_range": [int(split), int(end)],
                "windows_train": int(len(st_train)),
                "windows_val": int(len(st_val)),
            })
        segment_details[str(label)] = details

    tr_s = np.concatenate(train_starts) if train_starts else np.empty(0, np.int64)
    tr_y = np.concatenate(train_labels) if train_labels else np.empty(0, np.int32)
    va_s = np.concatenate(val_starts) if val_starts else np.empty(0, np.int64)
    va_y = np.concatenate(val_labels) if val_labels else np.empty(0, np.int32)
    return tr_s, tr_y, va_s, va_y, segment_details


# ---------------------------------------------------------------------------
# Materialization: scaler + scaled windows (noise on train only)
# ---------------------------------------------------------------------------


def iter_window_blocks(views: dict[int, np.ndarray], starts: np.ndarray,
                       labels: np.ndarray, window: int = WINDOW,
                       chunk_windows: int = 4096):
    for offset in range(0, len(starts), chunk_windows):
        stop = min(offset + chunk_windows, len(starts))
        s = starts[offset:stop]
        y = labels[offset:stop]
        block = np.empty((len(s), window, INPUT_SIZE), dtype=np.float32)
        for label in np.unique(y):
            selected = np.flatnonzero(y == label)
            # view[label][starts] -> (m, 11, window) -> (m, window, 11)
            block[selected] = views[int(label)][s[selected]].transpose(0, 2, 1)
        yield offset, block


def fit_scaler_on_windows(views: dict[int, np.ndarray], starts: np.ndarray,
                          labels: np.ndarray, window: int = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(INPUT_SIZE, dtype=np.float64)
    total_sq = np.zeros(INPUT_SIZE, dtype=np.float64)
    count = 0
    for _, block in iter_window_blocks(views, starts, labels, window):
        values = block.astype(np.float64)
        total += values.sum(axis=(0, 1))
        total_sq += np.square(values).sum(axis=(0, 1))
        count += values.shape[0] * values.shape[1]
    mean = total / count
    variance = total_sq / count - mean * mean
    std = np.sqrt(np.maximum(variance, 0.0))
    if np.any(std <= 0) or not np.all(np.isfinite(std)):
        raise RuntimeError(f"Invalid scaler std: {std}")
    return mean, std


def materialize_windows(path: Path, views: dict[int, np.ndarray], starts: np.ndarray,
                        labels: np.ndarray, mean: np.ndarray, std: np.ndarray,
                        rng: np.random.Generator | None = None,
                        noise_sigma: float = NOISE_SIGMA,
                        window: int = WINDOW) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    X = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32,
        shape=(len(starts), window, INPUT_SIZE),
    )
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    for offset, block in iter_window_blocks(views, starts, labels, window):
        block -= mean32
        block /= std32
        if rng is not None:
            noise = rng.standard_normal(block.shape, dtype=np.float32)
            noise *= noise_sigma
            block += noise
        X[offset:offset + len(block)] = block
    close_memmap(X)
    del X
    return {
        "path": str(path),
        "shape": [int(len(starts)), int(window), int(INPUT_SIZE)],
        "bytes": int(path.stat().st_size),
    }


class MemmapWindowDataset(Dataset):
    def __init__(self, x_path: Path, y_path: Path):
        self.X = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path)
        if len(self.X) != len(self.y):
            raise ValueError(f"X/y length mismatch: {len(self.X)} vs {len(self.y)}")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int):
        window = np.array(self.X[index], dtype=np.float32, copy=True)
        return torch.from_numpy(window), torch.tensor(int(self.y[index]), dtype=torch.long)


# ---------------------------------------------------------------------------
# Exact paper CNN-LSTM
# ---------------------------------------------------------------------------


class CNNLSTMClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(INPUT_SIZE, 16, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(input_size=16, hidden_size=64, batch_first=True)
        self.fc = nn.Linear(64, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)                 # (B, 11, W)
        x = self.relu(self.conv(x))           # (B, 16, W)
        x = x.transpose(1, 2)                 # (B, W, 16)
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module,
             device: torch.device) -> tuple[float, np.ndarray, np.ndarray]:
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
        total_loss += loss.item() * yb.size(0)
        total += yb.size(0)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(yb.cpu().numpy())
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    return total_loss / total, preds, targets


def compute_metrics(targets: np.ndarray, preds: np.ndarray, val_loss: float) -> dict:
    labels = list(range(NUM_CLASSES))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        targets, preds, labels=labels, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, support = precision_recall_fscore_support(
        targets, preds, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(targets, preds, labels=labels)
    return {
        "accuracy": float(accuracy_score(targets, preds)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(f1_score(targets, preds, labels=labels, average="weighted")),
        "val_loss": float(val_loss),
        "per_class_f1": {str(i): float(per_f1[i]) for i in labels},
        "per_class_precision": {str(i): float(per_p[i]) for i in labels},
        "per_class_recall": {str(i): float(per_r[i]) for i in labels},
        "per_class_support": {str(i): int(support[i]) for i in labels},
        "confusion_matrix": {
            "row_order": labels,
            "column_order": labels,
            "orientation": "rows=true label, columns=predicted label",
            "matrix": cm.astype(int).tolist(),
        },
        "n_val_samples": int(len(targets)),
    }


def class_counts(labels: np.ndarray) -> dict[str, int]:
    return {str(i): int((labels == i).sum()) for i in range(NUM_CLASSES)}


# ---------------------------------------------------------------------------
# One experiment
# ---------------------------------------------------------------------------


def run_experiment(
    name: str,
    config: dict,
    views: dict[int, np.ndarray],
    train_starts: np.ndarray,
    train_labels: np.ndarray,
    val_starts: np.ndarray,
    val_labels: np.ndarray,
    segment_details: dict,
    device: torch.device,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> dict:
    log("")
    log("=" * 96)
    log(f"EXPERIMENT {name}: {config['label']}")
    log("=" * 96)
    log(f"  train windows={len(train_starts):,}  val windows={len(val_starts):,}")
    log(f"  train class counts={class_counts(train_labels)}")
    log(f"  val   class counts={class_counts(val_labels)}")

    if len(train_starts) < batch_size:
        raise RuntimeError(f"{name}: fewer than one batch of training windows.")

    set_seed(SEED)
    train_path = WORK_DIR / f"{name}_X_train.npy"
    val_path = WORK_DIR / f"{name}_X_val.npy"
    y_train_path = WORK_DIR / f"{name}_y_train.npy"
    y_val_path = WORK_DIR / f"{name}_y_val.npy"

    log("  Fitting Z-score on train windows only...")
    mean, std = fit_scaler_on_windows(views, train_starts, train_labels, WINDOW)
    log("    " + "  ".join(
        f"{feature}:{mu:.4g}/{sigma:.4g}"
        for feature, mu, sigma in zip(
            ["Va", "Vb", "Vc", "Ia", "Ib", "Ic", "Id", "Iq", "P", "Q", "THD"],
            mean, std,
        )
    ))

    log("  Materializing scaled windows (5% Gaussian noise on train only)...")
    t0 = time.time()
    train_meta = materialize_windows(
        train_path, views, train_starts, train_labels, mean, std,
        rng=np.random.default_rng(SEED), noise_sigma=NOISE_SIGMA,
    )
    val_meta = materialize_windows(
        val_path, views, val_starts, val_labels, mean, std, rng=None,
    )
    np.save(y_train_path, train_labels.astype(np.int32, copy=False))
    np.save(y_val_path, val_labels.astype(np.int32, copy=False))
    log(f"    written in {time.time() - t0:.1f} s: train={train_meta['bytes'] / 1e6:.1f} MB, "
        f"val={val_meta['bytes'] / 1e6:.1f} MB")

    train_dataset = MemmapWindowDataset(train_path, y_train_path)
    val_dataset = MemmapWindowDataset(val_path, y_val_path)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=0, pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, drop_last=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    model = CNNLSTMClassifier().to(device)
    params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    log(f"  Model parameters: {params:,}")
    log(f"  {len(train_dataset):,} train // {batch_size} = {len(train_loader):,} "
        f"batches/epoch x {epochs} epochs = {len(train_loader) * epochs:,} iterations")

    history: list[dict] = []
    fit_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        epoch_start = time.perf_counter()
        heartbeat = max(1, len(train_loader) // 6)

        for step, (xb, yb) in enumerate(train_loader, start=1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * yb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += yb.size(0)

            if step % heartbeat == 0 or step == len(train_loader):
                log(f"    {name} epoch {epoch:02d}/{epochs:02d} "
                    f"batch {step:4d}/{len(train_loader):4d} "
                    f"loss={total_loss / total:.6f} acc={correct / total:.2%} "
                    f"({time.perf_counter() - epoch_start:.1f}s)")

        train_loss = total_loss / total
        train_acc = correct / total
        val_loss_full, val_preds, val_targets = evaluate(
            model, val_loader, criterion, device
        )
        val_acc = accuracy_score(val_targets, val_preds)
        scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_start
        historical = {
            "epoch": epoch,
            "lr": float(lr),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val_loss_full),
            "val_acc": float(val_acc),
            "epoch_seconds": float(epoch_seconds),
        }
        history.append(historical)
        log(f"  EPOCH {epoch:02d}/{epochs:02d} | train_loss={train_loss:.6f} "
            f"train_acc={train_acc:.4%} | val_loss={val_loss_full:.6f} "
            f"val_acc={val_acc:.4%} | {epoch_seconds:.1f}s")

    training_seconds = time.perf_counter() - fit_start

    final_loss, preds, targets = evaluate(model, val_loader, criterion, device)
    metrics = compute_metrics(targets, preds, final_loss)
    metrics["trainable_parameters"] = int(params)
    metrics["training_time_seconds"] = float(training_seconds)
    metrics["epochs"] = int(epochs)
    metrics["batches_per_epoch"] = int(len(train_loader))
    metrics["iterations"] = int(len(train_loader) * epochs)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / f"{name}.pt"
    torch.save(model.state_dict(), model_path)

    log("")
    log(f"FINAL VALIDATION - {name}")
    log(f"  Accuracy        : {metrics['accuracy']:.4%}")
    log(f"  Macro F1        : {metrics['macro_f1']:.4%}")
    log("  Per-class F1    : " + ", ".join(
        f"{label}:{CLASS_NAMES[label]}={metrics['per_class_f1'][str(label)]:.4%}"
        for label in range(NUM_CLASSES)
    ))
    log("  Confusion matrix (rows=true, cols=pred):")
    for label, row in enumerate(metrics["confusion_matrix"]["matrix"]):
        log(f"    {label} {CLASS_NAMES[label]:<18} {row}")

    result = {
        "label": config["label"],
        "config": config,
        "window_counts": {
            "total": int(len(train_starts) + len(val_starts)),
            "train": int(len(train_starts)),
            "val": int(len(val_starts)),
            "train_per_class": class_counts(train_labels),
            "val_per_class": class_counts(val_labels),
            "all_per_class": {
                str(i): int(class_counts(train_labels)[str(i)] + class_counts(val_labels)[str(i)])
                for i in range(NUM_CLASSES)
            },
        },
        "segments": segment_details,
        "normalization": {
            "fit_on": "train windows only",
            "mean": {name: float(v) for name, v in zip(
                ["Va", "Vb", "Vc", "Ia", "Ib", "Ic", "Id", "Iq", "P", "Q", "THD"],
                mean,
            )},
            "std": {name: float(v) for name, v in zip(
                ["Va", "Vb", "Vc", "Ia", "Ib", "Ic", "Id", "Iq", "P", "Q", "THD"],
                std,
            )},
        },
        "noise": {
            "distribution": "Gaussian",
            "sigma": NOISE_SIGMA,
            "applied_to": "train windows only, after z-scoring",
        },
        "training": {
            "loss": "CrossEntropyLoss()",
            "optimizer": "Adam(lr=1e-3)",
            "scheduler": "StepLR(step_size=5, gamma=0.5)",
            "gradient_clipping": "clip_grad_norm_(max_norm=1.0)",
            "batch_size": int(batch_size),
            "drop_last": True,
            "epochs": int(epochs),
        },
        "architecture": {
            "layers": "Conv1d(11,16,k=5,p=2) -> ReLU -> LSTM(16,64) -> last timestep -> Linear(64,5)",
            "dropout": 0.0,
            "parameters": int(params),
        },
        "metrics": metrics,
        "history": history,
        "model_path": str(model_path.resolve()),
        "arrays": {
            "train": train_meta,
            "val": val_meta,
            "y_train": str(y_train_path),
            "y_val": str(y_val_path),
        },
    }

    del model, optimizer, scheduler, criterion
    del train_loader, val_loader, train_dataset, val_dataset
    gc.collect()
    torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def write_results(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(temp_path, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track C CNN-LSTM on true fault-active intervals.")
    parser.add_argument("--experiments", nargs="+", default=list(EXPERIMENT_NAMES),
                        choices=EXPERIMENT_NAMES)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; refusing CPU training.")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    log(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | "
        f"{gpu_name} | {vram_gb:.2f} GiB")

    t_all = time.time()
    intervals, interval_payload = load_interval_map(INTERVALS_JSON)
    time_path = CACHE_DIR / "time.npy"
    streams_path = CACHE_DIR / "class_streams.npy"
    if not time_path.is_file() or not streams_path.is_file():
        raise FileNotFoundError(
            "Missing cached streams. Run `python src/map_fault_intervals.py` first."
        )
    times = np.load(time_path)
    streams = np.load(streams_path, mmap_mode="r")
    if streams.shape != (NUM_CLASSES, len(times), INPUT_SIZE):
        raise RuntimeError(f"Unexpected cached stream shape: {streams.shape}")

    log("")
    log("Fault-active intervals used:")
    for label in range(NUM_CLASSES):
        log(f"  class {label} ({CLASS_NAMES[label]}): " + ", ".join(
            f"[{a:.5f}, {b:.5f}] s" for a, b in intervals[label]
        ))

    # C1 uses the full 100 kHz streams.
    c1_starts, c1_labels, c1_segments = collect_windows(intervals, times, WINDOW, STEP)
    log("")
    log(f"C1 window pool: {len(c1_starts):,} windows at 100 kHz "
        f"(W=100=1 ms, S=20=0.2 ms)")
    log(f"  per class: {class_counts(c1_labels)}")
    c1_train_idx, c1_val_idx = train_test_split(
        np.arange(len(c1_starts)), test_size=0.2, random_state=SEED,
        stratify=c1_labels, shuffle=True,
    )

    # C2 uses every 10th sample -> 10 kHz.
    times10 = times[::10]
    streams10 = np.ascontiguousarray(streams[:, ::10, :])
    c2_starts, c2_labels, c2_segments = collect_windows(intervals, times10, WINDOW, STEP)
    log("")
    log(f"C2 window pool: {len(c2_starts):,} windows at 10 kHz "
        f"(W=100=10 ms, S=20=2 ms)")
    log(f"  per class: {class_counts(c2_labels)}")
    c2_train_idx, c2_val_idx = train_test_split(
        np.arange(len(c2_starts)), test_size=0.2, random_state=SEED,
        stratify=c2_labels, shuffle=True,
    )

    c2b_train_starts, c2b_train_labels, c2b_val_starts, c2b_val_labels, c2b_segments = (
        collect_windows_leak_free(intervals, times10, WINDOW, STEP, GUARD_SAMPLES)
    )
    log("")
    log(f"C2b leak-free pool: train={len(c2b_train_starts):,} "
        f"val={len(c2b_val_starts):,}")
    log(f"  train per class: {class_counts(c2b_train_labels)}")
    log(f"  val   per class: {class_counts(c2b_val_labels)}")

    views_full = {
        label: sliding_window_view(streams[label], WINDOW, axis=0)
        for label in range(NUM_CLASSES)
    }
    views_10k = {
        label: sliding_window_view(streams10[label], WINDOW, axis=0)
        for label in range(NUM_CLASSES)
    }

    base_config = {
        "window": WINDOW,
        "step": STEP,
        "window_samples": WINDOW,
        "step_samples": STEP,
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "noise_sigma": NOISE_SIGMA,
        "seed": SEED,
        "num_classes": NUM_CLASSES,
        "input_features": ["Va", "Vb", "Vc", "Ia", "Ib", "Ic", "Id", "Iq", "P", "Q", "THD"],
    }
    configs = {
        "C1": {
            **base_config,
            "label": "100 kHz, W=100 (1 ms), S=20 (0.2 ms), random stratified 80/20",
            "sampling_rate_hz": 100_000,
            "decimation": 1,
            "window_ms": 1.0,
            "step_ms": 0.2,
            "split": "random stratified 80/20 over windows",
            "leak_free": False,
        },
        "C2a": {
            **base_config,
            "label": "10 kHz (decimate 10x), W=100 (10 ms), S=20 (2 ms), random stratified 80/20",
            "sampling_rate_hz": 10_000,
            "decimation": 10,
            "window_ms": 10.0,
            "step_ms": 2.0,
            "split": "random stratified 80/20 over windows",
            "leak_free": False,
        },
        "C2b": {
            **base_config,
            "label": "10 kHz (decimate 10x), W=100 (10 ms), S=20 (2 ms), per-interval chronological 80/20 with 100-sample guard",
            "sampling_rate_hz": 10_000,
            "decimation": 10,
            "window_ms": 10.0,
            "step_ms": 2.0,
            "split": "per contiguous interval: first 80% train, last 20% val, 100-sample guard",
            "leak_free": True,
            "guard_samples": GUARD_SAMPLES,
        },
    }

    existing: dict = {}
    if RESULTS_PATH.is_file():
        try:
            with open(RESULTS_PATH, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
        except (json.JSONDecodeError, OSError):
            existing = {}
    experiments_payload = existing.get("experiments", {}) if isinstance(existing, dict) else {}

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "track": "C_true_fault_active",
        "device": {
            "name": gpu_name,
            "vram_gib": float(vram_gb),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "source": {
            "mat_path": interval_payload.get("mat_path"),
            "interval_map": str(INTERVALS_JSON),
            "cached_streams": str(streams_path),
            "cache_time": str(time_path),
        },
        "fault_intervals": {
            str(label): {
                "class_name": CLASS_NAMES[label],
                "intervals": [{"t_start_s": a, "t_end_s": b} for a, b in intervals[label]],
            }
            for label in range(NUM_CLASSES)
        },
        "dataset_pools": {
            "C1": {"windows": int(len(c1_starts)), "per_class": class_counts(c1_labels),
                   "segments": c1_segments},
            "C2": {"windows": int(len(c2_starts)), "per_class": class_counts(c2_labels),
                   "segments": c2_segments},
            "C2b": {"train_windows": int(len(c2b_train_starts)),
                    "val_windows": int(len(c2b_val_starts)),
                    "train_per_class": class_counts(c2b_train_labels),
                    "val_per_class": class_counts(c2b_val_labels),
                    "segments": c2b_segments},
        },
        "experiments": experiments_payload,
    }

    for name in args.experiments:
        if name == "C1":
            result = run_experiment(
                name, configs[name], views_full,
                c1_starts[c1_train_idx], c1_labels[c1_train_idx],
                c1_starts[c1_val_idx], c1_labels[c1_val_idx],
                c1_segments, device, args.epochs, args.batch_size,
            )
        elif name == "C2a":
            result = run_experiment(
                name, configs[name], views_10k,
                c2_starts[c2_train_idx], c2_labels[c2_train_idx],
                c2_starts[c2_val_idx], c2_labels[c2_val_idx],
                c2_segments, device, args.epochs, args.batch_size,
            )
        elif name == "C2b":
            result = run_experiment(
                name, configs[name], views_10k,
                c2b_train_starts, c2b_train_labels,
                c2b_val_starts, c2b_val_labels,
                c2b_segments, device, args.epochs, args.batch_size,
            )
        else:
            raise ValueError(name)

        payload["experiments"][name] = result
        payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
        write_results(RESULTS_PATH, payload)
        log(f"Updated results: {RESULTS_PATH}")

    log("")
    log("=" * 96)
    log("TRACK C SUMMARY")
    log("=" * 96)
    for name in args.experiments:
        metrics = payload["experiments"][name]["metrics"]
        counts = payload["experiments"][name]["window_counts"]
        log(f"  {name:<4} acc={metrics['accuracy']:.4%} "
            f"macro_f1={metrics['macro_f1']:.4%} "
            f"train={counts['train']:,} val={counts['val']:,} "
            f"time={metrics['training_time_seconds'] / 60:.2f} min")
    log(f"Results: {RESULTS_PATH}")
    log(f"Total elapsed: {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
