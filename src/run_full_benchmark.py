"""
Full 3-model benchmark on the TRUE fault-active 10 kHz benchmark (C2a / C2b).

This script closes the loop on the paper-vs-benchmark comparison:

  C2a : 10 kHz active windows, W=100 (10 ms), S=20 (2 ms),
        random stratified 80/20 window split -> 100% train/val overlap (leaky).
        Directly comparable to the paper's random-window protocol.

  C2b : same active windows, but strict leak-free chronological split per
        contiguous fault interval: first 80% train / last 20% validation with a
        100-sample guard gap -> 0% overlap.  This is the defensible benchmark.

For BOTH protocols the exact paper architectures from
`src/train_paper_models.py` are trained with the exact paper settings:
    CrossEntropyLoss, Adam(lr=1e-3), StepLR(step_size=5, gamma=0.5),
    clip_grad_norm_(max_norm=1.0), batch=128, 10 epochs, seed=42,
    Z-score fit on train windows only, 5% Gaussian noise on train only.

Outputs
-------
models/final/c2a/{lstm,bilstm,cnn_lstm}.pt
models/final/c2b/{lstm,bilstm,cnn_lstm}.pt
results/final_benchmark_results.json
    Clean validation metrics, per-class F1, confusion matrices, parameters,
    training time, GPU latency, leakage audit, and the 0-20% C2b noise sweep.

Usage
-----
    python src/run_full_benchmark.py
    python src/run_full_benchmark.py --protocols c2b --models cnn_lstm
    python src/run_full_benchmark.py --epochs 10 --batch-size 128

The window / split / materialization helpers are imported from
`src/run_track_c_cnnlstm.py` so the C2a and C2b arrays are byte-identical to
the previously published Track C benchmark.  The array comparison is logged
at build time.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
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
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Exact paper architectures + training/evaluation utilities.
from train_paper_models import (  # noqa: E402
    BATCH_SIZE,
    CLASS_NAMES,
    EPOCHS,
    INPUT_SIZE,
    NUM_CLASSES,
    SEED,
    SEQ_LEN,
    MemmapWindowDataset,
    architecture_description,
    build_model,
    compute_metrics,
    count_parameters,
    evaluate,
    measure_inference_latency,
    set_seed,
    train_one_epoch,
)

# Exact window construction / split / materialization used by Track C.
from run_track_c_cnnlstm import (  # noqa: E402
    collect_windows,
    collect_windows_leak_free,
    fit_scaler_on_windows,
    load_interval_map,
    materialize_windows,
)

INTERVALS_JSON = REPO_ROOT / "results" / "fault_intervals.json"
CACHE_DIR = REPO_ROOT / "data" / "processed" / "track_c"
BENCH_DATA_DIR = CACHE_DIR / "final_benchmark"
MODEL_ROOT = REPO_ROOT / "models" / "final"
RESULTS_PATH = REPO_ROOT / "results" / "final_benchmark_results.json"

WINDOW = 100
STEP = 20
GUARD_SAMPLES = 100
TRAIN_FRACTION = 0.8
TRAIN_NOISE_SIGMA = 0.05
PROTOCOLS = ("c2a", "c2b")
MODEL_NAMES = ("lstm", "bilstm", "cnn_lstm")
NOISE_LEVELS = (0.00, 0.05, 0.10, 0.15, 0.20)

# Window counts of the published Track C benchmark.  These are asserted so a
# silent interval-map change cannot quietly produce a different benchmark.
EXPECTED_WINDOW_COUNTS = {
    "c2a": {"train": 15_709, "val": 3_928},
    "c2b": {"train": 15_632, "val": 3_885},
}

# Values reported in the IEEE GreenTech 2026 paper / README.
PAPER_REFERENCE = {
    "lstm": {
        "accuracy": 0.8385,
        "macro_precision": 0.8420,
        "macro_recall": 0.8385,
        "macro_f1": 0.8390,
    },
    "bilstm": {
        "accuracy": 0.9852,
        "macro_precision": 0.9860,
        "macro_recall": 0.9852,
        "macro_f1": 0.9855,
    },
    "cnn_lstm": {
        "accuracy": 0.9901,
        "macro_precision": 0.9914,
        "macro_recall": 0.9901,
        "macro_f1": 0.9907,
    },
}

FEATURE_NAMES = ["Va", "Vb", "Vc", "Ia", "Ib", "Ic", "Id", "Iq", "P", "Q", "THD"]


def log(message: str = "") -> None:
    print(message, flush=True)


def write_results(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(temp_path, path)


def class_counts(labels: np.ndarray) -> dict[str, int]:
    return {str(i): int((labels == i).sum()) for i in range(NUM_CLASSES)}


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def check_reference_arrays(protocol: str, train_path: Path, val_path: Path) -> dict:
    """Compare freshly materialized arrays with the frozen Track C arrays."""
    prefix = protocol.upper()
    reference_dir = CACHE_DIR / "windows"
    report: dict = {}
    for split, new_path in (("train", train_path), ("val", val_path)):
        ref_path = reference_dir / f"{prefix}_X_{split}.npy"
        if not ref_path.is_file():
            report[split] = {"reference": str(ref_path), "checked": False}
            continue
        ref = np.load(ref_path, mmap_mode="r")
        new = np.load(new_path, mmap_mode="r")
        checked = ref.shape == new.shape
        identical = bool(checked and np.array_equal(np.asarray(ref), np.asarray(new)))
        report[split] = {
            "reference": str(ref_path),
            "checked": bool(checked),
            "shape_reference": [int(v) for v in ref.shape],
            "shape_new": [int(v) for v in new.shape],
            "byte_identical": identical,
        }
        log(
            f"    reference check ({split}): shape={tuple(new.shape)} "
            f"byte-identical={identical}"
        )
        del ref, new
    return report


def leakage_audit(
    train_starts: np.ndarray,
    train_labels: np.ndarray,
    val_starts: np.ndarray,
    val_labels: np.ndarray,
    window: int = WINDOW,
) -> dict:
    """Count validation windows whose 100-sample span overlaps a train window.

    Two windows overlap when their start indices differ by less than W=100
    samples (identical definition to `results/track_c_results.json`).
    """
    per_class: dict[str, dict] = {}
    total_val = 0
    total_overlap = 0
    for label in range(NUM_CLASSES):
        train_c = np.sort(train_starts[train_labels == label])
        val_c = np.sort(val_starts[val_labels == label])
        if len(train_c) == 0 or len(val_c) == 0:
            per_class[str(label)] = {
                "val_windows": int(len(val_c)),
                "overlapping_train_windows": 0,
                "overlap_pct": 0.0,
                "min_start_gap_samples": None,
            }
            continue
        right = np.searchsorted(train_c, val_c).clip(0, len(train_c) - 1)
        left = (right - 1).clip(0, len(train_c) - 1)
        min_gap = np.minimum(
            np.abs(val_c - train_c[left]), np.abs(val_c - train_c[right])
        )
        overlap = int((min_gap < window).sum())
        per_class[str(label)] = {
            "val_windows": int(len(val_c)),
            "overlapping_train_windows": overlap,
            "overlap_pct": float(100.0 * overlap / len(val_c)),
            "min_start_gap_samples": int(min_gap.min()),
        }
        total_val += int(len(val_c))
        total_overlap += overlap
    return {
        "definition": (
            "a validation window overlaps a training window when their start "
            f"indices differ by less than W={window} samples"
        ),
        "per_class": per_class,
        "total_val_windows": int(total_val),
        "total_overlapping": int(total_overlap),
        "overall_overlap_pct": float(100.0 * total_overlap / total_val) if total_val else 0.0,
    }


def build_protocol_data(
    protocol: str,
    intervals: dict[int, list[tuple[float, float]]],
    views: dict[int, np.ndarray],
    times10: np.ndarray,
    seed: int,
    verify_reference: bool = True,
) -> dict:
    log("")
    log("=" * 96)
    log(f"BUILDING PROTOCOL {protocol.upper()}")
    log("=" * 96)

    if protocol == "c2a":
        starts, labels, segments = collect_windows(intervals, times10, WINDOW, STEP)
        train_idx, val_idx = train_test_split(
            np.arange(len(starts)),
            test_size=0.2,
            random_state=seed,
            stratify=labels,
            shuffle=True,
        )
        train_starts, train_labels = starts[train_idx], labels[train_idx]
        val_starts, val_labels = starts[val_idx], labels[val_idx]
        split_description = (
            "random stratified 80/20 over windows (100% overlap; paper-matched protocol)"
        )
        leak_free = False
        label = "C2a: 10 kHz, W=100 (10 ms), S=20 (2 ms), random stratified 80/20"
    elif protocol == "c2b":
        (
            train_starts,
            train_labels,
            val_starts,
            val_labels,
            segments,
        ) = collect_windows_leak_free(
            intervals,
            times10,
            WINDOW,
            STEP,
            GUARD_SAMPLES,
            TRAIN_FRACTION,
        )
        split_description = (
            "per contiguous interval: first 80% train, last 20% validation, "
            "100-sample guard gap (0% overlap)"
        )
        leak_free = True
        label = (
            "C2b: 10 kHz, W=100 (10 ms), S=20 (2 ms), per-interval chronological "
            "80/20 + 100-sample guard"
        )
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    log(f"  {label}")
    log(
        f"  train windows={len(train_starts):,}  val windows={len(val_starts):,}"
    )
    log(f"  train per class={class_counts(train_labels)}")
    log(f"  val   per class={class_counts(val_labels)}")

    expected = EXPECTED_WINDOW_COUNTS[protocol]
    if (len(train_starts), len(val_starts)) != (
        expected["train"],
        expected["val"],
    ):
        raise RuntimeError(
            f"{protocol.upper()} window counts changed: got "
            f"train={len(train_starts):,}, val={len(val_starts):,}; expected "
            f"train={expected['train']:,}, val={expected['val']:,}. "
            "Re-run src/map_fault_intervals.py only if the interval map changed "
            "intentionally."
        )

    out_dir = BENCH_DATA_DIR / protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "X_train.npy"
    val_path = out_dir / "X_val.npy"
    y_train_path = out_dir / "y_train.npy"
    y_val_path = out_dir / "y_val.npy"

    log("  Fitting Z-score on train windows only...")
    mean, std = fit_scaler_on_windows(views, train_starts, train_labels, WINDOW)
    for feature, mu, sigma in zip(FEATURE_NAMES, mean, std):
        log(f"    {feature:>4}: mean={mu: .6g}  std={sigma:.6g}")

    log("  Materializing scaled windows (5% Gaussian noise on train only)...")
    t0 = time.time()
    train_meta = materialize_windows(
        train_path,
        views,
        train_starts,
        train_labels,
        mean,
        std,
        rng=np.random.default_rng(seed),
        noise_sigma=TRAIN_NOISE_SIGMA,
        window=WINDOW,
    )
    val_meta = materialize_windows(
        val_path,
        views,
        val_starts,
        val_labels,
        mean,
        std,
        rng=None,
        window=WINDOW,
    )
    np.save(y_train_path, train_labels.astype(np.int32, copy=False))
    np.save(y_val_path, val_labels.astype(np.int32, copy=False))
    log(
        f"    written in {time.time() - t0:.1f} s | "
        f"train={train_meta['bytes'] / 1e6:.1f} MB  val={val_meta['bytes'] / 1e6:.1f} MB"
    )

    reference_check = {"skipped": True}
    if verify_reference:
        log("  Comparing against the frozen Track C arrays...")
        reference_check = check_reference_arrays(protocol, train_path, val_path)
        for split, item in reference_check.items():
            if isinstance(item, dict) and item.get("checked") and not item.get("byte_identical"):
                log(
                    f"  WARNING: {protocol.upper()} {split} arrays differ from the "
                    "frozen Track C arrays. Metrics may not match the earlier run."
                )

    audit = leakage_audit(train_starts, train_labels, val_starts, val_labels)
    log(
        f"  Leakage audit: {audit['total_overlapping']:,} / "
        f"{audit['total_val_windows']:,} val windows overlap train "
        f"({audit['overall_overlap_pct']:.2f}%), "
        f"min start gap={min(v['min_start_gap_samples'] for v in audit['per_class'].values() if v['min_start_gap_samples'] is not None)} samples"
    )

    return {
        "protocol": protocol,
        "label": label,
        "split": split_description,
        "leak_free": bool(leak_free),
        "window_samples": WINDOW,
        "step_samples": STEP,
        "window_ms": 10.0,
        "step_ms": 2.0,
        "train_windows": int(len(train_starts)),
        "val_windows": int(len(val_starts)),
        "train_per_class": class_counts(train_labels),
        "val_per_class": class_counts(val_labels),
        "segments": segments,
        "normalization": {
            "fit_on": "training windows only (per-feature over windows and timesteps)",
            "mean": {name: float(v) for name, v in zip(FEATURE_NAMES, mean)},
            "std": {name: float(v) for name, v in zip(FEATURE_NAMES, std)},
        },
        "noise": {
            "distribution": "Gaussian",
            "mean": 0.0,
            "sigma": TRAIN_NOISE_SIGMA,
            "seed": int(seed),
            "applied_to": "training windows only, after z-scoring",
        },
        "leakage_audit": audit,
        "reference_array_check": reference_check,
        "arrays": {
            "train": train_meta,
            "val": val_meta,
            "y_train": str(y_train_path),
            "y_val": str(y_val_path),
        },
    }


# ---------------------------------------------------------------------------
# Noise robustness
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_array(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(
            np.ascontiguousarray(X[start:start + batch_size], dtype=np.float32)
        ).to(device, non_blocking=True)
        predictions.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(predictions)


def noise_robustness(
    model: nn.Module,
    X_val: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
    levels: tuple[float, ...] = NOISE_LEVELS,
    seed: int = SEED,
) -> dict:
    """Evaluate a trained model on C2b validation data with additive noise.

    Noise is zero-mean Gaussian added to the z-scored features.  Each noise
    level gets its own deterministic RNG (seed=42), and every model sees the
    same noise realisation at a given sigma.
    """
    records: list[dict] = []
    labels = list(range(NUM_CLASSES))
    for sigma in levels:
        if sigma == 0.0:
            X_corrupted = X_val
        else:
            rng = np.random.default_rng(seed)
            noise = rng.standard_normal(X_val.shape, dtype=np.float32)
            noise *= np.float32(sigma)
            X_corrupted = X_val + noise

        preds = predict_array(model, X_corrupted, device)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            y_val, preds, labels=labels, average="macro", zero_division=0
        )
        _, _, per_class_f1, support = precision_recall_fscore_support(
            y_val, preds, labels=labels, average=None, zero_division=0
        )
        cm = confusion_matrix(y_val, preds, labels=labels)
        record = {
            "sigma": float(sigma),
            "noise_percent": float(100.0 * sigma),
            "accuracy": float(accuracy_score(y_val, preds)),
            "macro_f1": float(macro_f1),
            "macro_precision": float(macro_p),
            "macro_recall": float(macro_r),
            "per_class_f1": {
                str(i): float(per_class_f1[i]) for i in labels
            },
            "per_class_support": {
                str(i): int(support[i]) for i in labels
            },
            "confusion_matrix": cm.astype(int).tolist(),
            "n_val_samples": int(len(y_val)),
        }
        records.append(record)
        log(
            f"    noise {record['noise_percent']:>4.0f}% | "
            f"acc={record['accuracy']:.4%}  macro_f1={record['macro_f1']:.4%}"
        )
        del X_corrupted
    return {
        "distribution": "Gaussian",
        "mean": 0.0,
        "applied_to": "C2b X_val, z-scored features, clean (non-augmented) validation set",
        "seed": int(seed),
        "levels": records,
    }


# ---------------------------------------------------------------------------
# One model
# ---------------------------------------------------------------------------


def train_one_model(
    name: str,
    protocol: str,
    dataset: dict,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    c2b_val: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    log("")
    log("-" * 96)
    log(f"MODEL {name} | {protocol.upper()} | {dataset['label']}")
    log("-" * 96)

    set_seed(seed)

    train_dataset = MemmapWindowDataset(
        Path(dataset["arrays"]["train"]["path"]),
        Path(dataset["arrays"]["y_train"]),
    )
    val_dataset = MemmapWindowDataset(
        Path(dataset["arrays"]["val"]["path"]),
        Path(dataset["arrays"]["y_val"]),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        generator=torch.Generator().manual_seed(seed),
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

    model = build_model(name).to(device)
    n_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    log(
        f"  train={len(train_dataset):,}  val={len(val_dataset):,}  "
        f"params={n_params:,}  batch={batch_size}  epochs={epochs}"
    )
    log(
        f"  {len(train_dataset):,} // {batch_size} = {len(train_loader):,} "
        f"batches/epoch x {epochs} epochs = {len(train_loader) * epochs:,} iterations"
    )

    history: list[dict] = []
    fit_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        log("")
        log(f"  Epoch {epoch:02d}/{epochs:02d} | lr={lr:.6g}")
        epoch_start = time.perf_counter()
        train_loss, train_acc, train_seconds = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, epochs
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        epoch_seconds = time.perf_counter() - epoch_start
        log(
            f"  EPOCH {epoch:02d}/{epochs:02d} SUMMARY | "
            f"train_loss={train_loss:.6f} train_acc={train_acc:.4%} | "
            f"val_loss={val_loss:.6f} val_acc={val_acc:.4%} | "
            f"{epoch_seconds:.1f}s"
        )
        history.append({
            "epoch": int(epoch),
            "lr": float(lr),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "train_seconds": float(train_seconds),
            "epoch_seconds": float(epoch_seconds),
        })

    training_time = time.perf_counter() - fit_start

    final_loss, _, preds, targets = evaluate(model, val_loader, criterion, device)
    metrics = compute_metrics(targets, preds, final_loss)
    metrics["trainable_parameters"] = int(n_params)
    metrics["training_time_seconds"] = float(training_time)
    metrics["pure_train_loop_seconds"] = float(
        sum(item["train_seconds"] for item in history)
    )
    metrics["epochs"] = int(epochs)
    metrics["batches_per_epoch"] = int(len(train_loader))
    metrics["iterations"] = int(len(train_loader) * epochs)
    metrics["loss"] = "CrossEntropyLoss()"
    metrics["optimizer"] = "Adam(lr=1e-3)"
    metrics["scheduler"] = "StepLR(step_size=5, gamma=0.5)"
    metrics["gradient_clipping"] = "clip_grad_norm_(max_norm=1.0)"
    metrics["batch_size"] = int(batch_size)
    metrics["seed"] = int(seed)

    ms_per_batch, ms_per_window, timed_batches = measure_inference_latency(
        model, latency_loader, device
    )
    metrics["inference_latency_ms_per_batch128"] = float(ms_per_batch)
    metrics["inference_latency_ms_per_window"] = float(ms_per_window)
    metrics["inference_latency_timed_batches"] = int(timed_batches)
    metrics["inference_latency_scope"] = (
        "GPU forward pass only (CUDA events, full 128-window validation batches)"
    )

    model_dir = MODEL_ROOT / protocol
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{name}.pt"
    torch.save(model.state_dict(), model_path)
    metrics["model_path"] = str(model_path.resolve())

    log("")
    log(f"FINAL VALIDATION - {name} / {protocol.upper()}")
    log(f"  Accuracy         : {metrics['accuracy']:.4%}")
    log(f"  Macro Precision  : {metrics['macro_precision']:.4%}")
    log(f"  Macro Recall     : {metrics['macro_recall']:.4%}")
    log(f"  Macro F1         : {metrics['macro_f1']:.4%}")
    log(
        "  Per-class F1     : "
        + ", ".join(
            f"{label}:{CLASS_NAMES[label]}={metrics['per_class_f1'][str(label)]:.4%}"
            for label in range(NUM_CLASSES)
        )
    )
    log("  Confusion matrix (rows=true, cols=pred):")
    for label, row in enumerate(metrics["confusion_matrix"]["matrix"]):
        log(f"    {label} {CLASS_NAMES[label]:<18} {row}")
    log(
        f"  Latency          : {ms_per_batch:.3f} ms/batch128 "
        f"({ms_per_window:.4f} ms/window)"
    )
    log(f"  Weights          : {model_path}")

    result = {
        "architecture": architecture_description(name),
        "metrics": metrics,
        "history": history,
        "model_path": str(model_path.resolve()),
    }

    if protocol == "c2b":
        if c2b_val is None:
            raise RuntimeError("C2b noise evaluation requires the C2b validation arrays.")
        log("")
        log(f"NOISE ROBUSTNESS - {name} (C2b validation)")
        result["noise_robustness"] = noise_robustness(
            model, c2b_val[0], c2b_val[1], device, NOISE_LEVELS, seed
        )

    del model, optimizer, scheduler, criterion
    del train_loader, val_loader, latency_loader, train_dataset, val_dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def build_payload(
    device: torch.device,
    interval_payload: dict,
    protocol_data: dict[str, dict],
    seed: int,
    epochs: int,
    batch_size: int,
) -> dict:
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "title": (
            "Full 3-model benchmark on the 10 kHz true fault-active intervals "
            "(C2a paper-matched split and C2b leak-free split)"
        ),
        "device": {
            "name": gpu_name,
            "vram_gib": float(vram_gb),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "source": {
            "interval_map": str(INTERVALS_JSON),
            "interval_generated_utc": interval_payload.get("generated_utc"),
            "mat_path": interval_payload.get("mat_path"),
            "cached_streams": str(CACHE_DIR / "class_streams.npy"),
            "cached_time": str(CACHE_DIR / "time.npy"),
            "raw_sampling_rate_hz": 100_000,
            "sampling_rate_hz": 10_000,
            "decimation": 10,
        },
        "fault_intervals": {
            str(label): {
                "class_name": CLASS_NAMES[label],
                "intervals": [
                    {"t_start_s": float(a), "t_end_s": float(b)}
                    for a, b in intervals_from_payload(interval_payload, label)
                ],
            }
            for label in range(NUM_CLASSES)
        },
        "dataset": {
            "sampling_rate_hz": 10_000,
            "window_samples": WINDOW,
            "step_samples": STEP,
            "window_ms": 10.0,
            "step_ms": 2.0,
            "num_classes": NUM_CLASSES,
            "input_size": INPUT_SIZE,
            "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
            "normal_matched_interval": [6.00001, 18.0],
            "protocols": protocol_data,
        },
        "training_config": {
            "loss": "CrossEntropyLoss()",
            "optimizer": "Adam(lr=1e-3)",
            "scheduler": "StepLR(step_size=5, gamma=0.5)",
            "gradient_clipping": "clip_grad_norm_(model.parameters(), max_norm=1.0)",
            "batch_size": int(batch_size),
            "drop_last": True,
            "epochs": int(epochs),
            "seed": int(seed),
            "train_noise_sigma": TRAIN_NOISE_SIGMA,
            "normalization": "Z-score fit on train windows only",
            "dtype": "float32",
        },
        "paper_reference": {
            "source": "IEEE GreenTech 2026 / repository README benchmarks",
            "note": (
                "Paper reports accuracy plus precision/recall/F1.  The precision, "
                "recall and F1 values are used as the paper's macro columns."
            ),
            "models": PAPER_REFERENCE,
        },
        "models": {},
    }


def intervals_from_payload(payload: dict, label: int) -> list[tuple[float, float]]:
    if label == 0:
        return [
            (float(item["t_start_s"]), float(item["t_end_s"]))
            for item in payload["normal_match"]["class_0_matched_normal_intervals"]
        ]
    return [
        (float(item["t_start_s"]), float(item["t_end_s"]))
        for item in payload["fault_classes"][str(label)]["intervals"]
    ]


def summarize(payload: dict) -> dict:
    summary: dict = {"protocols": {}, "paper_vs_c2": {}}
    for protocol in PROTOCOLS:
        models = payload["models"].get(protocol, {})
        if not models:
            continue
        summary["protocols"][protocol] = {
            name: {
                "accuracy": models[name]["metrics"]["accuracy"],
                "macro_precision": models[name]["metrics"]["macro_precision"],
                "macro_recall": models[name]["metrics"]["macro_recall"],
                "macro_f1": models[name]["metrics"]["macro_f1"],
                "per_class_f1": models[name]["metrics"]["per_class_f1"],
                "trainable_parameters": models[name]["metrics"]["trainable_parameters"],
                "training_time_seconds": models[name]["metrics"]["training_time_seconds"],
                "inference_latency_ms_per_batch128": models[name]["metrics"][
                    "inference_latency_ms_per_batch128"
                ],
                "inference_latency_ms_per_window": models[name]["metrics"][
                    "inference_latency_ms_per_window"
                ],
            }
            for name in MODEL_NAMES
            if name in models
        }
    for name in MODEL_NAMES:
        paper = PAPER_REFERENCE[name]
        entry = {"paper": paper}
        for protocol in PROTOCOLS:
            if name in payload["models"].get(protocol, {}):
                metrics = payload["models"][protocol][name]["metrics"]
                entry[protocol] = {
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "accuracy_delta_vs_paper_pp": float(
                        100.0 * (metrics["accuracy"] - paper["accuracy"])
                    ),
                    "macro_f1_delta_vs_paper_pp": float(
                        100.0 * (metrics["macro_f1"] - paper["macro_f1"])
                    ),
                }
        summary["paper_vs_c2"][name] = entry
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full LSTM / Bi-LSTM / CNN-LSTM benchmark on C2a and C2b."
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=list(PROTOCOLS),
        choices=PROTOCOLS,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_NAMES),
        choices=MODEL_NAMES,
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--no-verify-reference",
        action="store_true",
        help="Skip the byte comparison against data/processed/track_c/windows.",
    )
    parser.add_argument("--results", type=str, default=str(RESULTS_PATH))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA is not available. This benchmark records GPU latency and "
            "refuses to fall back to CPU."
        )

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    log(
        f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | "
        f"{gpu_name} | {vram_gb:.2f} GiB"
    )

    total_start = time.time()

    intervals, interval_payload = load_interval_map(INTERVALS_JSON)
    time_path = CACHE_DIR / "time.npy"
    streams_path = CACHE_DIR / "class_streams.npy"
    if not time_path.is_file() or not streams_path.is_file():
        raise FileNotFoundError(
            "Missing cached Track C streams. Run `python src/map_fault_intervals.py` first."
        )
    times = np.load(time_path)
    streams = np.load(streams_path, mmap_mode="r")
    if streams.shape != (NUM_CLASSES, len(times), INPUT_SIZE):
        raise RuntimeError(f"Unexpected cached stream shape: {streams.shape}")
    dt_raw = float(np.median(np.diff(times)))
    if abs(dt_raw - 1e-5) > 1e-12:
        raise RuntimeError(f"Expected 100 kHz raw grid (dt=1e-5), got dt={dt_raw}")

    times10 = times[::10]
    streams10 = np.ascontiguousarray(streams[:, ::10, :])
    dt10 = float(np.median(np.diff(times10)))
    log(
        f"Cached streams: {streams.shape} at {1.0 / dt_raw:,.0f} Hz -> "
        f"decimated 10x to {streams10.shape} at {1.0 / dt10:,.0f} Hz"
    )
    if abs(dt10 - 1e-4) > 1e-12:
        raise RuntimeError(f"Decimation did not produce a 10 kHz grid (dt={dt10})")

    log("")
    log("Fault-active intervals used (exact map from results/fault_intervals.json):")
    for label in range(NUM_CLASSES):
        log(
            f"  class {label} ({CLASS_NAMES[label]}): "
            + ", ".join(f"[{a:.5f}, {b:.5f}] s" for a, b in intervals[label])
        )

    views = {
        label: sliding_window_view(streams10[label], WINDOW, axis=0)
        for label in range(NUM_CLASSES)
    }

    protocol_data: dict[str, dict] = {}
    for protocol in args.protocols:
        protocol_data[protocol] = build_protocol_data(
            protocol,
            intervals,
            views,
            times10,
            args.seed,
            verify_reference=not args.no_verify_reference,
        )

    payload = build_payload(
        device=device,
        interval_payload=interval_payload,
        protocol_data=protocol_data,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    results_path = Path(args.results).expanduser().resolve()
    existing: dict = {}
    if results_path.is_file():
        try:
            with open(results_path, "r", encoding="utf-8") as handle:
                existing = json.load(handle)
        except (json.JSONDecodeError, OSError):
            existing = {}
    if isinstance(existing, dict) and isinstance(existing.get("models"), dict):
        payload["models"] = existing["models"]
    for protocol in args.protocols:
        payload["models"].setdefault(protocol, {})

    c2b_val: tuple[np.ndarray, np.ndarray] | None = None
    if "c2b" in args.protocols:
        c2b_val = (
            np.load(Path(protocol_data["c2b"]["arrays"]["val"]["path"])),
            np.load(Path(protocol_data["c2b"]["arrays"]["y_val"])),
        )
        log("")
        log(
            f"Loaded clean C2b validation arrays for noise sweeps: "
            f"X={c2b_val[0].shape} y={c2b_val[1].shape}"
        )

    for protocol in args.protocols:
        for name in args.models:
            result = train_one_model(
                name=name,
                protocol=protocol,
                dataset=protocol_data[protocol],
                device=device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                seed=args.seed,
                c2b_val=c2b_val,
            )
            payload["models"][protocol][name] = result
            payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
            payload["summary"] = summarize(payload)
            write_results(results_path, payload)
            log(f"Updated results: {results_path}")

    payload["summary"] = summarize(payload)
    payload["generated_utc"] = datetime.now(timezone.utc).isoformat()
    payload["elapsed_seconds"] = float(time.time() - total_start)

    # Top-level convenience copy of the C2b noise table.
    noise_table: dict[str, list[dict]] = {}
    for name in MODEL_NAMES:
        model_result = payload["models"].get("c2b", {}).get(name)
        if model_result and "noise_robustness" in model_result:
            noise_table[name] = model_result["noise_robustness"]["levels"]
    if noise_table:
        payload["noise_robustness"] = {
            "protocol": "c2b",
            "description": (
                "Zero-mean additive Gaussian noise on the z-scored C2b validation "
                "features; same noise realisation for every model at each sigma."
            ),
            "levels": list(NOISE_LEVELS),
            "results": noise_table,
        }

    write_results(results_path, payload)

    log("")
    log("=" * 96)
    log("FULL BENCHMARK COMPLETE")
    log("=" * 96)
    for protocol in args.protocols:
        for name in args.models:
            metrics = payload["models"][protocol][name]["metrics"]
            log(
                f"  {protocol.upper():<4} {name:<9} "
                f"acc={metrics['accuracy']:.4%} "
                f"macro_f1={metrics['macro_f1']:.4%} "
                f"params={metrics['trainable_parameters']:,} "
                f"time={metrics['training_time_seconds'] / 60:.2f} min "
                f"latency={metrics['inference_latency_ms_per_batch128']:.3f} ms/batch"
            )
    if noise_table:
        log("")
        log("Noise robustness (C2b validation):")
        for name in MODEL_NAMES:
            if name not in noise_table:
                continue
            log(
                f"  {name:<9} "
                + "  ".join(
                    f"{item['noise_percent']:.0f}%:{item['accuracy']:.2%}"
                    for item in noise_table[name]
                )
            )
    log("")
    log(f"Results: {results_path}")
    log(f"Total elapsed: {time.time() - total_start:.1f} s")


if __name__ == "__main__":
    main()
