"""
Prepare Paper-Matched (Track A) and Leak-Free (Track B) datasets from the
local MATLAB file `combined_test_dataset found by me on zondo.mat`.

This script intentionally performs DATA PREPARATION ONLY. It does not train
or evaluate a model.

Pipeline overview
-----------------
Raw MAT file:
    all_test_data : (9,000,005, 13) double
    feature_names : {'time','Va','Vb','Vc','Ia','Ib','Ic','Id','Iq','P','Q','THD','label'}

The raw rows are globally shuffled. Each class contains exactly 1,800,001
samples whose `time` values are a unique 0..18 s grid at 1e-5 s. Sorting each
class by `time` reconstructs a physically continuous stream (adjacent-sample
differences collapse by roughly three orders of magnitude).

Track A (paper-matched):
    per class: W=100, S=20 -> 89,996 windows -> 449,980 total
    stratified 80/20 split -> 359,984 train / 89,996 val
    359,984 // 128 = 2,812 batches/epoch -> 28,120 iterations in 10 epochs
    Z-score fitted on X_train windows, Gaussian noise sigma=0.05 on train

Track B (leak-free chronological):
    each 1,800,001-sample class stream:
        train [0, 1,260,000)
        gap   [1,260,000, 1,260,100)
        val   [1,260,100, 1,530,000)
        gap   [1,530,000, 1,530,100)
        test  [1,530,100, 1,800,001)
    Z-score fitted on train rows only; train noise sigma=0.05; val/test clean

Usage:
    python src/prepare_from_mat.py
    python src/prepare_from_mat.py --overwrite
    python src/prepare_from_mat.py --mat-path "D:/data/my.mat"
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
from numpy.lib.stride_tricks import sliding_window_view
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXPECTED_FEATURES = [
    "time", "Va", "Vb", "Vc", "Ia", "Ib", "Ic",
    "Id", "Iq", "P", "Q", "THD", "label",
]
INPUT_FEATURES = EXPECTED_FEATURES[1:12]          # Va ... THD (11 features)
REPORT_FEATURES = ["Va", "Vb", "Vc", "Ia", "Ib", "Ic", "P", "THD"]

NUM_CLASSES = 5
CLASS_NAMES = {
    0: "Normal",
    1: "SLG A-G",
    2: "SLG B-G",
    3: "SLG C-G",
    4: "Three-phase A-B-C",
}

EXPECTED_ROWS = 9_000_005
EXPECTED_ROWS_PER_CLASS = 1_800_001

WINDOW_SIZE = 100
STEP_SIZE = 20
NOISE_SIGMA = 0.05
SEED = 42
BATCH_SIZE = 128
EPOCHS = 10

# Track B chronological boundaries (half-open intervals, samples per class)
B_TRAIN_END = 1_260_000
B_VAL_START = 1_260_100
B_VAL_END = 1_530_000
B_TEST_START = 1_530_100
B_TEST_END = 1_800_001

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAT = Path(
    r"C:\Users\ridhi\OneDrive\Desktop\btp\replication of second paper"
    r"\combined_test_dataset found by me on zondo.mat"
)
DEFAULT_OUT_ROOT = REPO_ROOT / "data" / "processed"

TRACK_A_DIRNAME = "track_a_paper_matched"
TRACK_B_DIRNAME = "track_b_leak_free"

TRACK_A_FILES = ["X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy", "scaler_stats.json"]
TRACK_B_FILES = [
    "X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy",
    "X_test.npy", "y_test.npy", "X_test_noisy5.npy", "scaler_stats.json",
]

# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def log(message: str = "") -> None:
    print(message, flush=True)


def human_bytes(n: int) -> str:
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{n} B"


def window_count(n_samples: int, window: int = WINDOW_SIZE, step: int = STEP_SIZE) -> int:
    """Number of windows produced by range(0, n_samples - window + 1, step)."""
    if n_samples < window:
        return 0
    return (n_samples - window) // step + 1


def _cellstr(cell) -> list[str]:
    """Convert a MATLAB cell array of char arrays to a Python list of strings."""
    arr = np.asarray(cell)
    out: list[str] = []
    for item in arr.ravel(order="C"):
        value = item
        while isinstance(value, np.ndarray):
            if value.size != 1:
                raise ValueError(f"Unexpected non-scalar entry in feature_names: {value!r}")
            value = value.item()
        out.append(str(value).strip())
    return out


def _bounded_mat_search(root: Path, max_depth: int = 4, min_bytes: int = 500 * 1024 * 1024):
    """Yield .mat files larger than min_bytes under root, bounded in depth."""
    root = root.resolve()
    base_depth = len(root.parts)
    skip_dirs = {".git", "node_modules", "__pycache__", ".venv", "venv", "processed"}
    for dirpath, dirnames, filenames in os.walk(root, onerror=lambda _: None):
        depth = len(Path(dirpath).parts) - base_depth
        if depth >= max_depth:
            dirnames[:] = []
        else:
            dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        for name in filenames:
            if not name.lower().endswith(".mat"):
                continue
            path = Path(dirpath) / name
            try:
                if path.stat().st_size >= min_bytes:
                    yield path
            except OSError:
                pass


def find_mat_file(cli_path: str | None) -> Path:
    """Locate the MAT file: explicit path, expected path, repo copy, then search."""
    if cli_path:
        path = Path(cli_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"--mat-path does not exist or is not a file: {path}")
        return path.resolve()

    candidates = [
        DEFAULT_MAT,
        REPO_ROOT / "data" / "raw" / DEFAULT_MAT.name,
    ]
    for path in candidates:
        if path.is_file():
            log(f"Found MAT file: {path}")
            return path.resolve()

    log("Expected MAT file not found; searching parent/sibling directories (>.mat 500 MB)...")
    roots = [
        REPO_ROOT,
        REPO_ROOT.parent,
        REPO_ROOT.parent.parent,
        Path.home() / "OneDrive" / "Desktop" / "btp",
        Path.home() / "Desktop" / "btp",
    ]
    found: dict[Path, Path] = {}
    for root in roots:
        if not root.exists():
            continue
        try:
            root = root.resolve()
        except OSError:
            continue
        for path in _bounded_mat_search(root):
            try:
                found[path.resolve()] = path
            except OSError:
                pass
    if not found:
        raise FileNotFoundError(
            "Could not find any .mat file larger than 500 MB. "
            "Pass --mat-path explicitly."
        )
    ordered = sorted(found.values(), key=lambda p: p.stat().st_size, reverse=True)
    log("Candidates found:")
    for path in ordered:
        log(f"  {path}  ({human_bytes(path.stat().st_size)})")
    log(f"Using largest candidate: {ordered[0]}")
    return ordered[0].resolve()


def prepare_output_dir(path: Path, known_files: list[str], overwrite: bool) -> None:
    path.mkdir(parents=True, exist_ok=True)
    existing = [name for name in known_files if (path / name).exists()]
    existing += [name for name in ("_windows_tmp.npy",) if (path / name).exists()]
    if existing and not overwrite:
        raise SystemExit(
            f"Output directory already contains files: {path}\n"
            f"  {existing}\n"
            "Re-run with --overwrite to replace them."
        )
    if overwrite:
        for name in set(known_files + ["_windows_tmp.npy"]):
            target = path / name
            if target.exists():
                target.unlink()


# ---------------------------------------------------------------------------
# Window writing
# ---------------------------------------------------------------------------


def write_windows(
    destination,
    destination_offset: int,
    X: np.ndarray,
    window: int = WINDOW_SIZE,
    step: int = STEP_SIZE,
    chunk_windows: int = 4096,
) -> int:
    """
    Write all inclusive sliding windows of X into destination at the given offset.

    Equivalent to, for i in range(0, len(X) - window + 1, step): dest[offset+j] = X[i:i+window].
    """
    n_windows = window_count(len(X), window, step)
    if n_windows == 0:
        return 0

    view = sliding_window_view(X, window, axis=0)
    # (n_samples - window + 1, n_features, window)
    expected_shape = (len(X) - window + 1, X.shape[1], window)
    if view.shape != expected_shape:
        raise RuntimeError(f"Unexpected sliding_window_view shape: {view.shape} != {expected_shape}")

    for start in range(0, n_windows, chunk_windows):
        stop = min(start + chunk_windows, n_windows)
        # transpose -> (n_windows_in_chunk, window, n_features)
        block = view[start * step:(stop - 1) * step + 1:step].transpose(0, 2, 1)
        destination[destination_offset + start:destination_offset + stop] = block
    return n_windows


def fit_scaler_on_windows(source, indices: np.ndarray, n_features: int = 11,
                          chunk_windows: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature population mean/std over selected windows (all timesteps)."""
    total = np.zeros(n_features, dtype=np.float64)
    total_sq = np.zeros(n_features, dtype=np.float64)
    count = 0
    for start in range(0, len(indices), chunk_windows):
        idx = indices[start:start + chunk_windows]
        block = np.asarray(source[idx], dtype=np.float64)
        total += block.sum(axis=(0, 1))
        total_sq += np.square(block).sum(axis=(0, 1))
        count += block.shape[0] * block.shape[1]
    mean = total / count
    variance = total_sq / count - mean * mean
    std = np.sqrt(np.maximum(variance, 0.0))
    if np.any(std <= 0) or not np.all(np.isfinite(std)):
        raise RuntimeError(f"Invalid scaler std: {std}")
    return mean, std


def fit_scaler_on_rows(streams: dict[int, np.ndarray], end: int,
                       n_features: int = 11, chunk_rows: int = 200_000
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature population mean/std over raw train rows from every class."""
    total = np.zeros(n_features, dtype=np.float64)
    total_sq = np.zeros(n_features, dtype=np.float64)
    count = 0
    for label in range(NUM_CLASSES):
        X = streams[label]
        for start in range(0, end, chunk_rows):
            stop = min(start + chunk_rows, end)
            block = X[start:stop].astype(np.float64)
            total += block.sum(axis=0)
            total_sq += np.square(block).sum(axis=0)
            count += block.shape[0]
    mean = total / count
    variance = total_sq / count - mean * mean
    std = np.sqrt(np.maximum(variance, 0.0))
    if np.any(std <= 0) or not np.all(np.isfinite(std)):
        raise RuntimeError(f"Invalid scaler std: {std}")
    return mean, std


def write_scaled_windows(
    destination,
    source,
    indices: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    rng: np.random.Generator | None = None,
    sigma: float = 0.0,
    chunk_windows: int = 4096,
) -> None:
    """Write z-scored selected windows, optionally adding Gaussian noise."""
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)
    for start in range(0, len(indices), chunk_windows):
        stop = min(start + chunk_windows, len(indices))
        block = np.asarray(source[indices[start:stop]], dtype=np.float32)
        block -= mean32
        block /= std32
        if rng is not None:
            noise = rng.standard_normal(block.shape, dtype=np.float32)
            noise *= sigma
            block += noise
        destination[start:stop] = block


def open_memmap(path: Path, shape: tuple[int, ...], dtype=np.float32):
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def close_memmap(array) -> None:
    """Flush and explicitly close a memmap (important on Windows before unlink)."""
    if array is None:
        return
    try:
        array.flush()
    except (AttributeError, ValueError):
        pass
    mmap_handle = getattr(array, "_mmap", None)
    if mmap_handle is not None:
        try:
            mmap_handle.close()
        except (AttributeError, ValueError):
            pass


def save_npy(path: Path, array: np.ndarray) -> None:
    np.save(path, np.ascontiguousarray(array))


def file_metadata(path: Path) -> dict:
    arr = np.load(path, mmap_mode="r")
    meta = {
        "file": path.name,
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
        "bytes": int(path.stat().st_size),
        "size": human_bytes(path.stat().st_size),
    }
    close_memmap(arr)
    del arr
    return meta


# ---------------------------------------------------------------------------
# Load and reconstruct class streams
# ---------------------------------------------------------------------------


def load_and_reconstruct(mat_path: Path):
    log("=" * 78)
    log("LOADING MATLAB FILE")
    log("=" * 78)
    log(f"Path: {mat_path}")
    log(f"Size: {human_bytes(mat_path.stat().st_size)}")

    t0 = time.time()
    try:
        mat = loadmat(str(mat_path), variable_names=["all_test_data", "feature_names"])
    except NotImplementedError as exc:
        raise RuntimeError(
            "This MAT file appears to be MATLAB v7.3/HDF5, which scipy.io.loadmat "
            "cannot read. Convert it to v7 or load it with h5py."
        ) from exc
    log(f"Loaded MAT variables in {time.time() - t0:.1f} s")

    if "all_test_data" not in mat:
        raise KeyError(f"'all_test_data' not found. Keys: {sorted(k for k in mat if not k.startswith('__'))}")
    if "feature_names" not in mat:
        raise KeyError("'feature_names' not found in MAT file.")

    feature_names = _cellstr(mat["feature_names"])
    log(f"feature_names from file : {feature_names}")
    if feature_names != EXPECTED_FEATURES:
        raise ValueError(
            "Column order mismatch.\n"
            f"  expected: {EXPECTED_FEATURES}\n"
            f"  actual  : {feature_names}"
        )
    log("Column order confirmed exactly: time, Va..THD (11 inputs), label")

    data = np.asarray(mat["all_test_data"])
    log(f"all_test_data shape: {data.shape}, dtype: {data.dtype}")
    if data.ndim != 2 or data.shape[1] != len(EXPECTED_FEATURES):
        raise ValueError(f"Expected (N, {len(EXPECTED_FEATURES)}) array, got {data.shape}")
    if data.shape[0] != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS:,} rows, got {data.shape[0]:,}")
    if not np.isfinite(data).all():
        bad = int((~np.isfinite(data)).sum())
        raise ValueError(f"Raw MAT data contains {bad:,} NaN/Inf values.")

    label_raw = data[:, 12]
    if not np.all(label_raw == np.floor(label_raw)):
        raise ValueError("Labels are not integers.")
    labels = label_raw.astype(np.int32)
    unique, counts = np.unique(labels, return_counts=True)
    log(f"Labels: {dict(zip(unique.tolist(), counts.tolist()))}")
    if unique.tolist() != list(range(NUM_CLASSES)):
        raise ValueError(f"Expected labels 0..4, got {unique.tolist()}")
    if not np.all(counts == EXPECTED_ROWS_PER_CLASS):
        raise ValueError(
            f"Expected {EXPECTED_ROWS_PER_CLASS:,} rows per class, got {counts.tolist()}"
        )

    log("\nReconstructing contiguous streams (group by label, sort by time)...")
    streams: dict[int, np.ndarray] = {}
    verification: list[dict] = []

    for label in range(NUM_CLASSES):
        t1 = time.time()
        class_indices = np.flatnonzero(labels == label)
        order = np.argsort(data[class_indices, 0], kind="stable")
        sorted_indices = class_indices[order]

        times = data[sorted_indices, 0].astype(np.float64, copy=True)
        X = data[sorted_indices, 1:12].astype(np.float32, copy=True)

        if X.shape != (EXPECTED_ROWS_PER_CLASS, len(INPUT_FEATURES)):
            raise RuntimeError(f"Class {label}: unexpected X shape {X.shape}")
        if not np.isfinite(X).all() or not np.isfinite(times).all():
            raise RuntimeError(f"Class {label}: NaN/Inf after reconstruction.")
        dt = np.diff(times)
        if np.any(dt <= 0):
            raise RuntimeError(
                f"Class {label}: time is not strictly ascending "
                f"({int((dt <= 0).sum()):,} non-positive dt values)."
            )

        means = X.mean(axis=0, dtype=np.float64)
        stds = X.std(axis=0, dtype=np.float64)
        verification.append({
            "label": label,
            "class_name": CLASS_NAMES[label],
            "rows": int(X.shape[0]),
            "time_min": float(times[0]),
            "time_max": float(times[-1]),
            "dt_min": float(dt.min()),
            "dt_median": float(np.median(dt)),
            "dt_max": float(dt.max()),
            "n_nonpositive_dt": int((dt <= 0).sum()),
            "feature_mean": {name: float(v) for name, v in zip(INPUT_FEATURES, means)},
            "feature_std": {name: float(v) for name, v in zip(INPUT_FEATURES, stds)},
        })
        streams[label] = X
        log(
            f"  Class {label} ({CLASS_NAMES[label]}): {X.shape[0]:,} rows, "
            f"time [{times[0]:.7g}, {times[-1]:.7g}], "
            f"dt min/med/max = {dt.min():.7g}/{np.median(dt):.7g}/{dt.max():.7g} "
            f"({time.time() - t1:.1f} s)"
        )
        del times

    del data, labels, label_raw, mat
    gc.collect()
    log("Reconstruction complete.\n")
    return streams, verification, feature_names


def print_verification_tables(verification: list[dict]) -> None:
    log("=" * 78)
    log("VERIFICATION SUMMARY - RECONSTRUCTED CLASS STREAMS")
    log("=" * 78)
    log("\nTable 1. Timing per class")
    header = (
        "| Class | Fault type        |     Rows | time min (s) | time max (s) | "
        "dt min (s) | dt median (s) | dt max (s) |"
    )
    log(header)
    log("|:-----:|:------------------|---------:|-------------:|-------------:|"
        "-----------:|--------------:|-----------:|")
    for row in verification:
        log(
            f"| {row['label']} | {row['class_name']:<17} | {row['rows']:>8,} | "
            f"{row['time_min']:>12.7g} | {row['time_max']:>12.7g} | "
            f"{row['dt_min']:>10.4g} | {row['dt_median']:>13.4g} | "
            f"{row['dt_max']:>10.4g} |"
        )

    log("\nTable 2. Feature mean / population std per class")
    feat_header = "| Class | Stat |" + "".join(f" {name:>10} |" for name in REPORT_FEATURES)
    log(feat_header)
    log("|:-----:|:-----|" + "".join("-----------:|" for _ in REPORT_FEATURES))
    for row in verification:
        mean_values = row["feature_mean"]
        std_values = row["feature_std"]
        log(
            f"| {row['label']} | mean |"
            + "".join(f" {mean_values[name]:>10.5g} |" for name in REPORT_FEATURES)
        )
        log(
            f"| {row['label']} | std  |"
            + "".join(f" {std_values[name]:>10.5g} |" for name in REPORT_FEATURES)
        )
    log("")


# ---------------------------------------------------------------------------
# Track A
# ---------------------------------------------------------------------------


def build_track_a(streams: dict[int, np.ndarray], verification: list[dict],
                  mat_path: Path, out_root: Path, overwrite: bool) -> dict:
    log("=" * 78)
    log("BUILDING TRACK A - PAPER-MATCHED")
    log("=" * 78)
    t_start = time.time()
    out_dir = out_root / TRACK_A_DIRNAME
    prepare_output_dir(out_dir, TRACK_A_FILES, overwrite)

    n_per_class = window_count(len(streams[0]))
    total_windows = n_per_class * NUM_CLASSES
    if n_per_class != 89_996 or total_windows != 449_980:
        raise RuntimeError(
            f"Unexpected Track A window counts: {n_per_class:,}/class, {total_windows:,} total"
        )
    log(f"W={WINDOW_SIZE}, S={STEP_SIZE}: {n_per_class:,} windows/class, "
        f"{total_windows:,} total")

    tmp_windows_path = out_dir / "_windows_tmp.npy"
    if tmp_windows_path.exists():
        tmp_windows_path.unlink()

    log("Generating windows per class into a memory-mapped temporary file...")
    windows = open_memmap(
        tmp_windows_path,
        shape=(total_windows, WINDOW_SIZE, len(INPUT_FEATURES)),
        dtype=np.float32,
    )
    y_windows = np.empty(total_windows, dtype=np.int32)
    offset = 0
    for label in range(NUM_CLASSES):
        n_written = write_windows(windows, offset, streams[label])
        if n_written != n_per_class:
            raise RuntimeError(f"Class {label}: wrote {n_written:,} windows, expected {n_per_class:,}")
        y_windows[offset:offset + n_written] = label
        offset += n_written
        log(f"  class {label}: {n_written:,} windows (offset {offset - n_written:,})")
    if offset != total_windows:
        raise RuntimeError(f"Window offset mismatch: {offset:,} != {total_windows:,}")
    windows.flush()

    log("Stratified 80/20 train/val split (random_state=42)...")
    indices = np.arange(total_windows, dtype=np.int64)
    idx_train, idx_val, y_train, y_val = train_test_split(
        indices, y_windows, test_size=0.2, random_state=SEED,
        stratify=y_windows, shuffle=True,
    )
    if len(idx_train) != 359_984 or len(idx_val) != 89_996:
        raise RuntimeError(
            f"Unexpected split sizes: train={len(idx_train):,}, val={len(idx_val):,}"
        )
    batches = len(idx_train) // BATCH_SIZE
    iterations = batches * EPOCHS
    if batches != 2_812 or iterations != 28_120:
        raise RuntimeError(
            f"Unexpected iteration math: {len(idx_train):,}//{BATCH_SIZE}={batches:,}, "
            f"x{EPOCHS}={iterations:,}"
        )
    log(f"  train={len(idx_train):,}  val={len(idx_val):,}")
    log(f"  {len(idx_train):,} // {BATCH_SIZE} = {batches:,} batches/epoch "
        f"-> {iterations:,} iterations in {EPOCHS} epochs")

    log("Fitting per-feature Z-score on X_train windows only...")
    mean, std = fit_scaler_on_windows(windows, idx_train, len(INPUT_FEATURES))
    for name, mu, sigma in zip(INPUT_FEATURES, mean, std):
        log(f"  {name:>4}: mean={mu: .8g}  std={sigma:.8g}")

    log("Writing normalized arrays (Gaussian noise sigma=0.05 on train only)...")
    X_train = open_memmap(
        out_dir / "X_train.npy",
        shape=(len(idx_train), WINDOW_SIZE, len(INPUT_FEATURES)),
        dtype=np.float32,
    )
    X_val = open_memmap(
        out_dir / "X_val.npy",
        shape=(len(idx_val), WINDOW_SIZE, len(INPUT_FEATURES)),
        dtype=np.float32,
    )
    noise_rng = np.random.default_rng(SEED)
    write_scaled_windows(X_train, windows, idx_train, mean, std,
                         rng=noise_rng, sigma=NOISE_SIGMA)
    write_scaled_windows(X_val, windows, idx_val, mean, std)
    close_memmap(X_train)
    close_memmap(X_val)
    close_memmap(windows)
    del X_train, X_val, windows
    gc.collect()
    if tmp_windows_path.exists():
        tmp_windows_path.unlink()

    save_npy(out_dir / "y_train.npy", y_train.astype(np.int32, copy=False))
    save_npy(out_dir / "y_val.npy", y_val.astype(np.int32, copy=False))

    arrays = {
        name: file_metadata(out_dir / name)
        for name in ("X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy")
    }

    def class_counts(y: np.ndarray) -> dict[str, int]:
        values, counts = np.unique(y, return_counts=True)
        return {str(int(v)): int(c) for v, c in zip(values, counts)}

    stats = {
        "track": "A_paper_matched",
        "purpose": "Match the paper's pipeline and 28,120-iteration training count.",
        "source_mat": str(mat_path),
        "feature_names": INPUT_FEATURES,
        "label_map": {str(k): v for k, v in CLASS_NAMES.items()},
        "window": {"size": WINDOW_SIZE, "step": STEP_SIZE,
                   "boundary": "inclusive range(0, len(X) - W + 1, S)",
                   "windows_per_class": n_per_class,
                   "total_windows": total_windows},
        "split": {
            "method": "stratified 80/20 train/val",
            "random_state": SEED,
            "train_windows": int(len(idx_train)),
            "val_windows": int(len(idx_val)),
            "train_class_counts": class_counts(y_train),
            "val_class_counts": class_counts(y_val),
            "batch_size": BATCH_SIZE,
            "batches_per_epoch": batches,
            "epochs": EPOCHS,
            "iterations": iterations,
        },
        "normalization": {
            "fit_on": "X_train windows only (per-feature over windows and timesteps)",
            "n_values_per_feature": int(len(idx_train) * WINDOW_SIZE),
            "mean": {name: float(v) for name, v in zip(INPUT_FEATURES, mean)},
            "std": {name: float(v) for name, v in zip(INPUT_FEATURES, std)},
        },
        "noise": {
            "distribution": "Gaussian",
            "sigma": NOISE_SIGMA,
            "seed": SEED,
            "applied_to": "X_train only; X_val clean",
        },
        "arrays": arrays,
        "class_verification": verification,
    }
    with open(out_dir / "scaler_stats.json", "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
        handle.write("\n")

    log(f"Track A complete in {time.time() - t_start:.1f} s -> {out_dir}\n")
    return {"directory": str(out_dir), "arrays": arrays, "stats": stats}


# ---------------------------------------------------------------------------
# Track B
# ---------------------------------------------------------------------------


def build_track_b(streams: dict[int, np.ndarray], verification: list[dict],
                  mat_path: Path, out_root: Path, overwrite: bool) -> dict:
    log("=" * 78)
    log("BUILDING TRACK B - LEAK-FREE CHRONOLOGICAL")
    log("=" * 78)
    t_start = time.time()
    out_dir = out_root / TRACK_B_DIRNAME
    prepare_output_dir(out_dir, TRACK_B_FILES, overwrite)

    for label in range(NUM_CLASSES):
        if len(streams[label]) != EXPECTED_ROWS_PER_CLASS:
            raise RuntimeError(f"Class {label}: unexpected stream length {len(streams[label]):,}")

    n_train_per_class = window_count(B_TRAIN_END)
    n_val_per_class = window_count(B_VAL_END - B_VAL_START)
    n_test_per_class = window_count(B_TEST_END - B_TEST_START)
    total_train = n_train_per_class * NUM_CLASSES
    total_val = n_val_per_class * NUM_CLASSES
    total_test = n_test_per_class * NUM_CLASSES

    if (n_train_per_class, n_val_per_class, n_test_per_class) != (62_996, 13_491, 13_491):
        raise RuntimeError(
            "Unexpected Track B window counts: "
            f"{n_train_per_class:,}/{n_val_per_class:,}/{n_test_per_class:,}"
        )
    log(f"W={WINDOW_SIZE}, S={STEP_SIZE}")
    log(f"  per class: train={n_train_per_class:,}  val={n_val_per_class:,}  "
        f"test={n_test_per_class:,}")
    log(f"  totals   : train={total_train:,}  val={total_val:,}  test={total_test:,}")
    log(f"  raw split: train [0,{B_TRAIN_END:,}) | gap 100 | "
        f"val [{B_VAL_START:,},{B_VAL_END:,}) | gap 100 | "
        f"test [{B_TEST_START:,},{B_TEST_END:,})")

    log("Fitting per-feature Z-score on raw Train rows only...")
    mean, std = fit_scaler_on_rows(streams, B_TRAIN_END, len(INPUT_FEATURES))
    n_fit_rows = B_TRAIN_END * NUM_CLASSES
    log(f"  fitted on {n_fit_rows:,} rows")
    for name, mu, sigma in zip(INPUT_FEATURES, mean, std):
        log(f"  {name:>4}: mean={mu: .8g}  std={sigma:.8g}")
    mean32 = mean.astype(np.float32)
    std32 = std.astype(np.float32)

    log("Transforming streams and adding Gaussian noise to Train rows only...")
    train_noise_rng = np.random.default_rng(SEED)
    noise_chunk = 200_000
    for label in range(NUM_CLASSES):
        X = streams[label]
        X -= mean32
        X /= std32
        for start in range(0, B_TRAIN_END, noise_chunk):
            stop = min(start + noise_chunk, B_TRAIN_END)
            noise = train_noise_rng.standard_normal((stop - start, len(INPUT_FEATURES)),
                                                    dtype=np.float32)
            noise *= NOISE_SIGMA
            X[start:stop] += noise
        if not np.isfinite(X).all():
            raise RuntimeError(f"Class {label}: NaN/Inf after normalization/noise.")
        log(f"  class {label}: transformed, train rows noised")

    log("Generating windows independently within each class and split...")
    X_train_all = np.empty(
        (total_train, WINDOW_SIZE, len(INPUT_FEATURES)), dtype=np.float32
    )
    y_train_all = np.empty(total_train, dtype=np.int32)

    X_val_mm = open_memmap(
        out_dir / "X_val.npy", (total_val, WINDOW_SIZE, len(INPUT_FEATURES)), np.float32
    )
    X_test_mm = open_memmap(
        out_dir / "X_test.npy", (total_test, WINDOW_SIZE, len(INPUT_FEATURES)), np.float32
    )
    X_test_noisy_mm = open_memmap(
        out_dir / "X_test_noisy5.npy", (total_test, WINDOW_SIZE, len(INPUT_FEATURES)), np.float32
    )
    y_val = np.empty(total_val, dtype=np.int32)
    y_test = np.empty(total_test, dtype=np.int32)

    train_offset = val_offset = test_offset = 0
    test_noise_rng = np.random.default_rng(SEED)
    for label in range(NUM_CLASSES):
        X = streams[label]

        n_written = write_windows(X_train_all, train_offset, X[:B_TRAIN_END])
        if n_written != n_train_per_class:
            raise RuntimeError(f"Class {label}: train window count {n_written:,}")
        y_train_all[train_offset:train_offset + n_written] = label
        train_offset += n_written

        n_written = write_windows(X_val_mm, val_offset, X[B_VAL_START:B_VAL_END])
        if n_written != n_val_per_class:
            raise RuntimeError(f"Class {label}: val window count {n_written:,}")
        y_val[val_offset:val_offset + n_written] = label
        val_offset += n_written

        n_written = write_windows(X_test_mm, test_offset, X[B_TEST_START:B_TEST_END])
        if n_written != n_test_per_class:
            raise RuntimeError(f"Class {label}: test window count {n_written:,}")
        y_test[test_offset:test_offset + n_written] = label

        noisy_test_rows = X[B_TEST_START:B_TEST_END].copy()
        noise = test_noise_rng.standard_normal(noisy_test_rows.shape, dtype=np.float32)
        noise *= NOISE_SIGMA
        noisy_test_rows += noise
        n_written = write_windows(X_test_noisy_mm, test_offset, noisy_test_rows)
        if n_written != n_test_per_class:
            raise RuntimeError(f"Class {label}: noisy test window count {n_written:,}")
        test_offset += n_written
        del noisy_test_rows, noise

        log(f"  class {label}: train/val/test windows written")

    if (train_offset, val_offset, test_offset) != (total_train, total_val, total_test):
        raise RuntimeError(
            f"Window totals mismatch: {train_offset:,}/{val_offset:,}/{test_offset:,}"
        )
    close_memmap(X_val_mm)
    close_memmap(X_test_mm)
    close_memmap(X_test_noisy_mm)
    del X_val_mm, X_test_mm, X_test_noisy_mm

    log("Shuffling X_train/y_train window order only (seed=42)...")
    permutation = np.random.default_rng(SEED).permutation(total_train)
    X_train_mm = open_memmap(
        out_dir / "X_train.npy", (total_train, WINDOW_SIZE, len(INPUT_FEATURES)), np.float32
    )
    y_train = np.empty(total_train, dtype=np.int32)
    for start in range(0, total_train, 4096):
        stop = min(start + 4096, total_train)
        selected = permutation[start:stop]
        X_train_mm[start:stop] = X_train_all[selected]
        y_train[start:stop] = y_train_all[selected]
    close_memmap(X_train_mm)
    del X_train_mm, X_train_all, y_train_all
    gc.collect()

    save_npy(out_dir / "y_train.npy", y_train)
    save_npy(out_dir / "y_val.npy", y_val)
    save_npy(out_dir / "y_test.npy", y_test)

    arrays = {
        name: file_metadata(out_dir / name)
        for name in (
            "X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy",
            "X_test.npy", "y_test.npy", "X_test_noisy5.npy",
        )
    }

    def class_counts(y: np.ndarray) -> dict[str, int]:
        values, counts = np.unique(y, return_counts=True)
        return {str(int(v)): int(c) for v, c in zip(values, counts)}

    stats = {
        "track": "B_leak_free",
        "purpose": "Zero-leakage chronological train/val/test evaluation.",
        "source_mat": str(mat_path),
        "feature_names": INPUT_FEATURES,
        "label_map": {str(k): v for k, v in CLASS_NAMES.items()},
        "window": {"size": WINDOW_SIZE, "step": STEP_SIZE,
                   "boundary": "inclusive range(0, len(X) - W + 1, S), independently per class/split",
                   "per_class": {"train": n_train_per_class,
                                 "val": n_val_per_class,
                                 "test": n_test_per_class},
                   "totals": {"train": total_train, "val": total_val, "test": total_test}},
        "chronological_split": {
            "samples_per_class": EXPECTED_ROWS_PER_CLASS,
            "train": [0, B_TRAIN_END],
            "guard_gap_1": [B_TRAIN_END, B_VAL_START],
            "val": [B_VAL_START, B_VAL_END],
            "guard_gap_2": [B_VAL_END, B_TEST_START],
            "test": [B_TEST_START, B_TEST_END],
            "note": "Half-open intervals. Blocks are contiguous within each sorted class stream.",
        },
        "normalization": {
            "fit_on": "raw Train rows only (70% blocks from all classes)",
            "n_fit_rows": int(n_fit_rows),
            "mean": {name: float(v) for name, v in zip(INPUT_FEATURES, mean)},
            "std": {name: float(v) for name, v in zip(INPUT_FEATURES, std)},
        },
        "noise": {
            "distribution": "Gaussian",
            "sigma": NOISE_SIGMA,
            "seed": SEED,
            "applied_to": "Train rows before windowing; X_val/X_test clean; "
                          "X_test_noisy5 generated from clean test rows with a fresh seed-42 RNG",
        },
        "shuffle": {
            "applied_to": "X_train and y_train window order only",
            "seed": SEED,
            "val_test_order": "chronological, class blocks 0..4",
        },
        "train_class_counts": class_counts(y_train),
        "val_class_counts": class_counts(y_val),
        "test_class_counts": class_counts(y_test),
        "arrays": arrays,
        "class_verification": verification,
    }
    with open(out_dir / "scaler_stats.json", "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
        handle.write("\n")

    log(f"Track B complete in {time.time() - t_start:.1f} s -> {out_dir}\n")
    return {"directory": str(out_dir), "arrays": arrays, "stats": stats}


# ---------------------------------------------------------------------------
# Final verification
# ---------------------------------------------------------------------------


def inspect_array(path: Path, chunk_rows: int = 8192) -> dict:
    """Read an .npy in row chunks; count NaN/Inf and compute basic statistics."""
    arr = np.load(path, mmap_mode="r")
    result = {
        "shape": [int(v) for v in arr.shape],
        "dtype": str(arr.dtype),
        "bytes": int(path.stat().st_size),
        "size": human_bytes(path.stat().st_size),
    }
    if arr.dtype.kind in "iu":
        values, counts = np.unique(np.asarray(arr), return_counts=True)
        result["labels"] = {str(int(v)): int(c) for v, c in zip(values, counts)}
        result["nan"] = 0
        result["inf"] = 0
        close_memmap(arr)
        del arr
        return result

    nan_count = inf_count = 0
    total = 0
    total_sq = 0.0
    vmin = np.inf
    vmax = -np.inf
    n_elements = 0
    for start in range(0, arr.shape[0], chunk_rows):
        block = np.asarray(arr[start:start + chunk_rows])
        nan_count += int(np.isnan(block).sum())
        inf_count += int(np.isinf(block).sum())
        if nan_count == 0 and inf_count == 0:
            vmin = min(vmin, float(block.min()))
            vmax = max(vmax, float(block.max()))
        block64 = block.astype(np.float64)
        total += float(block64.sum())
        total_sq += float(np.square(block64).sum())
        n_elements += block64.size
    mean = total / n_elements
    variance = total_sq / n_elements - mean * mean
    result.update({
        "nan": nan_count,
        "inf": inf_count,
        "min": float(vmin) if np.isfinite(vmin) else None,
        "max": float(vmax) if np.isfinite(vmax) else None,
        "mean": float(mean),
        "std": float(np.sqrt(max(variance, 0.0))),
    })
    close_memmap(arr)
    del arr
    return result


def print_and_collect_checks(track_a: dict, track_b: dict) -> dict:
    log("=" * 78)
    log("FINAL ARRAY VERIFICATION (zero NaN/Inf, shapes, file sizes)")
    log("=" * 78)
    checks: dict[str, dict] = {}
    for track_name, track in (("Track A", track_a), ("Track B", track_b)):
        log(f"\n{track_name}: {track['directory']}")
        checks[track_name] = {}
        for name in track["arrays"]:
            path = Path(track["directory"]) / name
            info = inspect_array(path)
            checks[track_name][name] = info
            if info["dtype"].startswith("int"):
                log(
                    f"  {name:<20} shape={str(tuple(info['shape'])):<22} "
                    f"dtype={info['dtype']:<8} size={info['size']:<10} "
                    f"labels={info['labels']} NaN={info['nan']} Inf={info['inf']}"
                )
            else:
                log(
                    f"  {name:<20} shape={str(tuple(info['shape'])):<22} "
                    f"dtype={info['dtype']:<8} size={info['size']:<10} "
                    f"NaN={info['nan']} Inf={info['inf']} "
                    f"min={info['min']:.6g} max={info['max']:.6g} "
                    f"mean={info['mean']:.6g} std={info['std']:.6g}"
                )
    bad = [
        (track_name, name, info)
        for track_name, track_checks in checks.items()
        for name, info in track_checks.items()
        if info.get("nan", 0) or info.get("inf", 0)
    ]
    if bad:
        raise RuntimeError(f"NaN/Inf found in outputs: {bad}")
    log("\nAll arrays are finite: zero NaN and zero Inf.\n")
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Track A (paper-matched) and Track B (leak-free) datasets from the local MAT file."
    )
    parser.add_argument("--mat-path", type=str, default=None,
                        help="Explicit path to the MAT file.")
    parser.add_argument("--out-root", type=str, default=str(DEFAULT_OUT_ROOT),
                        help="Root output directory (default: data/processed).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing prepared arrays in the track directories.")
    args = parser.parse_args()

    t_all = time.time()
    log(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | "
        f"SciPy {__import__('scipy').__version__} | "
        f"scikit-learn {__import__('sklearn').__version__}")
    log(f"Repository root: {REPO_ROOT}")

    mat_path = find_mat_file(args.mat_path)
    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    streams, verification, feature_names = load_and_reconstruct(mat_path)
    print_verification_tables(verification)

    track_a = build_track_a(streams, verification, mat_path, out_root, args.overwrite)
    track_b = build_track_b(streams, verification, mat_path, out_root, args.overwrite)
    del streams
    gc.collect()

    checks = print_and_collect_checks(track_a, track_b)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_mat": {
            "path": str(mat_path),
            "bytes": int(mat_path.stat().st_size),
            "size": human_bytes(mat_path.stat().st_size),
            "all_test_data_shape": [EXPECTED_ROWS, len(EXPECTED_FEATURES)],
            "feature_names": feature_names,
        },
        "reconstruction": {
            "method": "group by label; stable ascending sort by time; strict dt > 0 check",
            "class_verification": verification,
        },
        "tracks": {
            TRACK_A_DIRNAME: {"directory": track_a["directory"], "arrays": checks["Track A"]},
            TRACK_B_DIRNAME: {"directory": track_b["directory"], "arrays": checks["Track B"]},
        },
    }
    report_path = out_root / "preparation_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    log("=" * 78)
    log("DONE")
    log("=" * 78)
    log(f"Track A: {track_a['directory']}")
    for name, info in checks["Track A"].items():
        log(f"  {name:<20} {str(tuple(info['shape'])):<22} {info['size']}")
    log(f"Track B: {track_b['directory']}")
    for name, info in checks["Track B"].items():
        log(f"  {name:<20} {str(tuple(info['shape'])):<22} {info['size']}")
    log(f"Report : {report_path}")
    log(f"Total elapsed: {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
