"""
5-second fault timeline diagnostic.

Loads the raw MAT file, reconstructs each class stream by sorting on `time`,
and compares fault Classes 1-4 against Class 0 (Normal) in 1-second bins
[0,1), [1,2), ..., [17,18].

For every bin and fault class it reports:
    max(|Va_fault - Va_normal|)   (V)
    max(|Vb_fault - Vb_normal|)   (V)
    max(|Vc_fault - Vc_normal|)   (V)
    mean(|P_fault - P_normal|)    (W)

Usage:
    python src/check_fault_timeline.py
    python src/check_fault_timeline.py --mat-path "data/raw/combined_test_dataset found by me on zondo.mat"
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.io import loadmat

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAT = (
    Path(r"C:\Users\ridhi\OneDrive\Desktop\btp\replication of second paper")
    / "combined_test_dataset found by me on zondo.mat"
)
EXPECTED_FEATURES = [
    "time", "Va", "Vb", "Vc", "Ia", "Ib", "Ic",
    "Id", "Iq", "P", "Q", "THD", "label",
]
CLASS_NAMES = {
    0: "Normal",
    1: "SLG A-G",
    2: "SLG B-G",
    3: "SLG C-G",
    4: "Three-phase A-B-C",
}
NUM_CLASSES = 5
SIGNAL_NAMES = ("Va", "Vb", "Vc", "P")


def log(message: str = "") -> None:
    print(message, flush=True)


def _cellstr(cell) -> list[str]:
    """Convert a MATLAB cell array of char arrays to a list of strings."""
    out: list[str] = []
    for item in np.asarray(cell).ravel(order="C"):
        value = item
        while isinstance(value, np.ndarray):
            if value.size != 1:
                raise ValueError(f"Unexpected non-scalar feature_names entry: {value!r}")
            value = value.item()
        out.append(str(value).strip())
    return out


def find_mat_file(cli_path: str | None) -> Path:
    if cli_path:
        path = Path(cli_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"--mat-path does not exist or is not a file: {path}")
        return path.resolve()

    candidates = [
        REPO_ROOT / "data" / "raw" / DEFAULT_MAT.name,
        DEFAULT_MAT,
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "Could not locate the MAT file. Pass --mat-path explicitly.\n"
        f"Tried: {[str(p) for p in candidates]}"
    )


def reconstruct_streams(mat_path: Path) -> dict[int, dict[str, np.ndarray]]:
    """Return per-class time/Va/Vb/Vc/P arrays sorted by ascending time."""
    log(f"Loading MAT file: {mat_path}")
    t0 = time.time()
    mat = loadmat(str(mat_path), variable_names=["all_test_data", "feature_names"])
    log(f"Loaded in {time.time() - t0:.1f} s")

    if "all_test_data" not in mat or "feature_names" not in mat:
        raise KeyError("MAT file must contain 'all_test_data' and 'feature_names'.")
    feature_names = _cellstr(mat["feature_names"])
    if feature_names != EXPECTED_FEATURES:
        raise ValueError(
            f"Unexpected column order.\n  expected: {EXPECTED_FEATURES}\n"
            f"  actual  : {feature_names}"
        )

    data = np.asarray(mat["all_test_data"])
    log(f"all_test_data shape={data.shape}, dtype={data.dtype}")
    if data.ndim != 2 or data.shape[1] != len(EXPECTED_FEATURES):
        raise ValueError(f"Expected (N, 13) data, got {data.shape}")

    raw_labels = data[:, 12]
    if not np.all(raw_labels == np.floor(raw_labels)):
        raise ValueError("Labels are not integers.")
    labels = raw_labels.astype(np.int32)
    unique, counts = np.unique(labels, return_counts=True)
    log(f"Class counts: {dict(zip(unique.tolist(), counts.tolist()))}")
    if unique.tolist() != list(range(NUM_CLASSES)):
        raise ValueError(f"Expected labels 0..4, got {unique.tolist()}")

    streams: dict[int, dict[str, np.ndarray]] = {}
    for label in range(NUM_CLASSES):
        t1 = time.time()
        class_indices = np.flatnonzero(labels == label)
        order = np.argsort(data[class_indices, 0], kind="stable")
        sorted_indices = class_indices[order]

        times = data[sorted_indices, 0].astype(np.float64, copy=True)
        dt = np.diff(times)
        if np.any(dt <= 0):
            raise RuntimeError(f"Class {label}: time is not strictly ascending.")

        streams[label] = {
            "time": times,
            "Va": data[sorted_indices, 1].astype(np.float64, copy=True),
            "Vb": data[sorted_indices, 2].astype(np.float64, copy=True),
            "Vc": data[sorted_indices, 3].astype(np.float64, copy=True),
            "P": data[sorted_indices, 9].astype(np.float64, copy=True),
        }
        log(
            f"  Class {label} ({CLASS_NAMES[label]}): {len(times):,} samples, "
            f"time [{times[0]:.7g}, {times[-1]:.7g}] s, "
            f"dt median {np.median(dt):.3g} s ({time.time() - t1:.1f} s)"
        )
        del class_indices, order, sorted_indices, times, dt

    del data, labels, raw_labels, mat
    gc.collect()
    return streams


def compare_bins(
    streams: dict[int, dict[str, np.ndarray]],
    bin_seconds: float = 1.0,
    duration: float = 18.0,
) -> tuple[list[dict], dict]:
    """Compare each fault class against Normal in fixed-width time bins."""
    normal = streams[0]
    row_times = normal["time"]

    # All classes are generated on the same 0..18 s grid; verify before differencing.
    for label in range(1, NUM_CLASSES):
        times = streams[label]["time"]
        if len(times) != len(row_times) or not np.allclose(times, row_times, rtol=0.0, atol=1e-12):
            raise RuntimeError(f"Class {label} time grid does not match Class 0; cannot align samples.")

    n_bins = int(np.ceil(duration / bin_seconds))
    rows: list[dict] = []
    bin_counts: dict[int, list[int]] = {}

    for label in range(1, NUM_CLASSES):
        fault = streams[label]
        bin_counts[label] = []
        for b in range(n_bins):
            lo = b * bin_seconds
            hi = (b + 1) * bin_seconds
            start = int(np.searchsorted(row_times, lo, side="left"))
            stop = int(np.searchsorted(row_times, hi, side="left"))
            if b == n_bins - 1:
                stop = len(row_times)  # final bin is closed: [17, 18]
            n = stop - start
            bin_counts[label].append(n)

            d_va = np.abs(fault["Va"][start:stop] - normal["Va"][start:stop])
            d_vb = np.abs(fault["Vb"][start:stop] - normal["Vb"][start:stop])
            d_vc = np.abs(fault["Vc"][start:stop] - normal["Vc"][start:stop])
            d_p = np.abs(fault["P"][start:stop] - normal["P"][start:stop])

            max_v = float(max(d_va.max(), d_vb.max(), d_vc.max())) if n else float("nan")
            mean_p = float(d_p.mean()) if n else float("nan")
            if max_v > 10.0:
                activity = "active"
            elif max_v <= 1e-6 and mean_p <= 1e-6:
                activity = "identical"
            elif max_v <= 1.0:
                activity = "near_identical"
            else:
                activity = "transitional"

            rows.append({
                "class": label,
                "class_name": CLASS_NAMES[label],
                "bin": f"[{b:02d},{b + 1:02d}]",
                "bin_start_s": float(lo),
                "bin_end_s": float(hi),
                "n_samples": n,
                "max_abs_dVa_V": float(d_va.max()) if n else float("nan"),
                "max_abs_dVb_V": float(d_vb.max()) if n else float("nan"),
                "max_abs_dVc_V": float(d_vc.max()) if n else float("nan"),
                "mean_abs_dP_W": mean_p,
                "activity": activity,
            })

    meta = {
        "bin_seconds": bin_seconds,
        "n_bins": n_bins,
        "samples_per_class": int(len(row_times)),
        "time_min_s": float(row_times[0]),
        "time_max_s": float(row_times[-1]),
        "bin_sample_counts": {str(k): v for k, v in bin_counts.items()},
    }
    return rows, meta


def print_tables(rows: list[dict]) -> None:
    """Print one compact markdown table per fault class."""
    for label in range(1, NUM_CLASSES):
        class_rows = [r for r in rows if r["class"] == label]
        log("")
        log(f"### Class {label} - {CLASS_NAMES[label]}")
        log("")
        log("| Bin (s) | max abs dVa (V) | max abs dVb (V) | max abs dVc (V) | mean abs dP (W) |")
        log("|:-------:|----------------:|----------------:|----------------:|----------------:|")
        for r in class_rows:
            log(
                f"| {r['bin']} | {r['max_abs_dVa_V']:.6g} | {r['max_abs_dVb_V']:.6g} | "
                f"{r['max_abs_dVc_V']:.6g} | {r['mean_abs_dP_W']:.6g} |"
            )

    log("")
    log(
        "Activity summary per 1-s bin "
        "(active: max voltage diff > 10 V; near-identical: <= 1 V; "
        "identical: <= 1e-6 V and <= 1e-6 W):"
    )

    def ranges(starts: list[int]) -> str:
        if not starts:
            return "none"
        parts: list[str] = []
        first = previous = starts[0]
        for value in starts[1:]:
            if value == previous + 1:
                previous = value
                continue
            parts.append(f"{first:02d}-{previous + 1:02d}")
            first = previous = value
        parts.append(f"{first:02d}-{previous + 1:02d}")
        return ", ".join(parts)

    for label in range(1, NUM_CLASSES):
        class_rows = [r for r in rows if r["class"] == label]
        log(f"  Class {label} ({CLASS_NAMES[label]}):")
        for category, title in (
            ("active", "active"),
            ("near_identical", "near-identical"),
            ("identical", "identical"),
            ("transitional", "transitional"),
        ):
            starts = [
                int(r["bin_start_s"]) for r in class_rows if r["activity"] == category
            ]
            log(f"    {title:<15}: {ranges(starts)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="1-second fault-vs-normal timeline diagnostic.")
    parser.add_argument("--mat-path", type=str, default=None, help="Path to the raw .mat dataset.")
    parser.add_argument(
        "--out", type=str, default=str(REPO_ROOT / "results" / "fault_timeline.json"),
        help="Optional JSON output path.",
    )
    args = parser.parse_args()

    t_all = time.time()
    mat_path = find_mat_file(args.mat_path)
    streams = reconstruct_streams(mat_path)
    rows, meta = compare_bins(streams)

    log("")
    log("=" * 92)
    log("FAULT vs NORMAL TIMELINE - 1-SECOND BINS")
    log("=" * 92)
    print_tables(rows)

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mat_path": str(mat_path),
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "meta": meta,
        "rows": rows,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    log("")
    log(f"Saved timeline JSON: {out_path}")
    log(f"Total elapsed: {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
