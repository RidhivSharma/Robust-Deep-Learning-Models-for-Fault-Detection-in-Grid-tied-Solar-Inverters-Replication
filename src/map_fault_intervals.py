"""
Map the exact Simulink fault schedule in the raw MAT dataset.

Pipeline
--------
1. Load `all_test_data` (time, Va..THD, label) from the MAT file.
2. Group by label (0..4) and sort each class by `time`.
3. At every sample compute the instantaneous deviation from Class 0 (Normal):
       dv(t) = max(|Va_c - Va_0|, |Vb_c - Vb_0|, |Vc_c - Vc_0|)
       di(t) = max(|Ia_c - Ia_0|, |Ib_c - Ib_0|, |Ic_c - Ic_0|)
4. Aggregate into 10 ms bins (1,000 samples at 100 kHz -> 1,800 bins over 0-18 s)
   and mark a bin active when dv_bin_max > 5.0 V or di_bin_max > 5.0 A.
5. Merge contiguous active bins into fault-active intervals, then refine each
   interval's outer edges to the first/last violating sample.
6. FFT Class 0 Va to confirm the AC fundamental (50 Hz vs 60 Hz).
7. Verify the time grid: dt = 1e-5 s (100 kHz), duration, sample count.

Outputs
-------
results/fault_intervals.json
    Per-class intervals (bin and sample resolution), duration totals, FFT result,
    time-grid verification.
data/processed/track_c/class_streams.npy  (5, N, 11) float32
data/processed/track_c/time.npy           (N,) float64
    Cached reconstructed streams for the Track C experiment (all 11 inputs).

Usage
-----
    python src/map_fault_intervals.py
    python src/map_fault_intervals.py --mat-path "data/raw/combined_test_dataset found by me on zondo.mat"
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.io import loadmat

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MAT = (
    Path(r"C:\Users\ridhi\OneDrive\Desktop\btp\replication of second paper")
    / "combined_test_dataset found by me on zondo.mat"
)
DEFAULT_OUT = REPO_ROOT / "results" / "fault_intervals.json"
CACHE_DIR = REPO_ROOT / "data" / "processed" / "track_c"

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
INPUT_FEATURES = EXPECTED_FEATURES[1:12]
FEATURE_INDEX = {name: i for i, name in enumerate(INPUT_FEATURES)}

BIN_SECONDS = 0.01              # 10 ms
BIN_SAMPLES = 1_000             # at 100 kHz
DV_THRESHOLD_V = 5.0
DI_THRESHOLD_A = 5.0
NOMINAL_DURATION_S = 18.0
NOMINAL_DT_S = 1e-5
EXPECTED_ROWS_PER_CLASS = 1_800_001


def log(message: str = "") -> None:
    print(message, flush=True)


def _cellstr(cell) -> list[str]:
    out: list[str] = []
    for item in np.asarray(cell).ravel(order="C"):
        value = item
        while isinstance(value, np.ndarray):
            if value.size != 1:
                raise ValueError(f"Unexpected feature_names entry: {value!r}")
            value = value.item()
        out.append(str(value).strip())
    return out


def find_mat_file(cli_path: str | None) -> Path:
    if cli_path:
        path = Path(cli_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"--mat-path does not exist: {path}")
        return path.resolve()

    candidates = [
        REPO_ROOT / "data" / "raw" / DEFAULT_MAT.name,
        DEFAULT_MAT,
    ]
    for path in candidates:
        if path.is_file():
            log(f"MAT file: {path}")
            return path.resolve()
    raise FileNotFoundError(
        "Could not locate the MAT file. Pass --mat-path explicitly.\n"
        f"Tried: {[str(p) for p in candidates]}"
    )


def load_class_streams(mat_path: Path):
    """Return one shared time grid and (5, N, 11) float32 feature streams."""
    log("=" * 88)
    log("LOADING RAW MAT FILE")
    log("=" * 88)
    t0 = time.time()
    mat = loadmat(str(mat_path), variable_names=["all_test_data", "feature_names"])
    log(f"loadmat finished in {time.time() - t0:.1f} s")

    if "all_test_data" not in mat or "feature_names" not in mat:
        raise KeyError("MAT file must contain 'all_test_data' and 'feature_names'.")
    feature_names = _cellstr(mat["feature_names"])
    if feature_names != EXPECTED_FEATURES:
        raise ValueError(
            "Column order mismatch.\n"
            f"  expected: {EXPECTED_FEATURES}\n"
            f"  actual  : {feature_names}"
        )

    data = np.asarray(mat["all_test_data"])
    log(f"all_test_data: shape={data.shape}, dtype={data.dtype}")
    if data.ndim != 2 or data.shape[1] != len(EXPECTED_FEATURES):
        raise ValueError(f"Expected (N, 13) data, got {data.shape}")

    labels_raw = data[:, 12]
    if not np.all(labels_raw == np.floor(labels_raw)):
        raise ValueError("Labels are not integers.")
    labels = labels_raw.astype(np.int32)
    unique, counts = np.unique(labels, return_counts=True)
    log(f"Class counts: {dict(zip(unique.tolist(), counts.tolist()))}")
    if unique.tolist() != list(range(NUM_CLASSES)):
        raise ValueError(f"Expected labels 0..4, got {unique.tolist()}")

    streams = np.empty(
        (NUM_CLASSES, EXPECTED_ROWS_PER_CLASS, len(INPUT_FEATURES)), dtype=np.float32
    )
    shared_time: np.ndarray | None = None

    for label in range(NUM_CLASSES):
        t1 = time.time()
        class_indices = np.flatnonzero(labels == label)
        order = np.argsort(data[class_indices, 0], kind="stable")
        sorted_indices = class_indices[order]

        times = data[sorted_indices, 0].astype(np.float64, copy=True)
        X = data[sorted_indices, 1:12].astype(np.float32, copy=False)
        if X.shape != (EXPECTED_ROWS_PER_CLASS, len(INPUT_FEATURES)):
            raise RuntimeError(f"Class {label}: unexpected X shape {X.shape}")
        if not np.isfinite(X).all() or not np.isfinite(times).all():
            raise RuntimeError(f"Class {label}: NaN/Inf in reconstructed stream")
        if np.any(np.diff(times) <= 0):
            raise RuntimeError(f"Class {label}: time is not strictly ascending")

        if shared_time is None:
            shared_time = times
        elif len(times) != len(shared_time) or not np.allclose(
            times, shared_time, rtol=0.0, atol=1e-9
        ):
            raise RuntimeError(f"Class {label}: time grid differs from Class 0")

        streams[label] = X
        log(
            f"  class {label} ({CLASS_NAMES[label]}): {X.shape[0]:,} samples, "
            f"time [{times[0]:.7g}, {times[-1]:.7g}] s ({time.time() - t1:.1f} s)"
        )
        del class_indices, order, sorted_indices, X
        if label != 0:
            del times

    del data, labels, labels_raw, mat
    gc.collect()
    assert shared_time is not None
    return shared_time, streams


def bin_max(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Max of a per-sample vector in each 10 ms bin (last bin includes the final sample)."""
    usable = n_bins * BIN_SAMPLES
    if len(values) < usable:
        raise ValueError(f"Need {usable:,} samples for {n_bins} bins, got {len(values):,}")
    out = values[:usable].reshape(n_bins, BIN_SAMPLES).max(axis=1)
    if len(values) > usable:
        out[-1] = max(out[-1], float(np.max(values[usable:])))
    return out


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of True runs."""
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(edges[i]), int(edges[i + 1] - 1)) for i in range(0, len(edges), 2)]


def analyse_frequency(va: np.ndarray, dt: float) -> dict:
    """Dominant non-DC FFT peak of Class 0 Va."""
    x = va.astype(np.float64, copy=True)
    x -= x.mean()
    n = len(x)
    spectrum = np.abs(rfft(x))
    freqs = rfftfreq(n, d=dt)
    spectrum[0] = 0.0
    # Ignore sub-Hz leakage near DC.
    spectrum[freqs < 0.5] = 0.0
    order = np.argsort(spectrum)[::-1][:8]
    peaks = [
        {
            "frequency_hz": float(freqs[i]),
            "magnitude": float(spectrum[i]),
            "relative_to_max": float(spectrum[i] / spectrum[order[0]]),
        }
        for i in order
    ]
    return {
        "n_samples": int(n),
        "dt_s": float(dt),
        "frequency_resolution_hz": float(1.0 / (n * dt)),
        "dominant_frequency_hz": float(freqs[order[0]]),
        "top_peaks": peaks,
        "magnitude_at_50hz": float(spectrum[int(round(50.0 * n * dt))]),
        "magnitude_at_60hz": float(spectrum[int(round(60.0 * n * dt))]),
        "fundamental": "50 Hz" if abs(freqs[order[0]] - 50.0) < abs(freqs[order[0]] - 60.0) else "60 Hz",
    }


def verify_time_grid(times: np.ndarray) -> dict:
    dt = np.diff(times)
    expected = NOMINAL_DT_S
    error = np.abs(dt - expected)
    unique_rounded = np.unique(np.round(dt, 12))
    n_expected = int(round(NOMINAL_DURATION_S / expected)) + 1
    return {
        "n_samples": int(len(times)),
        "n_samples_expected_for_18s_at_1e-5": n_expected,
        "time_first_s": float(times[0]),
        "time_last_s": float(times[-1]),
        "duration_s": float(times[-1] - times[0]),
        "dt_min_s": float(dt.min()),
        "dt_median_s": float(np.median(dt)),
        "dt_max_s": float(dt.max()),
        "max_abs_dt_error_s": float(error.max()),
        "n_dt_exactly_1e-5": int((dt == expected).sum()),
        "n_dt_within_1e-12": int((error <= 1e-12).sum()),
        "n_unique_dt_rounded_12dp": int(len(unique_rounded)),
        "sample_rate_hz_median": float(1.0 / np.median(dt)),
        "dt_is_exact_1e-5": bool(error.max() == 0.0),
        "dt_is_exact_to_1e-12": bool(error.max() <= 1e-12),
    }


def analyse_faults(times: np.ndarray, streams: np.ndarray) -> tuple[dict, dict]:
    n = len(times)
    n_bins = int(round(NOMINAL_DURATION_S / BIN_SECONDS))
    if n != EXPECTED_ROWS_PER_CLASS:
        raise RuntimeError(f"Expected {EXPECTED_ROWS_PER_CLASS:,} samples, got {n:,}")

    va_idx = FEATURE_INDEX["Va"]
    vb_idx = FEATURE_INDEX["Vb"]
    vc_idx = FEATURE_INDEX["Vc"]
    ia_idx = FEATURE_INDEX["Ia"]
    ib_idx = FEATURE_INDEX["Ib"]
    ic_idx = FEATURE_INDEX["Ic"]
    v_cols = [va_idx, vb_idx, vc_idx]
    i_cols = [ia_idx, ib_idx, ic_idx]

    normal_v = streams[0][:, v_cols].astype(np.float64)
    normal_i = streams[0][:, i_cols].astype(np.float64)

    per_class: dict[int, dict] = {}
    for label in range(1, NUM_CLASSES):
        t1 = time.time()
        fault_v = streams[label][:, v_cols].astype(np.float64)
        fault_i = streams[label][:, i_cols].astype(np.float64)

        dv = np.max(np.abs(fault_v - normal_v), axis=1)
        di = np.max(np.abs(fault_i - normal_i), axis=1)
        dv_bin = bin_max(dv, n_bins)
        di_bin = bin_max(di, n_bins)
        active_bin = (dv_bin > DV_THRESHOLD_V) | (di_bin > DI_THRESHOLD_A)

        runs = contiguous_runs(active_bin)
        intervals: list[dict] = []
        for bin_start, bin_end in runs:
            first_sample = bin_start * BIN_SAMPLES
            last_sample_exclusive = min((bin_end + 1) * BIN_SAMPLES, n)
            sample_active = (dv[first_sample:last_sample_exclusive] > DV_THRESHOLD_V) | (
                di[first_sample:last_sample_exclusive] > DI_THRESHOLD_A
            )
            violating = np.flatnonzero(sample_active)
            if len(violating):
                sample_start = first_sample + int(violating[0])
                sample_last = first_sample + int(violating[-1])
            else:  # theoretical fallback; should not happen
                sample_start = first_sample
                sample_last = last_sample_exclusive - 1

            t_start_bin = bin_start * BIN_SECONDS
            t_end_bin = (bin_end + 1) * BIN_SECONDS
            t_start = float(times[sample_start])
            t_end = float(times[sample_last] + NOMINAL_DT_S)
            intervals.append({
                "bin_start": int(bin_start),
                "bin_end": int(bin_end),
                "t_start_bin_s": float(t_start_bin),
                "t_end_bin_s": float(t_end_bin),
                "t_start_s": t_start,
                "t_end_s": t_end,
                "duration_s": float(t_end - t_start),
                "sample_start": int(sample_start),
                "sample_end_exclusive": int(sample_last + 1),
                "n_samples": int(sample_last + 1 - sample_start),
                "peak_dv_v": float(dv[sample_start:sample_last + 1].max()),
                "peak_di_a": float(di[sample_start:sample_last + 1].max()),
            })

        total_active = float(sum(item["duration_s"] for item in intervals))
        per_class[label] = {
            "class_name": CLASS_NAMES[label],
            "n_bins_active": int(active_bin.sum()),
            "n_intervals": len(intervals),
            "intervals": intervals,
            "total_active_s": total_active,
            "total_active_pct_of_18s": float(100.0 * total_active / NOMINAL_DURATION_S),
            "recording_s": NOMINAL_DURATION_S,
        }
        log(
            f"Class {label} ({CLASS_NAMES[label]}): {len(intervals)} interval(s), "
            f"{total_active:.6f} s active "
            f"({100.0 * total_active / NOMINAL_DURATION_S:.3f}% of 18 s) "
            f"[{time.time() - t1:.1f} s]"
        )
        del fault_v, fault_i, dv, di, dv_bin, di_bin, active_bin
        gc.collect()

    # Union of all fault-active time spans, used as matched Normal intervals.
    union: list[tuple[float, float]] = []
    for label in range(1, NUM_CLASSES):
        for item in per_class[label]["intervals"]:
            union.append((item["t_start_s"], item["t_end_s"]))
    union.sort()
    merged: list[list[float]] = []
    for start, end in union:
        if merged and start <= merged[-1][1] + 1e-12:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    normal_intervals = [
        {
            "t_start_s": float(start),
            "t_end_s": float(end),
            "duration_s": float(end - start),
        }
        for start, end in merged
    ]

    summary = {
        "class_0_matched_normal_intervals": normal_intervals,
        "class_0_matched_normal_total_s": float(sum(i["duration_s"] for i in normal_intervals)),
    }
    return per_class, summary


def save_cache(times: np.ndarray, streams: np.ndarray) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    time_path = CACHE_DIR / "time.npy"
    stream_path = CACHE_DIR / "class_streams.npy"
    np.save(time_path, times)
    np.save(stream_path, streams)
    return {
        "time": str(time_path),
        "class_streams": str(stream_path),
        "class_streams_shape": [int(v) for v in streams.shape],
        "bytes": int(stream_path.stat().st_size),
    }


def print_report(payload: dict) -> None:
    grid = payload["time_grid"]
    freq = payload["ac_frequency"]

    log("")
    log("=" * 96)
    log("TIME GRID VERIFICATION")
    log("=" * 96)
    log(f"  samples                    : {grid['n_samples']:,} "
        f"(expected {grid['n_samples_expected_for_18s_at_1e-5']:,})")
    log(f"  time span                  : [{grid['time_first_s']:.12g}, "
        f"{grid['time_last_s']:.12g}] s  (duration {grid['duration_s']:.12g} s)")
    log(f"  dt min / median / max      : {grid['dt_min_s']:.12g} / "
        f"{grid['dt_median_s']:.12g} / {grid['dt_max_s']:.12g} s")
    log(f"  max |dt - 1e-5|            : {grid['max_abs_dt_error_s']:.3e} s")
    log(f"  dt exactly 1e-5            : {grid['dt_is_exact_1e-5']}")
    log(f"  dt exact to 1e-12          : {grid['dt_is_exact_to_1e-12']} "
        f"({grid['n_dt_within_1e-12']:,}/{grid['n_samples'] - 1:,} diffs)")
    log(f"  median sample rate         : {grid['sample_rate_hz_median']:,.3f} Hz")

    log("")
    log("=" * 96)
    log("AC FUNDAMENTAL (Class 0 Va, FFT over 18 s)")
    log("=" * 96)
    log(f"  dominant frequency         : {freq['dominant_frequency_hz']:.6f} Hz "
        f"-> {freq['fundamental']}")
    log(f"  FFT resolution             : {freq['frequency_resolution_hz']:.6f} Hz")
    log("  top peaks:")
    for peak in freq["top_peaks"][:5]:
        log(f"    {peak['frequency_hz']:10.4f} Hz  magnitude={peak['magnitude']:.6g}  "
            f"rel={peak['relative_to_max']:.4f}")

    log("")
    log("=" * 96)
    log("FAULT-ACTIVE INTERVALS (10 ms bins, dv_bin_max > 5 V OR di_bin_max > 5 A)")
    log("=" * 96)
    for label in range(1, NUM_CLASSES):
        item = payload["fault_classes"][str(label)]
        log("")
        log(f"Class {label} - {item['class_name']}")
        log(f"  active bins: {item['n_bins_active']} / 1800   "
            f"intervals: {item['n_intervals']}   "
            f"total active: {item['total_active_s']:.6f} s "
            f"({item['total_active_pct_of_18s']:.3f}% of 18 s)")
        if not item["intervals"]:
            log("  (none)")
            continue
        log("  | # | t_start (s) | t_end (s) | duration (s) | samples | peak dv (V) | peak di (A) |")
        log("  |--:|------------:|----------:|-------------:|--------:|------------:|------------:|")
        for k, iv in enumerate(item["intervals"], start=1):
            log(
                f"  | {k} | {iv['t_start_s']:.5f} | {iv['t_end_s']:.5f} | "
                f"{iv['duration_s']:.5f} | {iv['n_samples']:,} | "
                f"{iv['peak_dv_v']:.6g} | {iv['peak_di_a']:.6g} |"
            )

    log("")
    log("Matched Class 0 Normal intervals (union of all fault-active spans):")
    for k, iv in enumerate(payload["normal_match"]["class_0_matched_normal_intervals"], start=1):
        log(f"  {k}: [{iv['t_start_s']:.5f}, {iv['t_end_s']:.5f}] s "
            f"({iv['duration_s']:.5f} s)")
    log(f"  total: {payload['normal_match']['class_0_matched_normal_total_s']:.6f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Map exact sub-second fault-active intervals.")
    parser.add_argument("--mat-path", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    parser.add_argument("--no-cache", action="store_true",
                        help="Do not write the cached Track C streams.")
    args = parser.parse_args()

    t_all = time.time()
    mat_path = find_mat_file(args.mat_path)
    times, streams = load_class_streams(mat_path)

    grid = verify_time_grid(times)
    freq = analyse_frequency(streams[0][:, FEATURE_INDEX["Va"]], grid["dt_median_s"])
    fault_classes, normal_match = analyse_faults(times, streams)

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mat_path": str(mat_path),
        "feature_names": EXPECTED_FEATURES,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "detection": {
            "bin_seconds": BIN_SECONDS,
            "bin_samples": BIN_SAMPLES,
            "n_bins": int(round(NOMINAL_DURATION_S / BIN_SECONDS)),
            "dv_threshold_v": DV_THRESHOLD_V,
            "di_threshold_a": DI_THRESHOLD_A,
            "rule": "contiguous bins with dv_bin_max > 5.0 V OR di_bin_max > 5.0 A",
            "reference_class": 0,
            "edge_refinement": "first/last violating sample inside the boundary bins",
        },
        "time_grid": grid,
        "ac_frequency": freq,
        "fault_classes": {str(k): v for k, v in fault_classes.items()},
        "normal_match": normal_match,
    }

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print_report(payload)

    if not args.no_cache:
        cache = save_cache(times, streams)
        log("")
        log("Cached Track C streams:")
        log(f"  time          : {cache['time']}")
        log(f"  class_streams : {cache['class_streams']} "
            f"{tuple(cache['class_streams_shape'])}")

    log("")
    log(f"Saved interval map: {out_path}")
    log(f"Total elapsed: {time.time() - t_all:.1f} s")


if __name__ == "__main__":
    main()
