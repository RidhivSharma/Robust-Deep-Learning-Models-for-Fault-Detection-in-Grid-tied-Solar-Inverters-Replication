"""
Publication-ready figures for the C2a/C2b true fault-active benchmark.

Reads
-----
results/final_benchmark_results.json   (written by src/run_full_benchmark.py)
results/track_a_metrics.json           (raw full-stream Track A baseline)
results/fault_intervals.json           (exact detected fault-active intervals)
results/fault_timeline.json            (1-s activity audit of the raw streams)

Writes (300 DPI, results/figures/)
----------------------------------
fig1_fault_timeline.png
fig2_model_comparison.png
fig3_confusion_matrices_c2b.png
fig4_noise_robustness.png

Usage
-----
    python src/plot_results.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

BENCHMARK_JSON = RESULTS_DIR / "final_benchmark_results.json"
TRACK_A_JSON = RESULTS_DIR / "track_a_metrics.json"
INTERVALS_JSON = RESULTS_DIR / "fault_intervals.json"
TIMELINE_JSON = RESULTS_DIR / "fault_timeline.json"

MODEL_ORDER = ("lstm", "bilstm", "cnn_lstm")
MODEL_LABELS = {
    "lstm": "LSTM",
    "bilstm": "Bi-LSTM",
    "cnn_lstm": "CNN-LSTM",
}
CLASS_LABELS = {
    0: "Normal",
    1: "SLG A-G",
    2: "SLG B-G",
    3: "SLG C-G",
    4: "Three-phase A-B-C",
}
CLASS_SHORT = {
    0: "Normal",
    1: "A-G",
    2: "B-G",
    3: "C-G",
    4: "A-B-C",
}
CLASS_COLORS = {
    1: "#0072B2",
    2: "#D55E00",
    3: "#009E73",
    4: "#CC79A7",
}
MODEL_COLORS = {
    "lstm": "#0072B2",
    "bilstm": "#D55E00",
    "cnn_lstm": "#009E73",
}
SOURCE_COLORS = {
    "Paper Reported": "#7F7F7F",
    "Track A (Raw)": "#E69F00",
    "C2a (Active, 100% overlap)": "#56B4E9",
    "C2b (Active, Leak-Free)": "#009E73",
}
ACTIVITY_COLORS = {
    "active": "#4D4D4D",
    "near_identical": "#F0E442",
    "identical": "#D9D9D9",
    "transitional": "#E69F00",
}
ACTIVITY_LABELS = {
    "active": "1-s bin: active",
    "near_identical": "1-s bin: near-identical",
    "identical": "1-s bin: identical",
    "transitional": "1-s bin: transitional",
}

DPI = 300


def log(message: str = "") -> None:
    print(message, flush=True)


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    size_kb = path.stat().st_size / 1024
    log(f"  saved {path.name:<34} {size_kb:8.1f} KB")
    return path


# ---------------------------------------------------------------------------
# Figure 1 - fault timeline
# ---------------------------------------------------------------------------


def track_a_activity_counts(timeline: dict) -> dict[str, int]:
    """Reproduce the exact Track A validation split and its 1-s activity audit.

    Track A uses 89,996 windows per class, stratified 80/20 with seed 42.
    The activity of a window is taken from the 1-s bin containing its centre.
    This gives the 43.3% inactive-window statistic quoted in the report:
    14,922 identical + 24,050 near-identical = 38,972 / 89,996.
    """
    windows_per_class = 89_996
    indices = np.arange(5 * windows_per_class)
    y_all = np.repeat(np.arange(5), windows_per_class)
    _, idx_val, _, y_val = train_test_split(
        indices, y_all, test_size=0.2, random_state=42, stratify=y_all
    )
    classes = (idx_val // windows_per_class).astype(np.int64)
    positions = idx_val % windows_per_class
    centers = positions * 0.0002 + 0.0005   # W=100 at 10 kHz, S=20 -> 0.2 ms grid
    bins = np.floor(centers).astype(np.int64)

    activity = {
        (int(row["class"]), int(row["bin_start_s"])): row["activity"]
        for row in timeline["rows"]
    }
    counts = {"active": 0, "near_identical": 0, "identical": 0, "transitional": 0, "normal": 0}
    for class_id, bin_id in zip(classes, bins):
        if int(class_id) == 0:
            counts["normal"] += 1
        else:
            counts[activity[(int(class_id), int(bin_id))]] += 1
    total = sum(counts.values())
    if total != len(y_val) or total != 89_996:
        raise RuntimeError(f"Unexpected Track A validation window total: {total}")
    return counts


def figure_fault_timeline() -> None:
    intervals_payload = load_json(INTERVALS_JSON)
    timeline = load_json(TIMELINE_JSON)
    counts = track_a_activity_counts(timeline)
    total_windows = sum(counts.values())
    inactive = counts["identical"] + counts["near_identical"]
    inactive_pct = 100.0 * inactive / total_windows

    fig = plt.figure(figsize=(14.0, 7.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[4.0, 1.15], hspace=0.62)
    ax = fig.add_subplot(gs[0])
    ax_bar = fig.add_subplot(gs[1])

    y_positions = {1: 3.0, 2: 2.0, 3: 1.0, 4: 0.0}
    for label in range(1, 5):
        y = y_positions[label]
        color = CLASS_COLORS[label]
        ax.barh(
            y,
            18.0,
            left=0.0,
            height=0.64,
            color="#F2F2F2",
            edgecolor="#D0D0D0",
            linewidth=0.6,
            zorder=1,
        )
        exact = intervals_payload["fault_classes"][str(label)]["intervals"]
        for item in exact:
            start = float(item["t_start_s"])
            end = float(item["t_end_s"])
            ax.broken_barh(
                [(start, end - start)],
                (y - 0.32, 0.64),
                facecolors=color,
                edgecolors="white",
                linewidth=1.0,
                zorder=3,
            )
            duration = end - start
            if duration >= 0.9:
                ax.text(
                    start + duration / 2,
                    y,
                    f"{duration:.2f} s",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8.2,
                    fontweight="bold",
                    zorder=4,
                )

    ax.axvline(6.0, color="#333333", linestyle="--", linewidth=1.1, zorder=5)
    ax.text(
        6.12,
        3.66,
        "fault campaign starts at 6.0 s",
        fontsize=8.8,
        color="#333333",
        ha="left",
        va="bottom",
    )
    ax.set_xlim(0, 18)
    ax.set_ylim(-0.55, 3.72)
    ax.set_yticks([y_positions[label] for label in range(4, 0, -1)])
    ax.set_yticklabels(
        [f"Class {label}: {CLASS_LABELS[label]}" for label in range(4, 0, -1)]
    )
    ax.set_xlabel("Time (s)")
    ax.set_xticks(np.arange(0, 19, 1))
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", visible=False)
    ax.set_title(
        "Detected fault-active intervals in the 0-18 s HIL recordings\n"
        "(10 kHz benchmark basis: classes 1-4, exact interval map)",
        pad=10,
    )

    class_handles = [
        Patch(facecolor=CLASS_COLORS[label], label=CLASS_LABELS[label])
        for label in range(1, 5)
    ]
    ax.legend(
        handles=class_handles,
        title="Exact fault-active interval",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=4,
        fontsize=8.6,
        title_fontsize=8.8,
        columnspacing=1.6,
    )

    # Bottom composition bar: exactly where 43.3% comes from.
    ax_bar.set_xlim(0, total_windows)
    ax_bar.set_ylim(-0.6, 0.6)
    ax_bar.set_yticks([])
    ax_bar.grid(False)

    segments = [
        ("Fault-active", counts["active"], "#4D4D4D"),
        ("Fault-labeled but inactive", inactive, "#E69F00"),
        ("Class 0 Normal", counts["normal"], "#BDBDBD"),
    ]
    left = 0
    for title, value, color in segments:
        ax_bar.barh(
            0, value, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.2
        )
        pct = 100.0 * value / total_windows
        label = f"{title}\n{value:,} ({pct:.1f}%)"
        ax_bar.text(
            left + value / 2,
            0,
            label,
            ha="center",
            va="center",
            fontsize=8.6,
            color="white" if color != "#E69F00" else "#1A1A1A",
            fontweight="bold",
            linespacing=1.25,
        )
        left += value

    ax_bar.set_xlabel(f"Track A validation windows (n = {total_windows:,})")
    ax_bar.set_title(
        f"Raw full-stream label audit: {inactive_pct:.1f}% of validation windows "
        "carry a fault label but contain no fault signal",
        fontsize=10.2,
        pad=6,
    )
    ax_bar.text(
        0.0,
        -0.62,
        "Window activity is read from the 1-s fault-vs-normal audit "
        "(results/fault_timeline.json): identical + near-identical = inactive.",
        transform=ax_bar.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
        color="#555555",
    )

    fig.suptitle(
        "Why full-stream fault labels are noisy: long inactive stretches inside "
        "fault-class recordings",
        fontsize=13.5,
        y=0.995,
    )
    save(fig, "fig1_fault_timeline.png")


# ---------------------------------------------------------------------------
# Figure 2 - model comparison
# ---------------------------------------------------------------------------


def figure_model_comparison() -> None:
    benchmark = load_json(BENCHMARK_JSON)
    track_a = load_json(TRACK_A_JSON)

    sources = [
        "Paper Reported",
        "Track A (Raw)",
        "C2a (Active, 100% overlap)",
        "C2b (Active, Leak-Free)",
    ]

    accuracy = {source: [] for source in sources}
    macro_f1 = {source: [] for source in sources}
    for name in MODEL_ORDER:
        paper = benchmark["paper_reference"]["models"][name]
        accuracy["Paper Reported"].append(100.0 * paper["accuracy"])
        macro_f1["Paper Reported"].append(100.0 * paper["macro_f1"])
        accuracy["Track A (Raw)"].append(
            100.0 * track_a["models"][name]["metrics"]["accuracy"]
        )
        macro_f1["Track A (Raw)"].append(
            100.0 * track_a["models"][name]["metrics"]["macro_f1"]
        )
        for source, protocol in (
            ("C2a (Active, 100% overlap)", "c2a"),
            ("C2b (Active, Leak-Free)", "c2b"),
        ):
            metrics = benchmark["models"][protocol][name]["metrics"]
            accuracy[source].append(100.0 * metrics["accuracy"])
            macro_f1[source].append(100.0 * metrics["macro_f1"])

    x = np.arange(len(MODEL_ORDER))
    width = 0.19
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.9), sharey=True)

    for ax, values, title in (
        (axes[0], accuracy, "Accuracy (%)"),
        (axes[1], macro_f1, "Macro F1 (%)"),
    ):
        for index, source in enumerate(sources):
            offset = (index - (len(sources) - 1) / 2) * width
            bars = ax.bar(
                x + offset,
                values[source],
                width=width,
                color=SOURCE_COLORS[source],
                edgecolor="white",
                linewidth=0.7,
                label=source,
                zorder=3,
            )
            for bar, value in zip(bars, values[source]):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 1.2,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                    rotation=90,
                    color="#222222",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[name] for name in MODEL_ORDER], fontsize=10.5)
        ax.set_ylim(0, 112)
        ax.set_title(title, pad=8)
        ax.grid(axis="y", alpha=0.3)
        ax.grid(axis="x", visible=False)
        ax.axhline(20.0, color="#999999", linestyle=":", linewidth=0.9, zorder=1)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        "Paper-reported vs. raw full-stream vs. true fault-active benchmarks",
        fontsize=13.5,
        y=0.99,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=4,
        fontsize=9.0,
        title="Evaluation protocol",
        title_fontsize=9.2,
    )
    fig.text(
        0.5,
        0.015,
        "Track A (Raw): 449,980 full-stream windows; 43.3% of validation windows are "
        "fault-labelled but contain no fault signal (chance = 20%).\n"
        "C2a: random 80/20 over active windows (100% train/val overlap)   |   "
        "C2b: chronological 80/20 per interval + 100-sample guard (0% overlap).",
        ha="center",
        va="bottom",
        fontsize=7.9,
        color="#444444",
    )
    fig.subplots_adjust(top=0.80, bottom=0.17, wspace=0.08)
    save(fig, "fig2_model_comparison.png")


# ---------------------------------------------------------------------------
# Figure 3 - C2b confusion matrices
# ---------------------------------------------------------------------------


def figure_confusion_matrices() -> None:
    benchmark = load_json(BENCHMARK_JSON)
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))
    last_image = None

    for ax, name in zip(axes, MODEL_ORDER):
        metrics = benchmark["models"]["c2b"][name]["metrics"]
        cm = np.asarray(metrics["confusion_matrix"]["matrix"], dtype=np.float64)
        row_sums = cm.sum(axis=1, keepdims=True)
        normalized = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

        last_image = ax.imshow(normalized, vmin=0.0, vmax=1.0, cmap="Blues", aspect="equal")
        for i in range(normalized.shape[0]):
            for j in range(normalized.shape[1]):
                value = normalized[i, j]
                color = "white" if value > 0.55 else "#1A1A1A"
                ax.text(
                    j,
                    i,
                    f"{100.0 * value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    color=color,
                    fontweight="bold" if i == j else "normal",
                )
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels([CLASS_SHORT[i] for i in range(5)], rotation=22, ha="right", fontsize=8.4)
        ax.set_yticklabels([CLASS_SHORT[i] for i in range(5)], fontsize=8.4)
        ax.set_xlabel("Predicted label")
        if name == "lstm":
            ax.set_ylabel("True label")
        ax.set_title(
            f"{MODEL_LABELS[name]}\nAcc {100.0 * metrics['accuracy']:.2f}% | "
            f"Macro F1 {100.0 * metrics['macro_f1']:.2f}%",
            fontsize=10.2,
        )
        ax.grid(False)

    if last_image is not None:
        colorbar = fig.colorbar(last_image, ax=axes, fraction=0.026, pad=0.02)
        colorbar.set_label("Row-normalized fraction", fontsize=9.0)
        colorbar.ax.tick_params(labelsize=8.0)

    fig.suptitle(
        "Leak-free C2b benchmark: row-normalized confusion matrices (%) on 3,885 "
        "held-out fault-active windows",
        fontsize=13.0,
        y=1.03,
    )
    save(fig, "fig3_confusion_matrices_c2b.png")


# ---------------------------------------------------------------------------
# Figure 4 - noise robustness
# ---------------------------------------------------------------------------


def figure_noise_robustness() -> None:
    benchmark = load_json(BENCHMARK_JSON)
    noise = benchmark["noise_robustness"]["results"]

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    label_offsets = {"lstm": -11, "bilstm": 9, "cnn_lstm": 0}
    for name in MODEL_ORDER:
        levels = noise[name]
        x = [item["noise_percent"] for item in levels]
        y = [100.0 * item["accuracy"] for item in levels]
        ax.plot(
            x,
            y,
            marker="o",
            markersize=6.8,
            linewidth=2.0,
            color=MODEL_COLORS[name],
            label=MODEL_LABELS[name],
            zorder=3,
        )
        ax.annotate(
            f"{y[-1]:.2f}%",
            xy=(x[-1], y[-1]),
            xytext=(7, label_offsets[name]),
            textcoords="offset points",
            fontsize=8.6,
            color=MODEL_COLORS[name],
            va="center",
            fontweight="bold",
        )

    all_values = [
        100.0 * item["accuracy"]
        for name in MODEL_ORDER
        for item in noise[name]
    ]
    lower = max(0.0, np.floor((min(all_values) - 1.5) / 5.0) * 5.0)
    ax.set_ylim(lower, 100.8)
    ax.set_xlim(-0.8, 21.8)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Additive Gaussian noise, σ (% of feature std)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "Noise robustness on the leak-free C2b validation set\n"
        "(zero-mean Gaussian noise added to z-scored features, seed 42)",
        pad=9,
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9.5)
    ax.text(
        0.99,
        0.02,
        f"{len(noise[MODEL_ORDER[0]])} noise levels | "
        f"n = {noise[MODEL_ORDER[0]][0]['n_val_samples']:,} windows",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#666666",
    )
    fig.tight_layout()
    save(fig, "fig4_noise_robustness.png")


# ---------------------------------------------------------------------------


def main() -> None:
    set_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    log("Generating publication figures (300 DPI)...")
    figure_fault_timeline()
    figure_model_comparison()
    figure_confusion_matrices()
    figure_noise_robustness()
    log("")
    log(f"Figures written to: {FIGURES_DIR.resolve()}")
    for path in sorted(FIGURES_DIR.glob("fig*.png")):
        log(f"  {path.name:<34} {path.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
