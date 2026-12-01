<table>
<tr>
<td width="58%" valign="top">
<h1>Solar Inverter Fault Diagnosis</h1>
<p><strong>Forensic replication, leakage audit, and leak-free benchmark</strong></p>
<p><code>100 kHz → 10 kHz</code> · <code>5-Class Fault Diagnosis</code> · <code>0% Leakage Audit</code> · <code>PyTorch</code></p>
<p>Independent replication of the IEEE GreenTech 2026 five-class solar-inverter fault dataset, built from the distributed MATLAB stream rather than from the published summary. The audit resolves the 100 kHz acquisition grid, reconstructs the exact fault-active intervals, quantifies the overlapping-window leakage in the paper-matched protocol, and retrains LSTM, Bi-LSTM, and CNN-LSTM under identical settings. The leak-free C2b result is the primary benchmark: Bi-LSTM 97.99% accuracy, LSTM 97.71%, CNN-LSTM 96.45%, with 0.00% train/validation overlap.</p>
<p><code>IEEE GreenTech 2026</code> · DOI <code>10.1109/GreenTech68285.2026.11471570</code> · Dataset <code>Zenodo 19463598</code></p>
</td>
<td width="42%" align="right" valign="top">
<img src="assets/hero_3d_network.svg" width="380" alt="Isometric four-plane neural network: input 100 by 11, Conv1D features, LSTM or Bi-LSTM, and a five-class fault head, with white current pulses flowing from top to bottom.">
</td>
</tr>
</table>

---

## 1. Executive Summary & Key Findings

**1. The raw labels are not aligned with fault physics.** In the paper-matched Track A validation split, 14,922 windows fall in identical 1-second bins and 24,050 in near-identical bins: 38,972 of 89,996 windows (43.30%) carry a fault label but contain no measurable fault signal. Track A accuracy is 49.36% for LSTM, 50.01% for Bi-LSTM, and 49.79% for CNN-LSTM; macro F1 is 48.99%, 50.27%, and 49.87%, respectively.

**2. The acquisition grid is 100 kHz, not 10 kHz.** The `.mat` time axis contains 1,800,001 samples per class over 18.0 s. Median `dt` is 9.999999999621423e-06 s and median sample rate is 100,000.00000378577 Hz. A 100-sample window is 1 ms on the raw stream. The 10 kHz rate is a 10× decimation used for C2a and C2b, where 100 samples is 10 ms.

**3. The documented fault schedule does not match the stream.** Fault activity begins at 6.0 s, not at the README's 7/9/12/16 s injection points. Classes 1–3 are active in three spans around [6, 8], [9, 11], and [16, 18] seconds; Class 4 is active in [6.00001, 7.14244], [8.00001, 9.23106], and [11.00001, 18.00000] seconds. Exact edges are in Table 2.

**4. Leak-free evaluation reverses the paper ranking.** With `S=20 < W=100`, the paper-matched C2a split has 100.00% validation-window overlap (3,928 / 3,928) and saturates at 97.94–99.44% accuracy. C2b enforces per-interval chronological splits with a 100-sample guard and 0.00% overlap (0 / 3,885). The C2b ranking is Bi-LSTM 97.99% > LSTM 97.71% > CNN-LSTM 96.45%, versus the paper's CNN-LSTM 99.01% > Bi-LSTM 98.52% > LSTM 83.85%.

---

## 2. Forensic Dataset Audit

The raw MAT file stores 9,000,005 rows in `all_test_data` (`time`, `Va`–`THD`, `label`) with globally shuffled rows. Each class contains exactly 1,800,001 samples on a unique 0–18 s grid. Grouping by label and sorting by `time` reconstructs five continuous streams; the raw row order is not a time order.

The interval detector compares each fault class against Class 0 sample by sample:

- `dv(t) = max(|Va_fault − Va_normal|, |Vb_fault − Vb_normal|, |Vc_fault − Vc_normal|)`
- `di(t) = max(|Ia_fault − Ia_normal|, |Ib_fault − Ib_normal|, |Ic_fault − Ic_normal|)`
- Values are aggregated into 10 ms bins of 1,000 samples at 100 kHz, giving 1,800 bins over 0–18 s.
- A bin is active when `dv_bin_max > 5.0 V` or `di_bin_max > 5.0 A`.
- Contiguous active bins are merged, and each outer edge is refined to the first or last violating sample.

### 2.1 Claimed versus measured

**Table 1.** README/paper claims compared with the distributed `.mat` stream.

| Audit item | README / paper claim | Measured in the `.mat` stream |
|:--|:--|:--|
| Sampling rate | 10 kHz | **100 kHz**; `sample_rate_hz_median = 100000.00000378577` |
| Time step `dt` | 1e-4 s implied by 10 kHz | Median `9.999999999621423e-06 s`; range `9.999999997845066e-06` to `1.0000000003174137e-05` s; maximum absolute error from 1e-5 is `3.1741356911569804e-15` s. All 1,800,000 differences are within 1e-12; only 2 are exactly 1e-5. |
| Raw sample count | ~9,000,005 sliding-window sequences | **9,000,005 raw rows**; 1,800,001 samples per class; 18.0 s per class. Windows are created only by preprocessing. |
| AC fundamental | 50 Hz nominal grid (implicit) | Dominant FFT peak at **49.99997222413054 Hz**; 50 Hz magnitude `279251429.4408381`, 60 Hz magnitude `999.5219566784925`. FFT resolution is `0.055555524693478374 Hz`. |
| Fault schedule | A–G at 7 s; B–G at 9 s; C–G at 12 s; three-phase at 12 s and 16 s | Fault campaign starts at **6.00001 s**; every class has three detected active intervals. Exact `[t_start, t_end]` values are in Table 2. |
| Window semantics | `W=100` samples = 10 ms at 10 kHz | Raw 100 kHz: `W=100` = **1 ms**. Decimated 10 kHz: `W=100` = **10 ms**. |

**Table 2.** Exact detected fault-active intervals. Times are seconds. Share of 18 s is `duration_s / 18.0`; percentages are rounded, and class totals use `total_active_pct_of_18s` from `results/fault_intervals.json`.

| Class | Interval | `t_start` (s) | `t_end` (s) | Duration (s) | Share of 18 s |
|:--|:--:|--:|--:|--:|--:|
| **1 — SLG A-G** | 1 | 6.00006 | 8.00036 | 2.00030 | 11.113% |
| | 2 | 9.00006 | 11.00036 | 2.00030 | 11.113% |
| | 3 | 16.00006 | 18.00000 | 1.99994 | 11.111% |
| **Class 1 total** | | | | **6.000540** | **33.336%** |
| **2 — SLG B-G** | 1 | 6.00001 | 8.00703 | 2.00702 | 11.150% |
| | 2 | 9.00001 | 11.00703 | 2.00702 | 11.150% |
| | 3 | 16.00001 | 18.00000 | 1.99999 | 11.111% |
| **Class 2 total** | | | | **6.014030** | **33.411%** |
| **3 — SLG C-G** | 1 | 6.00001 | 8.00369 | 2.00368 | 11.132% |
| | 2 | 9.00001 | 11.00369 | 2.00368 | 11.132% |
| | 3 | 16.00001 | 18.00000 | 1.99999 | 11.111% |
| **Class 3 total** | | | | **6.007350** | **33.374%** |
| **4 — Three-phase A-B-C** | 1 | 6.00001 | 7.14244 | 1.14243 | 6.347% |
| | 2 | 8.00001 | 9.23106 | 1.23105 | 6.839% |
| | 3 | 11.00001 | 18.00000 | 6.99999 | 38.889% |
| **Class 4 total** | | | | **9.373470** | **52.075%** |
| **0 — Normal, matched** | 1 | 6.00001 | 18.00000 | 11.99999 | 66.667% |

The matched Normal interval is the union of the fault-active spans, not the full 0–18 s recording. This keeps the Normal operating point aligned with the fault windows and removes the pre-fault ramp-up from the class-balanced benchmark.

![Figure 1: detected fault-active intervals and the raw-label audit](results/figures/fig1_fault_timeline.png)

**Figure 1.** Detected fault-active intervals for Classes 1–4. The lower bar decomposes the Track A validation set: active, fault-labelled but inactive, and Normal. The fault-labelled but inactive segment is the source of the 43.3% statistic.

---

## 3. Experimental Phases & Leakage Audit

**Table 3.** Four evaluation phases. Overlap is measured with the same definition used by the benchmark: a validation window overlaps a training window when their start indices differ by less than `W=100` samples.

| Phase | Data scope | Sampling | `W` | `S` | Split strategy | Train / Val windows | Val overlap | Minimum start gap |
|:--|:--|:--|:--|:--|:--|--:|--:|--:|
| **Track A** | 5 classes, full 0–18 s streams; 449,980 windows | 100 kHz | 100 (1 ms) | 20 (0.2 ms) | random stratified 80/20 over windows | 359,984 / 89,996 | 99.9989% (89,995 / 89,996) | 20 samples (0.2 ms) |
| **C1** | 5 classes, exact fault-active spans; 196,918 windows | 100 kHz | 100 (1 ms) | 20 (0.2 ms) | random stratified 80/20 over windows | 157,534 / 39,384 | 100.00% (39,384 / 39,384) | 20 samples (0.2 ms) |
| **C2a** | 5 classes, exact fault-active spans; 19,637 windows | 10 kHz (10× decimation) | 100 (10 ms) | 20 (2 ms) | random stratified 80/20 over windows | 15,709 / 3,928 | 100.00% (3,928 / 3,928) | 20 samples (2 ms) |
| **C2b** | 5 classes, exact fault-active spans; 19,517 windows | 10 kHz (10× decimation) | 100 (10 ms) | 20 (2 ms) | per-interval chronological 80/20 + 100-sample guard | 15,632 / 3,885 | 0.00% (0 / 3,885) | 202 samples (20.2 ms) |

Track A reproduces the paper's 28,120-iteration training count on the full-stream windows. Because the raw grid is 100 kHz, its 100-sample window is 1 ms; the 10 ms window stated in the README requires the 10× decimation used by C2a and C2b. C1 is the 100 kHz active-window diagnostic and was run with the CNN-LSTM only; it reached 99.61% accuracy and 99.59% macro F1. C2a and C2b are the full three-model benchmark.

### 3.1 Why `S=20 < W=100` creates 100% overlap

A window spans 100 samples. Consecutive windows advance by only 20 samples, so their spans overlap by 80 samples. A random 80/20 split does not preserve interval boundaries: for almost every validation window, a training window starts 20, 40, 60, or 80 samples away. Under the audit rule `|s_val − s_train| < 100`, those pairs are leakage.

C1 and C2a both measure exactly 100.00% overlap with a minimum start gap of 20 samples. At a 20-sample gap, a validation window and a training window share 80 of 100 samples. The model is therefore evaluated on signal that is already present in the training set, not on an unseen time segment. C2a is useful only as a reproduction of the paper-matched protocol; it is not a generalization estimate.

Track A is also leaky by construction: 89,995 of 89,996 validation windows overlap a training window (99.9989%) with a minimum start gap of 20 samples. The single exception is one validation window that has no training start within 100 samples; it does not change the conclusion. Track A and C1 overlap figures are recomputed from their seed-42 stratified splits because the saved arrays do not store window start indices; C2a and C2b values are recorded in `results/final_benchmark_results.json`.

### 3.2 How C2b enforces 0% overlap

C2b splits each contiguous fault interval chronologically:

1. The first 80% of the interval is training data.
2. The next 100 samples form a guard gap.
3. The final 20% is validation data.

With `W=100` and a 100-sample guard, the minimum possible train/validation start gap is `W + guard = 200` samples. The observed minimum is 202 samples (20.2 ms at 10 kHz); the exact per-class minima are 219, 202, 216, 209, and 208 samples. The audit finds 0 of 3,885 validation windows overlapping training windows: 0.00%.

This is a stricter test than a random split but still a single-recording test. Each validation segment is later in time than its corresponding training segment; the model never sees the validation samples, but it does see the same operating condition and fault class earlier in the same interval.

---

## 4. Evaluated Architectures & Training Protocol

### 4.1 Architectures

All models consume `(100, 11)` windows and emit five logits.

**Table 4.** Exact model specifications.

| Model | Layer specification | Trainable parameters | Dropout |
|:--|:--|--:|--:|
| **LSTM** | `LSTM(input_size=11, hidden_size=64, batch_first=True)` → last timestep → `Dropout(0.3)` → `Linear(64, 5)` | 20,037 | 0.3 |
| **Bi-LSTM** | `LSTM(input_size=11, hidden_size=128, batch_first=True, bidirectional=True)` → last timestep → `Linear(256, 5)` | 145,669 | 0.0 |
| **CNN-LSTM** | `Conv1d(11, 16, kernel_size=5, padding=2)` → `ReLU` → `LSTM(input_size=16, hidden_size=64, batch_first=True)` → last timestep → `Linear(64, 5)` | 22,213 | 0.0 |

The CNN-LSTM uses no max pooling. The Bi-LSTM concatenates the final forward and backward states into a 256-dimensional vector before the classifier.

### 4.2 Training protocol

**Table 5.** Shared training configuration.

| Item | Value |
|:--|:--|
| Loss | `CrossEntropyLoss()` |
| Optimizer | `Adam(lr=1e-3)` |
| Scheduler | `StepLR(step_size=5, gamma=0.5)` |
| Gradient clipping | `clip_grad_norm_(max_norm=1.0)` |
| Batch size | 128, `drop_last=True` |
| Epochs | 10 |
| Seed | 42 |
| Normalization | Z-score fit on training windows only |
| Training noise | 5% Gaussian (`sigma=0.05`) on training windows only, after z-scoring |
| Precision | `float32` |
| Device | NVIDIA GeForce GTX 1650, 3.999755859375 GiB; PyTorch 2.11.0+cu128; CUDA 12.8 |

Track A uses 359,984 training windows, 2,812 batches per epoch, and 28,120 iterations. C2a and C2b use 15,709 and 15,632 training windows, 122 batches per epoch, and 1,220 iterations. All reported results are single-seed (42); no multi-seed confidence intervals are included.

---

## 5. Benchmark Results & Engineering Metrics

### 5.1 Paper versus Track A, C2a, and C2b

**Table 6.** Clean validation results. Values are percentages. ΔAcc and ΔF1 are percentage points relative to the paper row for the same architecture. `—` marks the paper reference row.

| Model | Protocol | Accuracy | Macro Precision | Macro Recall | Macro F1 | ΔAcc vs Paper | ΔF1 vs Paper |
|:--|:--|--:|--:|--:|--:|--:|--:|
| **LSTM** | Paper | 83.85 | 84.20 | 83.85 | 83.90 | — | — |
| | Track A | 49.36 | 54.94 | 49.36 | 48.99 | -34.49 | -34.91 |
| | C2a | 97.94 | 97.65 | 97.52 | 97.58 | +14.09 | +13.68 |
| | C2b | 97.71 | 97.63 | 97.95 | 97.74 | +13.86 | +13.84 |
| **Bi-LSTM** | Paper | 98.52 | 98.60 | 98.52 | 98.55 | — | — |
| | Track A | 50.01 | 51.63 | 50.01 | 50.27 | -48.51 | -48.28 |
| | C2a | 99.44 | 99.57 | 99.46 | 99.51 | +0.92 | +0.96 |
| | C2b | 97.99 | 97.94 | 98.26 | 98.05 | -0.53 | -0.50 |
| **CNN-LSTM** | Paper | 99.01 | 99.14 | 99.01 | 99.07 | — | — |
| | Track A | 49.79 | 52.50 | 49.79 | 49.87 | -49.22 | -49.20 |
| | C2a | 99.41 | 99.38 | 99.46 | 99.41 | +0.40 | +0.34 |
| | C2b | 96.45 | 95.93 | 96.55 | 96.14 | -2.56 | -2.93 |

The paper reports accuracy plus precision, recall, and F1; those values are treated as the paper's macro columns. Per-class F1 is not reported in the paper.

C2a is the paper-matched, leaky protocol. Its 97.94–99.44% range is not evidence of generalization: every validation window overlaps a training window. C2b is the defensible benchmark. The ranking changes from CNN-LSTM > Bi-LSTM > LSTM on the paper to Bi-LSTM > LSTM > CNN-LSTM on C2b. CNN-LSTM is the most leakage-sensitive model: 99.41% on C2a to 96.45% on C2b, a 2.97 percentage-point drop, versus 0.23 points for LSTM and 1.45 points for Bi-LSTM.

### 5.2 Per-class F1

**Table 7.** Per-class F1 on the C2a and C2b validation splits. The paper does not report per-class F1.

| Model | Protocol | Normal | SLG A-G | SLG B-G | SLG C-G | 3-ph A-B-C |
|:--|:--|--:|--:|--:|--:|--:|
| LSTM | C2a | 99.46 | 98.34 | 95.28 | 96.42 | 98.39 |
| LSTM | C2b | 98.51 | 97.76 | 98.65 | 98.06 | 95.72 |
| Bi-LSTM | C2a | 99.38 | 99.83 | 99.83 | 99.58 | 98.92 |
| Bi-LSTM | C2b | 98.76 | 98.65 | 97.18 | 99.83 | 95.83 |
| CNN-LSTM | C2a | 99.63 | 99.75 | 99.25 | 99.42 | 99.03 |
| CNN-LSTM | C2b | 98.97 | 97.66 | 94.61 | 95.17 | 94.29 |

Validation support is 1,199 / 597 / 599 / 598 / 935 windows for C2a and 1,196 / 588 / 588 / 588 / 925 for C2b, in class order Normal, A-G, B-G, C-G, A-B-C.

### 5.3 Engineering metrics

**Table 8.** Parameter counts, wall-clock training time, and GPU inference latency. Latency is forward-pass only, measured with CUDA events on full 128-window batches.

| Model | Protocol | Parameters | Train time (s) | GPU ms / batch128 | GPU ms / window |
|:--|:--|--:|--:|--:|--:|
| LSTM | Track A | 20,037 | 312.85 | 1.564 | 0.0122 |
| Bi-LSTM | Track A | 145,669 | 1,179.35 | 8.999 | 0.0703 |
| CNN-LSTM | Track A | 22,213 | 288.37 | 1.855 | 0.0145 |
| LSTM | C2a | 20,037 | 12.64 | 1.237 | 0.0097 |
| Bi-LSTM | C2a | 145,669 | 33.68 | 9.535 | 0.0745 |
| CNN-LSTM | C2a | 22,213 | 15.78 | 2.040 | 0.0159 |
| LSTM | C2b | 20,037 | 12.89 | 1.591 | 0.0124 |
| Bi-LSTM | C2b | 145,669 | 38.84 | 9.407 | 0.0735 |
| CNN-LSTM | C2b | 22,213 | 15.29 | 1.857 | 0.0145 |

Track A train times cover 359,984 windows; C2a and C2b cover 15,709 and 15,632 windows. The parameter counts are identical across protocols for a given architecture.

### 5.4 Figures

![Figure 2: paper, Track A, C2a, and C2b accuracy and macro F1](results/figures/fig2_model_comparison.png)

**Figure 2.** Accuracy and macro F1 across the paper reference, the raw full-stream Track A baseline, the paper-matched C2a split, and the leak-free C2b split.

![Figure 3: C2b confusion matrices for LSTM, Bi-LSTM, and CNN-LSTM](results/figures/fig3_confusion_matrices_c2b.png)

**Figure 3.** Row-normalized confusion matrices on the 3,885 held-out C2b fault-active windows.

**Scope note.** All results are single-seed (42) on one 18 s recording per class. No multi-seed confidence intervals or external recording test set are reported. The C2b split is chronological within each interval, not a separate recording.

---

## 6. Noise Robustness Evaluation (Leak-Free C2b)

Zero-mean additive Gaussian noise is applied to the z-scored C2b validation features. The validation set is clean and was not augmented during training. Each noise level uses a fixed seed-42 realisation, and all three models see the same realisation at a given `sigma`. Values are percentages; Δ is 20% minus 0% in percentage points.

**Table 9.** Noise robustness on the leak-free C2b validation set.

| Model | Metric | 0% | 5% | 10% | 15% | 20% | Δ 0→20% |
|:--|:--|--:|--:|--:|--:|--:|--:|
| LSTM | Accuracy | 97.71 | 97.81 | 97.81 | 97.84 | 97.84 | +0.13 |
| LSTM | Macro F1 | 97.74 | 97.84 | 97.87 | 97.86 | 97.85 | +0.11 |
| Bi-LSTM | Accuracy | 97.99 | 98.02 | 97.92 | 97.92 | 97.79 | -0.21 |
| Bi-LSTM | Macro F1 | 98.05 | 98.07 | 97.96 | 97.97 | 97.79 | -0.26 |
| CNN-LSTM | Accuracy | 96.45 | 96.42 | 96.27 | 96.19 | 96.04 | -0.41 |
| CNN-LSTM | Macro F1 | 96.14 | 96.09 | 95.91 | 95.82 | 95.65 | -0.49 |

All three models are stable under the 0–20% sweep. The largest degradation is 0.41 percentage points in accuracy and 0.49 points in macro F1, both for CNN-LSTM. LSTM improves slightly at 20% noise relative to its clean baseline.

![Figure 4: noise robustness on C2b](results/figures/fig4_noise_robustness.png)

**Figure 4.** Accuracy versus additive Gaussian noise on the z-scored C2b validation features. The same noise realisation is used for every model at each `sigma`.

---

## 7. Repository Structure & Reproduction Guide

### 7.1 Tracked tree

```
solar-inverter-fault-dataset/
|-- .github/
|   `-- ISSUE_TEMPLATE/
|       `-- bug_report.md
|-- .gitignore
|-- README.md
|-- requirements.txt
|-- assets/
|   `-- hero_3d_network.svg
|-- data/
|   |-- README_data.md
|   `-- processed/
|       |-- preparation_report.json
|       |-- track_a_paper_matched/
|       |   `-- scaler_stats.json
|       `-- track_b_leak_free/
|           `-- scaler_stats.json
|-- docs/
|   |-- FAULT_SIGNATURES.md
|   `-- SYSTEM_ARCHITECTURE.md
|-- results/
|   |-- fault_intervals.json
|   |-- fault_timeline.json
|   |-- final_benchmark_report.md
|   |-- final_benchmark_results.json
|   |-- track_a_metrics.json
|   |-- track_c_results.json
|   `-- figures/
|       |-- fig1_fault_timeline.png
|       |-- fig2_model_comparison.png
|       |-- fig3_confusion_matrices_c2b.png
|       `-- fig4_noise_robustness.png
|-- scripts/
|   |-- evaluate.py
|   |-- load_dataset.py
|   |-- load_dataset_matlab.m
|   |-- noise_robustness.py
|   |-- train_bilstm.py
|   |-- train_cnn_lstm.py
|   `-- train_lstm.py
`-- src/
    |-- check_fault_timeline.py
    |-- map_fault_intervals.py
    |-- plot_results.py
    |-- prepare_from_mat.py
    |-- run_full_benchmark.py
    |-- run_track_c_cnnlstm.py
    `-- train_paper_models.py
```

The raw `.mat` file, `.npy` window caches, and `models/` checkpoints are intentionally untracked. `.gitignore` excludes `data/raw/`, `*.mat`, `*.npy`, `models/`, and `*.pt`; the public dataset and trained weights must be downloaded or regenerated locally.

### 7.2 Setup

The benchmark was recorded on an NVIDIA GeForce GTX 1650 (3.999755859375 GiB), PyTorch 2.11.0+cu128, and CUDA 12.8. The training and benchmark scripts refuse to fall back to CPU.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
pip install scipy
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

`requirements.txt` covers the analysis stack but does not pin `torch` or `scipy`; install them explicitly. Use a CUDA build of PyTorch that matches the local driver.

Download the public dataset from the Zenodo record:

```text
https://zenodo.org/records/19463598
```

Place the MATLAB file at:

```text
data/raw/combined_test_dataset found by me on zondo.mat
```

The audit and preparation scripts accept `--mat-path` if the file is stored elsewhere. The filename is retained from the original recording; it is not a repository naming convention.

### 7.3 Execution order

```bash
# 1. Forensic dataset audit
python src/check_fault_timeline.py --mat-path "data/raw/combined_test_dataset found by me on zondo.mat"
python src/map_fault_intervals.py --mat-path "data/raw/combined_test_dataset found by me on zondo.mat"

# 2. Track A: paper-matched full-stream baseline
python src/prepare_from_mat.py --mat-path "data/raw/combined_test_dataset found by me on zondo.mat" --overwrite
python src/train_paper_models.py --models lstm bilstm cnn_lstm

# 3. Track C: C1, C2a, and C2b with CNN-LSTM
python src/run_track_c_cnnlstm.py --experiments C1 C2a C2b

# 4. Full three-model C2a/C2b benchmark and C2b noise sweep
python src/run_full_benchmark.py --protocols c2a c2b --models lstm bilstm cnn_lstm

# 5. Publication figures
python src/plot_results.py
```

`map_fault_intervals.py` writes `results/fault_intervals.json` and the cached 100 kHz streams under `data/processed/track_c/`. `run_track_c_cnnlstm.py` and `run_full_benchmark.py` require that cache. `plot_results.py` requires the completed benchmark JSON plus the audit and Track A result files.

---

## 8. Reference & Attribution

### 8.1 Baseline paper

D. P. Patel, I. Prashant Pathak, D. Roach, and N. Yilmazer, "Robust Deep Learning Models for Fault Detection in Grid-tied Solar Inverters: A Comparative Study of LSTM, Bi-LSTM, and CNN-LSTM Architectures," *2026 IEEE Green Technologies Conference (GreenTech)*, Boulder, CO, USA, 2026, pp. 476–481, doi: 10.1109/GreenTech68285.2026.11471570.

```bibtex
@INPROCEEDINGS{11471570,
  author={Patel, Darshan Pankajkumar and Prashant Pathak, Ishan and Roach, Dawson and Yilmazer, Nuri},
  booktitle={2026 IEEE Green Technologies Conference (GreenTech)},
  title={Robust Deep Learning Models for Fault Detection in Grid-tied Solar Inverters: A Comparative Study of LSTM, Bi-LSTM, and CNN-LSTM Architectures},
  year={2026},
  pages={476-481},
  doi={10.1109/GreenTech68285.2026.11471570}
}
```

### 8.2 Public dataset

D. P. Patel, I. P. Pathak, D. Roach, and N. Yilmazer, "Grid-Tied Solar Inverter Multi-Class Fault Detection Dataset: HIL-Validated Time-Series with OPAL-RT and Raspberry Pi (5-Class, 91,000 Samples)," Zenodo, 2026. Record 19463598. License: CC BY 4.0.

```bibtex
@dataset{patel2026inverter_fault_dataset,
  title={Grid-Tied Solar Inverter Multi-Class Fault Detection Dataset: HIL-Validated Time-Series with OPAL-RT and Raspberry Pi (5-Class, 91,000 Samples)},
  author={Patel, Darshan Pankajkumar and Pathak, Ishan P. and Roach, D. and Yilmazer, Nuri},
  year={2026},
  publisher={Zenodo},
  url={https://zenodo.org/records/19463598},
  license={CC-BY-4.0}
}
```

The dataset title is reproduced as published. The distributed `.mat` contains 9,000,005 raw rows (5 × 1,800,001), as audited in Section 2; the title's "91,000 Samples" does not describe the row count of the distributed file.

### 8.3 Attribution and acknowledgments

The baseline paper, HIL testbed, acquisition campaign, and public dataset are the work of the original authors. This repository adds the forensic audit, leakage analysis, and leak-free benchmark; it does not claim authorship of the dataset or the paper.

The original work was supported by the National Science Foundation under Award No. CNS-2219733. Real-time HIL simulation used the OPAL-RT OP4510 platform at the Department of Electrical Engineering and Computer Science, Texas A&M University-Kingsville.
