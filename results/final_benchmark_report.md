# Full 3-Model Benchmark - C2a vs C2b vs Paper

Generated: 2026-12-01T13:29:29.090075+00:00

Device: NVIDIA GeForce GTX 1650 (4.0 GiB), PyTorch 2.11.0+cu128, CUDA 12.8.

Data: 10 kHz decimated true fault-active streams, W=100 samples (10 ms), S=20 samples (2 ms), 5 classes. Z-score fit on train windows only; 5% Gaussian noise on train only; seed 42.

## Protocol summary

| Protocol | Split | Train windows | Val windows | Train/val overlap |
|:--|:--|--:|--:|--:|
| C2A | random stratified 80/20 over windows (100% overlap; paper-matched protocol) | 15,709 | 3,928 | 100.00% |
| C2B | per contiguous interval: first 80% train, last 20% validation, 100-sample guard gap (0% overlap) | 15,632 | 3,885 | 0.00% |

C2a and C2b arrays are byte-identical to the frozen Track C arrays; the C2b minimum train/val start gap is 202 samples (> W=100).

## 1. Side-by-side clean validation results

| Model | Protocol | Accuracy | Macro Precision | Macro Recall | Macro F1 | dAcc vs paper (pp) | dF1 vs paper (pp) |
|:--|:--|--:|--:|--:|--:|--:|--:|
| LSTM | Paper | 83.85% | 84.20% | 83.85% | 83.90% | - | - |
| LSTM | C2A | 97.94% | 97.65% | 97.52% | 97.58% | +14.09 | +13.68 |
| LSTM | C2B | 97.71% | 97.63% | 97.95% | 97.74% | +13.86 | +13.84 |
| Bi-LSTM | Paper | 98.52% | 98.60% | 98.52% | 98.55% | - | - |
| Bi-LSTM | C2A | 99.44% | 99.57% | 99.46% | 99.51% | +0.92 | +0.96 |
| Bi-LSTM | C2B | 97.99% | 97.94% | 98.26% | 98.05% | -0.53 | -0.50 |
| CNN-LSTM | Paper | 99.01% | 99.14% | 99.01% | 99.07% | - | - |
| CNN-LSTM | C2A | 99.41% | 99.38% | 99.46% | 99.41% | +0.40 | +0.34 |
| CNN-LSTM | C2B | 96.45% | 95.93% | 96.55% | 96.14% | -2.56 | -2.93 |

Paper precision/recall/F1 values are the reported benchmark values and are treated as macro columns. Paper does not report per-class F1.

## 2. Per-class F1

| Model | Protocol | Normal | SLG A-G | SLG B-G | SLG C-G | 3-ph A-B-C |
|:--|:--|--:|--:|--:|--:|--:|
| LSTM | Paper | n/r | n/r | n/r | n/r | n/r |
| LSTM | C2A | 99.46% | 98.34% | 95.28% | 96.42% | 98.39% |
| LSTM | C2B | 98.51% | 97.76% | 98.65% | 98.06% | 95.72% |
| Bi-LSTM | Paper | n/r | n/r | n/r | n/r | n/r |
| Bi-LSTM | C2A | 99.38% | 99.83% | 99.83% | 99.58% | 98.92% |
| Bi-LSTM | C2B | 98.76% | 98.65% | 97.18% | 99.83% | 95.83% |
| CNN-LSTM | Paper | n/r | n/r | n/r | n/r | n/r |
| CNN-LSTM | C2A | 99.63% | 99.75% | 99.25% | 99.42% | 99.03% |
| CNN-LSTM | C2B | 98.97% | 97.66% | 94.61% | 95.17% | 94.29% |

## 3. Engineering metrics

| Model | Protocol | Params | Train time (s) | GPU ms/batch128 | GPU ms/window | Val windows | Overlap |
|:--|:--|--:|--:|--:|--:|--:|--:|
| LSTM | C2A | 20,037 | 12.64 | 1.237 | 0.0097 | 3,928 | 100.00% |
| LSTM | C2B | 20,037 | 12.89 | 1.591 | 0.0124 | 3,885 | 0.00% |
| Bi-LSTM | C2A | 145,669 | 33.68 | 9.535 | 0.0745 | 3,928 | 100.00% |
| Bi-LSTM | C2B | 145,669 | 38.84 | 9.407 | 0.0735 | 3,885 | 0.00% |
| CNN-LSTM | C2A | 22,213 | 15.78 | 2.040 | 0.0159 | 3,928 | 100.00% |
| CNN-LSTM | C2B | 22,213 | 15.29 | 1.857 | 0.0145 | 3,885 | 0.00% |

## 4. Noise robustness on leak-free C2b validation

Zero-mean additive Gaussian noise on z-scored features; fixed seed 42; the same noise realisation is used for all three models at each sigma.

| Model | Metric | 0% | 5% | 10% | 15% | 20% | d(0->20) |
|:--|:--|--:|--:|--:|--:|--:|--:|
| LSTM | Accuracy | 97.71% | 97.81% | 97.81% | 97.84% | 97.84% | +0.13 pp |
| LSTM | Macro F1 | 97.74% | 97.84% | 97.87% | 97.86% | 97.85% | +0.11 pp |
| Bi-LSTM | Accuracy | 97.99% | 98.02% | 97.92% | 97.92% | 97.79% | -0.21 pp |
| Bi-LSTM | Macro F1 | 98.05% | 98.07% | 97.96% | 97.97% | 97.79% | -0.26 pp |
| CNN-LSTM | Accuracy | 96.45% | 96.42% | 96.27% | 96.19% | 96.04% | -0.41 pp |
| CNN-LSTM | Macro F1 | 96.14% | 96.09% | 95.91% | 95.82% | 95.65% | -0.49 pp |

## 5. Figure inventory

| Figure | Dimensions | DPI | Size |
|:--|:--|--:|--:|
| fig1_fault_timeline.png | 3934 x 2293 px | 300 | 306.8 KB |
| fig2_model_comparison.png | 3423 x 1785 px | 300 | 197.9 KB |
| fig3_confusion_matrices_c2b.png | 3954 x 1516 px | 300 | 211.7 KB |
| fig4_noise_robustness.png | 2528 x 1586 px | 300 | 146.2 KB |

## 6. Key findings

1. **C2a (paper-matched, leaky) saturates at 97.94-99.44%.** Every model benefits from 100% overlapping-window train/val leakage; the paper's 83.85% LSTM number is not reproduced, so that gap is not an architecture limitation.
2. **C2b is the defensible benchmark: Bi-LSTM 97.99%, LSTM 97.71%, CNN-LSTM 96.45%.** The paper ranking (CNN-LSTM > Bi-LSTM > LSTM) does not survive the leak-free split.
3. **CNN-LSTM is the most leakage-sensitive model.** It drops 2.97 pp from C2a to C2b (99.41% -> 96.45%), versus 0.23 pp for LSTM and 1.45 pp for Bi-LSTM.
4. **Raw full-stream labels are the reason Track A collapses to chance.** 43.3% of Track A validation windows (38,972 / 89,996) fall in identical/near-identical 1-s bins, i.e. they carry a fault label but no fault signal. Track A accuracy is 49.36-50.01%.
5. **All three C2b models are highly noise-robust.** From 0% to 20% Gaussian noise, LSTM moves 97.71% -> 97.84%, Bi-LSTM 97.99% -> 97.79%, and CNN-LSTM 96.45% -> 96.04%; the maximum degradation is 0.41 pp.

