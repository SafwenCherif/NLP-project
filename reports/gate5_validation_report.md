# Gate 5 — validation report (reader, tuning, baselines)

All numbers below are on the **validation** split (81 contracts, 3 V0 categories), computed by `scripts/tune_eval.py` from `reports/gate5_results.json`. **The test split was not read.** Thresholds and k were tuned on these same 81 contracts, so the in-sample numbers are optimistic; the 5-fold cross-validated estimate (thresholds fitted on 4/5 of the contracts, scored on the held-out 1/5) is the honest figure to quote.

## 1. Systems compared (validation, hard present/absent decision)

| System | Presence macro F1 (95% CI) | Span macro F1 (95% CI) |
|---|---|---|
| B1 rules | 0.792 (0.738–0.836) | 0.391 (0.340–0.448) |
| B2 BM25 k=10 + rules | 0.765 (0.708–0.812) | 0.422 (0.376–0.478) |
| B3 reader on all chunks (no BM25) | 0.982 (0.966–0.994) | 0.860 (0.822–0.896) |
| Full: BM25 top-k + reader | 0.982 (0.966–0.994) | 0.865 (0.825–0.901) |
| Full + uncertain band (abstains; uncertain counts as not present) | 0.969 (0.949–0.987) | 0.866 (0.825–0.902) |

CIs: contract-level bootstrap, 1,000 resamples of the 81 validation contracts, seed 0. B1 and B2 have almost no tuned parameters; B3 and Full have thresholds tuned on validation.

Cross-validated estimate of the tuned pipeline (5 folds over validation contracts):

| System | Presence macro F1 | Span macro F1 |
|---|---|---|
| B3 reader on all chunks (no BM25) | 0.968 | 0.832 |
| Full: BM25 top-k + reader | 0.962 | 0.829 |

## 2. Per category

| System | Category | Presence P | R | F1 | Span P | R | F1 | Exact match (matched) | Substring OK |
|---|---|---|---|---|---|---|---|---|---|
| B1 rules | Governing Law | 1.000 | 0.986 | 0.993 | 0.340 | 0.946 | 0.500 | 0.757 | 1.000 |
| B1 rules | Expiration Date | 1.000 | 0.311 | 0.475 | 0.270 | 0.141 | 0.185 | 0.500 | 1.000 |
| B1 rules | Anti-Assignment | 0.980 | 0.845 | 0.907 | 0.490 | 0.484 | 0.487 | 0.532 | 1.000 |
| B2 BM25 k=10 + rules | Governing Law | 1.000 | 0.890 | 0.942 | 0.434 | 0.851 | 0.575 | 0.746 | 1.000 |
| B2 BM25 k=10 + rules | Expiration Date | 1.000 | 0.295 | 0.456 | 0.300 | 0.127 | 0.178 | 0.556 | 1.000 |
| B2 BM25 k=10 + rules | Anti-Assignment | 0.980 | 0.828 | 0.897 | 0.561 | 0.474 | 0.514 | 0.522 | 1.000 |
| B3 reader on all chunks (no BM25) | Governing Law | 1.000 | 1.000 | 1.000 | 0.973 | 0.987 | 0.980 | 0.931 | 1.000 |
| B3 reader on all chunks (no BM25) | Expiration Date | 0.910 | 1.000 | 0.953 | 0.838 | 0.803 | 0.820 | 0.930 | 1.000 |
| B3 reader on all chunks (no BM25) | Anti-Assignment | 0.983 | 1.000 | 0.992 | 0.818 | 0.742 | 0.778 | 0.889 | 1.000 |
| Full: BM25 top-k + reader | Governing Law | 1.000 | 1.000 | 1.000 | 0.973 | 0.987 | 0.980 | 0.931 | 1.000 |
| Full: BM25 top-k + reader | Expiration Date | 0.910 | 1.000 | 0.953 | 0.805 | 0.873 | 0.838 | 0.903 | 1.000 |
| Full: BM25 top-k + reader | Anti-Assignment | 0.983 | 1.000 | 0.992 | 0.904 | 0.680 | 0.776 | 0.894 | 1.000 |
| Full + uncertain band (abstains; uncertain counts as not present) | Governing Law | 1.000 | 1.000 | 1.000 | 0.973 | 0.987 | 0.980 | 0.931 | 1.000 |
| Full + uncertain band (abstains; uncertain counts as not present) | Expiration Date | 0.922 | 0.967 | 0.944 | 0.824 | 0.859 | 0.841 | 0.902 | 1.000 |
| Full + uncertain band (abstains; uncertain counts as not present) | Anti-Assignment | 1.000 | 0.931 | 0.964 | 0.941 | 0.660 | 0.776 | 0.891 | 1.000 |

Span metric: predicted spans are matched one-to-one to gold spans by token F1 >= 0.5 (multi-span answers are scored as sets). Exact match is among matched pairs, after lower-casing and punctuation removal.

## 3. Paired differences (same bootstrap resamples)

| Difference | Mean | 95% CI |
|---|---|---|
| Full_bm25_topk_reader - B1_rules [presence macro F1] | +0.191 | +0.145 to +0.243 |
| Full_bm25_topk_reader - B1_rules [span macro F1] | +0.472 | +0.408 to +0.531 |
| Full_bm25_topk_reader - B2_bm25_k10_rules [presence macro F1] | +0.218 | +0.170 to +0.273 |
| Full_bm25_topk_reader - B2_bm25_k10_rules [span macro F1] | +0.441 | +0.385 to +0.497 |
| Full_bm25_topk_reader - B3_reader_all_chunks [presence macro F1] | +0.000 | +0.000 to +0.000 |
| Full_bm25_topk_reader - B3_reader_all_chunks [span macro F1] | +0.005 | -0.017 to +0.025 |
| B3_reader_all_chunks - B1_rules [presence macro F1] | +0.191 | +0.145 to +0.243 |
| B3_reader_all_chunks - B1_rules [span macro F1] | +0.467 | +0.408 to +0.522 |

## 4. Checkpoint selection (validation, B3 protocol)

| Checkpoint | B3 presence macro F1 | B3 span macro F1 |
|---|---|---|
| run2ep_epoch1 | 0.953 | 0.452 |
| run2ep_epoch2 | 0.971 | 0.820 |
| run3ep_epoch3 | 0.982 | 0.860 |

Chosen: **run3ep_epoch3**. Rule: max B3 macro presence F1 on validation, then macro span F1. `run2ep` = 2-epoch schedule, `run3ep` = 3-epoch schedule (the 2-epoch best was its last checkpoint, so a 3-epoch run was added; 4 or more epochs were not tried).

## 5. Tuned settings (validation only)

| Category | k (BM25 chunks) | tau present | tau span | spans per chunk |
|---|---|---|---|---|
| Governing Law | 80 | -2.87 | 14.0 | 1 |
| Expiration Date | 80 | 2.34 | 8.0 | 1 |
| Anti-Assignment | 160 | 9.10 | 14.0 | 3 |

Grid for k: 1, 3, 5, 10, 20, 40, 80, 160. Selection rule: among k within 0.01 presence F1 of the best, take the best span F1; ties go to the smaller k. Grid-edge flags: {'Anti-Assignment': 160}. Chunks per contract: median 39, so k=80 or 160 means almost every chunk. **BM25 filtering therefore does not help once k is large enough** (see paired differences).

Presence F1 and span F1 by k (tuned thresholds at each k):

| Category | k=1 | k=3 | k=5 | k=10 | k=20 | k=40 | k=80 | k=160 |
|---|---|---|---|---|---|---|---|---|
| Governing Law | 0.954 / 0.455 | 0.973 / 0.729 | 0.973 / 0.781 | 0.967 / 0.863 | 0.979 / 0.938 | 1.000 / 0.973 | 1.000 / 0.980 | 1.000 / 0.980 |
| Expiration Date | 0.870 / 0.376 | 0.898 / 0.561 | 0.902 / 0.662 | 0.905 / 0.700 | 0.959 / 0.818 | 0.952 / 0.819 | 0.953 / 0.838 | 0.953 / 0.820 |
| Anti-Assignment | 0.893 / 0.522 | 0.964 / 0.667 | 0.957 / 0.699 | 0.992 / 0.737 | 0.992 / 0.757 | 0.992 / 0.769 | 0.992 / 0.769 | 0.992 / 0.776 |

(each cell: presence F1 / span F1)

## 6. Uncertain band (abstention)

| Band half-width (logits) | Abstention rate | Accuracy on decided findings |
|---|---|---|
| 0.0 | 0.000 | 0.971 |
| 0.5 | 0.008 | 0.971 |
| 1.0 | 0.008 | 0.971 |
| 1.5 | 0.012 | 0.975 |
| 2.0 | 0.017 | 0.975 |
| 3.0 | 0.033 | 0.975 |
| 4.0 | 0.049 | 0.978 |
| 5.0 | 0.107 | 0.977 |
| 6.0 | 0.239 | 0.973 |
| 8.0 | 0.329 | 0.982 |

Chosen band: **4.0** (largest band with macro abstention <= 0.1 (review budget)). The band is a review-workload policy, not a statistical optimum: widening it raises accuracy on the findings the system does decide, at the cost of more review.

## 7. Training run

- Model: microsoft/deberta-v3-base @ `8ccc9b6f36199bec6961081d44eb72fb3f7353f3`, word embeddings frozen.
- GPU: NVIDIA GeForce RTX 2050 (3771 MiB reported); peak allocated 2613 MiB, peak reserved 2664 MiB; training time 1047 s.
- Settings: {"out": "checkpoints/base_seed42_e3", "model": "base", "epochs": 3, "batch": 2, "accum": 8, "lr": 3e-05, "wd": 0.01, "warmup": 0.1, "neg_ratio": 3, "seed": 42, "max_steps": 0}.
- Training features: 4571 = 1223 positive + 3348 no-answer, from 326 train contracts.
- Mean training loss: first logged 5.6602, last logged 0.1888.

## 8. Limits (read before quoting)

- Three categories only; two of them (Governing Law, Anti-Assignment) are the easiest in CUAD.
- Thresholds and k tuned on 81 validation contracts; in-sample numbers are optimistic (see the CV table).
- Single seed (42) per model; no variance across seeds is reported.
- Presence F1 for Expiration Date rests on 61 positive contracts; one contract moves it by about 0.8 points.
- Span matching threshold (token F1 >= 0.5) is a project choice, not an official CUAD metric.
- Every predicted span passed `context[start:end] == text` (substring OK = 1.000 in all rows above).
- The test split has not been read.
