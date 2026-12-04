# BPCN-Dev v0.6: comparative experiment

Completed runs: 10/10.

## Design
Reuses v0.5 Brain(predict) and its training/test generators. N=256, 10 banks; FPN 48 units split into two groups of 24, for marked arithmetic and modular rule operations. The base recurrent matrix is static with 4096 edges (approximately 70/30 local/far); the added ACC/GRU intra-bank transforms are not part of that edge quota. Remaining banks, dual memory state, addressable associative matrix, write protection and prediction auxiliary loss are retained. Not a biological simulation.

Routed uses the previous cell, with direct input channel masks, task-specific output heads and exact event-gated holding. ACC substitutes learned low-rank input-conditioned transitions (four experts, shared rank 12) and a learned update gate for the working state. Hybrid substitutes torch.nn.GRUCell for each of the two working-state groups. ACC and Hybrid retain separate m and its input contribution; their old FPN working/memory mixture is no longer used. Each transition is learned, with no exact arithmetic or rule execution inside inference.

All networks are trained using final labels plus auxiliary intermediate arithmetic and rule labels (weight 0.5); those labels are never provided to the forward pass. Routed, ACC and Hybrid have architectural access to existing event markers; all baseline models receive the same raw inputs but do not get hardwired event holding. The GRU width is selected near Hybrid active parameter count. Not matched for runtime, allocated parameters, or state variables. Common masked recurrent kernel is dense. All BPCN models use the same prediction auxiliary loss (0.05).

## Data and training
The three tasks are simultaneous: four key/value bindings (4 classes), sum of six marked +/-1 inputs (7 classes), and four marked modular transformations (5 classes). Train length 24; test length 24/48/96 with the SAME number of meaningful operations and more distractors. No claim of extrapolation to longer operation programs. Data seeds 41001 and 51000+length; 768 test samples per length. Training 20 epochs, 1024 samples, batch 128, Adam lr=.003, gradient clipping 1, seeds 11 and 22, CPU single-thread per worker. No independent hyperparameter tuning. Chance levels for uniform random independent guessing: recall 25%, arithmetic 14.29%, rules 20%, joint 0.714%.

## Accuracy (mean ± sample SD, percentage points)

### Sequence length 24

| Model | Recall | Arithmetic | Rules | All correct |
|---|---:|---:|---:|---:|
| GRU | 25.65 ± 0.18 | 79.88 ± 6.35 | 20.51 ± 0.46 | 4.23 ± 0.64 |
| BPCN v0.5 (predict) | 84.38 ± 16.94 | 54.75 ± 6.17 | 21.42 ± 0.83 | 10.29 ± 4.97 |
| BPCN-Routed | 96.16 ± 5.25 | 85.29 ± 2.76 | 22.27 ± 0.55 | 18.16 ± 1.20 |
| BPCN-ACC | 99.67 ± 0.46 | 100.00 ± 0.00 | 44.60 ± 0.28 | 44.47 ± 0.09 |
| BPCN-GRU | 98.44 ± 2.21 | 100.00 ± 0.00 | 29.95 ± 2.58 | 29.23 ± 3.59 |

### Sequence length 48

| Model | Recall | Arithmetic | Rules | All correct |
|---|---:|---:|---:|---:|
| GRU | 25.26 ± 0.74 | 53.12 ± 6.26 | 20.31 ± 0.74 | 2.34 ± 0.00 |
| BPCN v0.5 (predict) | 73.63 ± 13.90 | 28.26 ± 0.37 | 23.50 ± 3.22 | 4.88 ± 1.57 |
| BPCN-Routed | 90.49 ± 12.89 | 78.12 ± 5.71 | 22.01 ± 0.74 | 14.71 ± 0.18 |
| BPCN-ACC | 98.11 ± 2.12 | 100.00 ± 0.00 | 42.77 ± 0.09 | 41.99 ± 1.20 |
| BPCN-GRU | 96.74 ± 3.31 | 99.67 ± 0.28 | 27.02 ± 1.57 | 25.91 ± 2.21 |

### Sequence length 96

| Model | Recall | Arithmetic | Rules | All correct |
|---|---:|---:|---:|---:|
| GRU | 26.95 ± 0.92 | 27.99 ± 1.84 | 20.90 ± 1.20 | 1.56 ± 0.18 |
| BPCN v0.5 (predict) | 64.32 ± 8.84 | 21.42 ± 0.46 | 21.48 ± 1.29 | 2.99 ± 0.37 |
| BPCN-Routed | 83.98 ± 17.86 | 68.95 ± 9.67 | 20.18 ± 0.74 | 11.72 ± 0.37 |
| BPCN-ACC | 96.42 ± 3.22 | 99.80 ± 0.28 | 41.08 ± 1.20 | 39.45 ± 2.39 |
| BPCN-GRU | 93.42 ± 5.80 | 99.02 ± 0.83 | 27.67 ± 3.41 | 25.85 ± 4.14 |

## Cost

| Model | Width | Active parameters (estimated) | Allocated parameters | CPU training (s) | CPU inference / batch 128 (ms) |
|---|---:|---:|---:|---:|---:|
| GRU | 92 | 34056 | 34056 | 2.58 | 3.65 |
| BPCN v0.5 (predict) | 256 | 31017 | 92457 | 35.68 | 54.04 |
| BPCN-Routed | 256 | 27417 | 89673 | 32.94 | 35.08 |
| BPCN-ACC | 256 | 30985 | 94537 | 38.49 | 47.49 |
| BPCN-GRU | 256 | 34329 | 97881 | 38.11 | 38.59 |

Active count excludes masked recurrent/input entries and the unused work-role gate parameters of the substituted FPN units; allocated count includes them. Added gate/transition parameters are included. No claim of real sparse speedup. CPU process-time measured with multiple independent one-thread workers; timing is exploratory.

## Per-seed raw scores (%)

| Model | Seed | Length | Recall | Arithmetic | Rules | All correct |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 11 | 24 | 25.52 | 75.39 | 20.18 | 4.69 |
| GRU | 11 | 48 | 25.78 | 48.70 | 20.83 | 2.34 |
| GRU | 11 | 96 | 27.60 | 29.30 | 21.74 | 1.69 |
| GRU | 22 | 24 | 25.78 | 84.38 | 20.83 | 3.78 |
| GRU | 22 | 48 | 24.74 | 57.55 | 19.79 | 2.34 |
| GRU | 22 | 96 | 26.30 | 26.69 | 20.05 | 1.43 |
| BPCN v0.5 (predict) | 11 | 24 | 72.40 | 50.39 | 20.83 | 6.77 |
| BPCN v0.5 (predict) | 11 | 48 | 63.80 | 28.52 | 25.78 | 3.78 |
| BPCN v0.5 (predict) | 11 | 96 | 58.07 | 21.74 | 22.40 | 3.26 |
| BPCN v0.5 (predict) | 22 | 24 | 96.35 | 59.11 | 22.01 | 13.80 |
| BPCN v0.5 (predict) | 22 | 48 | 83.46 | 27.99 | 21.22 | 5.99 |
| BPCN v0.5 (predict) | 22 | 96 | 70.57 | 21.09 | 20.57 | 2.73 |
| BPCN-Routed | 11 | 24 | 92.45 | 87.24 | 21.88 | 17.32 |
| BPCN-Routed | 11 | 48 | 81.38 | 82.16 | 21.48 | 14.58 |
| BPCN-Routed | 11 | 96 | 71.35 | 75.78 | 19.66 | 11.46 |
| BPCN-Routed | 22 | 24 | 99.87 | 83.33 | 22.66 | 19.01 |
| BPCN-Routed | 22 | 48 | 99.61 | 74.09 | 22.53 | 14.84 |
| BPCN-Routed | 22 | 96 | 96.61 | 62.11 | 20.70 | 11.98 |
| BPCN-ACC | 11 | 24 | 99.35 | 100.00 | 44.79 | 44.53 |
| BPCN-ACC | 11 | 48 | 96.61 | 100.00 | 42.71 | 41.15 |
| BPCN-ACC | 11 | 96 | 94.14 | 100.00 | 40.23 | 37.76 |
| BPCN-ACC | 22 | 24 | 100.00 | 100.00 | 44.40 | 44.40 |
| BPCN-ACC | 22 | 48 | 99.61 | 100.00 | 42.84 | 42.84 |
| BPCN-ACC | 22 | 96 | 98.70 | 99.61 | 41.93 | 41.15 |
| BPCN-GRU | 11 | 24 | 96.88 | 100.00 | 28.12 | 26.69 |
| BPCN-GRU | 11 | 48 | 94.40 | 99.87 | 25.91 | 24.35 |
| BPCN-GRU | 11 | 96 | 89.32 | 99.61 | 25.26 | 22.92 |
| BPCN-GRU | 22 | 24 | 100.00 | 100.00 | 31.77 | 31.77 |
| BPCN-GRU | 22 | 48 | 99.09 | 99.48 | 28.12 | 27.47 |
| BPCN-GRU | 22 | 96 | 97.53 | 98.44 | 30.08 | 28.78 |

## Verification
The executable checks label reconstruction against original final labels, output shapes, consistency of step-wise and final readout, finite computed gradients, exact holding on unmarked steps, and original edge quota constraints. All completed results pass uniqueness/range checks. See run_aux.log and results_aux.json. Only two seeds; performance differences are descriptive, not statistically established. Fixed topology isolates cell changes; dynamic development and cross-request consolidation remain untested.

## Reproduction
`python -m pip install torch numpy scikit-learn`
`python compute.py --out results_aux.json`
`python report.py`

To separate the effect of intermediate supervision, rerun with `--alpha 0` and a different output filename. That is not part of the current reported experiment.
