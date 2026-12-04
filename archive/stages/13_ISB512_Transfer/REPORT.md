# BPCN-ISB512 — Transfer Lab

## Scope and reproducibility

Completed training: 15 large-host models, 4 compact models. Full paired speed/validation: 6/6 host-seed pairs; compact direct pairs: 4/4. CPU AMD EPYC 9V74, PyTorch 2.10.0+cpu, FP32, one thread/worker, parallel processes during training and timing. Native code C++23 AVX2/FMA, polynomial interval 1/16, mode 5 skip. No GPU. Models are synthetic event classifiers, not language models. Each host has eight layers d128 with window 8 for Transformer and causal CNN; MLP token-wise. Compact hosts two layers d64. 1024 new training examples, length 24, seed 71001, 4 epochs, B64, Adam .002, gradient clip 1.0, intermediate labels .25 each, auxiliary prediction .05 for BPCN only. Held-out 256 examples per 24/96/96_16, 64 per 384_64, same test for all. Earlier 256 checkpoint trained on same task family, warm BPCN has additional training history; GRU and cold BPCN trained from scratch. Cold controls seed 11 only; warm and GRU seeds 11,22. Parameter matching by allocated trainable values, not FLOPs. No target labels in forward; event markers and symbols given explicitly. No production/source changes outside this lab.

## Port and transfer

All ten banks, 8192 recurrent connections, 70/30 global near/far quota, 512+512 state and 16x32 associative memory. Transfer copies old neurons into first half of each bank and both FPN subbanks; preserves all 4096 old mask edges and adds protected rings and legal edges within quota. Old recurrent weights mapped; new connections into old rows initially zero. New weights and new host initialized afresh; key/value expanded with small new coordinates; this is not exact function-preserving morphism. Core old head weights retained, external host and adapter freshly initialized. Fixed rank12, four experts. Native plan specialization 512; original source unchanged. One indexing bug during port detected and corrected. Backprop uses BE_train PyTorch, not full native backward. Native plan rebuilt after weight changes.

Port verification: 8 comparisons, binary/fractional event inputs, exact/poly, two transplanted checkpoints; max logit absolute error 8.04662704e-07; stale-plan rejection verified.

## Accuracy (%)

| Host | Mode | Seeds | Allocated | Active est. | Train CPU s | 24 joint | 96 joint | 96/16 joint | 384/64 joint | 96 memory | 96 sum | 96 rules |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer | gru | 2 | 1459105 | 1459105 | 18.448 | 1.367 | 1.953 | 0.586 | 1.562 | 22.461 | 24.609 | 19.531 |
| Transformer | cold | 1 | 1460217 | 1202041 | 22.888 | 25.391 | 18.359 | 10.547 | 7.812 | 31.250 | 66.406 | 99.219 |
| Transformer | warm | 2 | 1460217 | 1202041 | 24.780 | 97.656 | 88.086 | 86.328 | 35.938 | 97.266 | 90.234 | 100.000 |
| Causal CNN | gru | 2 | 1457057 | 1457057 | 16.014 | 2.148 | 1.953 | 0.977 | 0.781 | 24.609 | 29.492 | 20.117 |
| Causal CNN | cold | 1 | 1458169 | 1199993 | 20.527 | 22.656 | 19.922 | 18.750 | 15.625 | 34.766 | 53.906 | 100.000 |
| Causal CNN | warm | 2 | 1458169 | 1199993 | 23.200 | 96.484 | 83.008 | 82.031 | 46.875 | 92.773 | 89.453 | 100.000 |
| MLP | gru | 2 | 1455009 | 1455009 | 14.688 | 4.883 | 3.711 | 4.102 | 3.906 | 25.781 | 83.594 | 20.508 |
| MLP | cold | 1 | 1456121 | 1197945 | 19.504 | 29.688 | 25.000 | 25.391 | 7.812 | 35.156 | 66.797 | 100.000 |
| MLP | warm | 2 | 1456121 | 1197945 | 21.749 | 99.023 | 89.648 | 89.453 | 24.219 | 94.922 | 94.727 | 100.000 |

## Compact hosts

| Host | Allocated | Host | Block | State bytes | Train CPU s | 24 | 96 | 96/16 | 384/64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Causal CNN | 428921 | 69456 | 359465 | 6144 | 12.342 | 98.633 | 88.672 | 87.695 | 27.344 |
| MLP | 428665 | 69200 | 359465 | 6144 | 12.578 | 99.805 | 89.648 | 86.523 | 19.531 |

## Direct speed: compact BPCN vs large GRU (CPU ms)

Five interleaved repetitions after warmup, mean of medians across both seeds. Different budgets, different prior training. Plan setup excluded. CPU process time, parallel workers on other cores. Full forward includes host and readout.

| Host | T,B | Large GRU | Compact BPCN | Speedup |
|---|---|---:|---:|---:|
| Causal CNN | 24_1 | 4.115 | 1.564 | 2.631 |
| Causal CNN | 24_128 | 143.653 | 50.612 | 2.838 |
| Causal CNN | 96_1 | 9.671 | 2.724 | 3.551 |
| Causal CNN | 96_32 | 144.053 | 46.545 | 3.095 |
| Causal CNN | 96_128 | 659.039 | 247.057 | 2.668 |
| MLP | 24_1 | 2.974 | 1.180 | 2.520 |
| MLP | 24_128 | 134.363 | 43.156 | 3.113 |
| MLP | 96_1 | 7.974 | 2.391 | 3.334 |
| MLP | 96_32 | 141.010 | 43.712 | 3.226 |
| MLP | 96_128 | 664.710 | 230.834 | 2.880 |

## Direct speed: same host and matched allocated parameters

Five interleaved measurements, per seed. Raw CPU and wall results in paired_results.json. Only completed pairs shown.

| Host | Seed | T,B | GRU | BE | Native exact | Native poly | GRU/poly | BE/poly |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Causal CNN | 11 | 24_1 | 5.448 | 12.475 | 5.743 | 5.323 | 1.023 | 2.343 |
| Causal CNN | 11 | 24_128 | 132.402 | 163.143 | 139.340 | 129.521 | 1.022 | 1.260 |
| Causal CNN | 11 | 96_1 | 9.164 | 27.879 | 7.069 | 6.661 | 1.376 | 4.185 |
| Causal CNN | 11 | 96_32 | 138.839 | 186.691 | 135.631 | 134.801 | 1.030 | 1.385 |
| Causal CNN | 11 | 96_128 | 611.760 | 820.977 | 662.914 | 661.280 | 0.925 | 1.241 |
| Causal CNN | 22 | 24_1 | 4.341 | 10.197 | 3.791 | 3.757 | 1.156 | 2.714 |
| Causal CNN | 22 | 24_128 | 123.654 | 146.096 | 130.370 | 122.078 | 1.013 | 1.197 |
| Causal CNN | 22 | 96_1 | 9.540 | 28.756 | 7.172 | 6.768 | 1.410 | 4.249 |
| Causal CNN | 22 | 96_32 | 132.516 | 174.131 | 129.946 | 125.047 | 1.060 | 1.393 |
| Causal CNN | 22 | 96_128 | 557.968 | 672.603 | 606.899 | 583.293 | 0.957 | 1.153 |
| MLP | 11 | 24_1 | 3.012 | 8.948 | 2.455 | 2.288 | 1.316 | 3.910 |
| MLP | 11 | 24_128 | 125.949 | 164.585 | 132.148 | 125.159 | 1.006 | 1.315 |
| MLP | 11 | 96_1 | 9.346 | 33.382 | 6.131 | 5.597 | 1.670 | 5.964 |
| MLP | 11 | 96_32 | 130.676 | 176.713 | 134.961 | 128.062 | 1.020 | 1.380 |
| MLP | 11 | 96_128 | 641.405 | 793.460 | 689.043 | 643.665 | 0.996 | 1.233 |
| MLP | 22 | 24_1 | 2.999 | 8.293 | 2.542 | 2.267 | 1.323 | 3.659 |
| MLP | 22 | 24_128 | 121.334 | 146.151 | 129.409 | 122.370 | 0.992 | 1.194 |
| MLP | 22 | 96_1 | 8.337 | 28.791 | 6.685 | 5.294 | 1.575 | 5.438 |
| MLP | 22 | 96_32 | 137.842 | 188.829 | 140.342 | 132.144 | 1.043 | 1.429 |
| MLP | 22 | 96_128 | 627.519 | 785.070 | 665.704 | 642.817 | 0.976 | 1.221 |
| Transformer | 11 | 24_1 | 3.711 | 9.642 | 3.310 | 3.289 | 1.128 | 2.932 |
| Transformer | 11 | 24_128 | 143.770 | 174.863 | 154.283 | 143.411 | 1.003 | 1.219 |
| Transformer | 11 | 96_1 | 9.256 | 28.494 | 7.272 | 6.605 | 1.401 | 4.314 |
| Transformer | 11 | 96_32 | 148.161 | 195.427 | 150.877 | 143.605 | 1.032 | 1.361 |
| Transformer | 11 | 96_128 | 740.621 | 916.922 | 818.036 | 732.535 | 1.011 | 1.252 |
| Transformer | 22 | 24_1 | 3.911 | 9.964 | 3.717 | 3.298 | 1.186 | 3.021 |
| Transformer | 22 | 24_128 | 149.385 | 174.047 | 148.365 | 146.204 | 1.022 | 1.190 |
| Transformer | 22 | 96_1 | 9.043 | 27.496 | 6.825 | 6.177 | 1.464 | 4.452 |
| Transformer | 22 | 96_32 | 149.486 | 197.744 | 151.757 | 145.612 | 1.027 | 1.358 |
| Transformer | 22 | 96_128 | 675.755 | 815.693 | 751.978 | 689.490 | 0.980 | 1.183 |

## Native equivalence

| Host | Seed | Mode | Max abs logits (all checked steps) | Max final class disagreement | Chunk max | State max |
|---|---:|---|---:|---:|---:|---:|
| Causal CNN | 11 | warm | 4.88758087e-06 | 0% | 0 | 0 |
| Causal CNN | 11 | cold | 1.77174807e-05 | 0% | 0 | 0 |
| Transformer | 11 | warm | 4.93451953e-05 | 0% | 0 | 0 |
| Transformer | 11 | cold | 2.47955322e-05 | 0% | 0 | 0 |
| Transformer | 22 | warm | 0.000272512436 | 0% | 0 | 0 |
| MLP | 11 | warm | 6.74724579e-05 | 0% | 0 | 0 |
| MLP | 11 | cold | 0.000123560429 | 0% | 0 | 0 |
| Causal CNN | 22 | warm | 1.1920929e-05 | 0% | 0 | 0 |
| MLP | 22 | warm | 7.74860382e-05 | 0% | 0 | 0 |

Compact models checked on all four sets: max final-logit deviation 0.000377655029296875, max final class disagreement 0.0.

## Storage

Parameter-only FP32 bytes = 4 x allocated count. BPCN portable state 6144 bytes (+started flag), GRU 1108 bytes. Native plan + projection cache separate in paired_results.json. Training weights, gradients and 2 Adam moments nominal 16 bytes/parameter excluding activations/allocator/buffers. No peak RSS or VRAM measurements in this series. Persistent plan setup excluded from timing.

## Interpretation and limitations

Best result is compact CNN or MLP with warm ISB512; compared to larger GRU controls, both lower parameter count and observed latency while improving task accuracy. Does not isolate BPCN from pretraining, architectural priors, host shrinking, or implementation quality. From-scratch runs establish preliminary architecture effect under short training, not fully converged superiority. Strong comparison requires same total training compute, GRU pretraining and operator/memory-specialized baselines; more seeds, tasks without explicit markers, native CUDA, and measurement of end-to-end memory. Large-host BPCN does not necessarily accelerate batch processing relative to matched GRU. Long chain accuracy remains limited. Native numerical agreement is not bit identity.

## Reproduction

Linux x86-64 AVX2/FMA. Python, torch, numpy, scikit-learn, numba. From lab root:
```sh
python adapt512.py
g++ -O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared native512.cpp -o libbpcn_native512.so
g++ -O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared native.cpp -o libbpcn_native.so
g++ -O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared train.cpp -o libbpcn_train.so
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python verify_port.py
python transfer_lab.py --epochs 4 --workers 4 --cold
python paired_bench.py
mkdir -p compact
ln -sf ../weights_11.pt compact/weights_11.pt
ln -sf ../weights_22.pt compact/weights_22.pt
python compact_trial.py
python compact_compare.py
python make_transfer_report.py
```

## Research background (not BPCN performance evidence)

- Delta Networks (Neil et al., ICML 2017): https://proceedings.mlr.press/v70/neil17a.html
- Fast Weights (Ba et al., NeurIPS 2016): https://papers.nips.cc/paper_files/paper/2016/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html
- TCN evaluation (Bai et al., 2018): https://arxiv.org/abs/1803.01271
