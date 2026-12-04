# BPCN-ISB512 Memory Improvement Lab — v0.4 (experimental)

## Status and scope

All 108 structured comparisons (6 modes × 2 saved seeds × 9 conditions), 24 overwrite comparisons, text ablations, 6 additional adapter training runs and paired timing completed. CPU AMD EPYC 9V74, PyTorch 2.10 CPU, C++23 AVX2/FMA, FP32. Original checkpoints untouched. No CUDA, no pretrained 100M LM, no modification of the production configuration. The optimized 512-neuron core retains 10 banks, 8192 recurrent connections, h/m/A (6144 bytes FP32 plus started flag).

AMP (Adaptive Memory Protection; not automatic mixed precision): g_eff=g*p, lambda_eff=1-(1-lambda)*g_eff; A_new=lambda_eff*A+g_eff*k*(v-k^T A)^T. p is existing input feature 8, clamped to [0,1], explicit binary write marker for structured input and learned sigmoid feature for text. For p=0, g_eff=0 and lambda_eff=1: C++ skips updating A, but the other dynamics and memory read remain. Gate p is not a new text label. Original recurrence retained. No mathematical proof of unlimited storage or retention under arbitrarily many writes.

## Structured delayed recall: 128 examples per condition

Same original two compact MLP+BPCN512 warm checkpoints, same 64 examples per seed as previous delay study (88000+seed), all four associations, arithmetic events and four operations in first 23 steps. Increasing delay adds distractors without write or computation markers; same final query. No additional training. Normal96 and normal96_16 use separate test seeds (51096+seed and 95096+seed).

| Mode | Decay | Policy |
|---|---:|---|
| original | 0.995 | 0 |
| slow_999 | 0.999 | 0 |
| slow_9999 | 0.9999 | 0 |
| no_decay | 1.0 | 0 |
| write_mask | 0.995 | 1 |
| adaptive | 0.995 | 2 |

Policy 0: original write gate, fixed decay; 1: multiply write gate by marker, fixed decay; 2: multiply gate by marker, adaptive decay. Optional hard threshold policy 3 exists in code but not benchmarked.

| Case | original | slow_999 | slow_9999 | no_decay | write_mask | adaptive |
|---|---:|---:|---:|---:|---:|---:|
| 24 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 | 100.000 |
| 96 | 97.656 | 99.219 | 100.000 | 100.000 | 97.656 | 100.000 |
| 256 | 71.875 | 96.875 | 100.000 | 100.000 | 76.562 | 100.000 |
| 512 | 33.594 | 91.406 | 98.438 | 99.219 | 36.719 | 100.000 |
| 1024 | 27.344 | 62.500 | 96.875 | 99.219 | 28.125 | 100.000 |
| 2048 | 27.344 | 35.156 | 78.906 | 81.250 | 29.688 | 100.000 |
| 4096 | 25.000 | 28.125 | 46.875 | 56.250 | 25.781 | 100.000 |
| normal96 | 97.656 | 100.000 | 100.000 | 100.000 | 97.656 | 100.000 |
| normal96_16 | 96.094 | 99.219 | 99.219 | 99.219 | 96.094 | 99.219 |

All values above are memory accuracy percent. Joint and individual tasks for original vs adaptive:

| Case | Mode | Recall % | Sum % | Rules % | Joint % |
|---|---|---:|---:|---:|---:|
| 24 | original | 100.000 | 100.000 | 100.000 | 100.000 |
| 24 | adaptive | 100.000 | 100.000 | 100.000 | 100.000 |
| 96 | original | 97.656 | 89.844 | 100.000 | 87.500 |
| 96 | adaptive | 100.000 | 90.625 | 100.000 | 90.625 |
| 256 | original | 71.875 | 92.969 | 100.000 | 64.844 |
| 256 | adaptive | 100.000 | 92.188 | 100.000 | 92.188 |
| 512 | original | 33.594 | 92.188 | 100.000 | 29.688 |
| 512 | adaptive | 100.000 | 89.844 | 100.000 | 89.844 |
| 1024 | original | 27.344 | 91.406 | 100.000 | 22.656 |
| 1024 | adaptive | 100.000 | 90.625 | 100.000 | 90.625 |
| 2048 | original | 27.344 | 89.844 | 100.000 | 24.219 |
| 2048 | adaptive | 100.000 | 90.625 | 100.000 | 90.625 |
| 4096 | original | 25.000 | 92.969 | 100.000 | 23.438 |
| 4096 | adaptive | 100.000 | 91.406 | 100.000 | 91.406 |
| normal96 | original | 97.656 | 93.750 | 100.000 | 91.406 |
| normal96 | adaptive | 100.000 | 95.312 | 100.000 | 95.312 |
| normal96_16 | original | 96.094 | 91.406 | 96.094 | 83.594 |
| normal96_16 | adaptive | 99.219 | 91.406 | 95.312 | 85.938 |

Native vs differentiable implementation: max logit absolute error on 2 short examples/seed/mode = 1.9073486e-06, max h/m/A error = 9.5367432e-07. This is a short test, not a long-sequence numerical proof.

## Rewrite stress — latest marked value, 1024 steps

New 64 examples per seed, final queried key is rewritten to a different value. For 1 extra write the rewrite occurs immediately after the prefix; for 4/16/64, marked writes are distributed across the distractor interval, final write immediately before query. Thus count and recency both differ across cases. No additional training. Accuracy on latest value:

| Extra writes | Original | No decay | AMP |
|---:|---:|---:|---:|
| 1 | 26.562% | 92.969% | 100.000% |
| 4 | 94.531% | 87.500% | 85.156% |
| 16 | 91.406% | 82.812% | 79.688% |
| 64 | 86.719% | 68.750% | 71.875% |

AMP preserves delayed write but suffers interference when writes are frequent. Do not select as unconditional replacement for original.

## Structured timing, full MLP+ISB pass, B1

CPU process time, 1 thread, mean of 5-measurement medians across both seeds. Other experiments ran concurrently on other allocated CPU cores, so small differences are not evidence of speedup.

| T | original | slow_999 | slow_9999 | no_decay | write_mask | adaptive |
|---:|---:|---:|---:|---:|---:|---:|
| 96 | 1.880 | 1.847 | 1.896 | 1.803 | 1.858 | 1.824 |
| 1024 | 13.968 | 13.640 | 13.930 | 13.743 | 13.943 | 13.845 |
| 4096 | 59.238 | 58.637 | 59.892 | 62.601 | 59.993 | 60.170 |

## Text diagnosis and training

Same Lee raw byte corpora as v0.1, original Host 323904 parameters frozen, original adapter checkpoint reused. No explicit text write labels. Evaluate same held-out blocks at each length (1024, 4096, 16384, 24576 scored bytes). Bytes are not statistically independent. All continuing variants train on identical 24 contiguous batches B6 T256 = 36864 target bytes, AdamW lr=.0008, loss accumulated per 64-token chunk, truncated BPTT, state detached between chunks. MLP matched approximate parameter count. Short_reset resets all state per 64 tokens during training, evaluated carry unless stated. Long_carry uses original memory; adaptive_carry AMP; gated_read_carry AMP + learned scalar gate 2*sigmoid(linear(host_feature)) multiplying the residual correction, 97 additional parameters. Two_contour resets h/m each 64 tokens, retains A and started during training and selected inference. Two_contour evaluated also carry/reset-all. All text experiments one seed. No selection on a separate validation corpus: this is exploratory comparison, requires independent confirmation.

### Frozen weights, T4096

| Mode | PPL | Top1 % |
|---|---:|---:|
| original | 15.42858 | 23.735 |
| slow | 15.42570 | 23.710 |
| write_mask | 15.42910 | 23.759 |
| adaptive | 15.42771 | 23.730 |
| no_decay | 15.42549 | 23.710 |
| reset64 | 13.65616 | 26.196 |
| reset_A64 | 15.42513 | 23.836 |
| reset_hm64 | 13.68273 | 26.343 |

### Text PPL

| Mode | 64 | 256 | 1024 | 4096 |
|---|---:|---:|---:|---:|
| full | 15.6253 | 15.1013 | 14.6500 | 14.4831 |
| local | 15.7238 | 14.7015 | 14.0996 | 13.8888 |
| original | 15.4505 | 15.4849 | 15.5529 | 15.4286 |
| mlp_original | 16.0962 | 14.3318 | 13.6827 | 13.4709 |
| mlp_long | 15.4405 | 14.0936 | 13.5010 | 13.2847 |
| short_reset | 15.1884 | 14.8739 | 14.2763 | 14.0638 |
| long_carry | 15.8425 | 14.6538 | 14.0685 | 13.8792 |
| adaptive_carry | 15.5080 | 14.8855 | 14.3002 | 14.0414 |
| gated_read_carry | 15.0620 | 14.1792 | 13.5850 | 13.3722 |
| original_reset | 15.5043 | 14.2862 | 13.7184 | 13.5287 |
| long_carry_reset | 15.3947 | 14.3559 | 13.8158 | 13.6188 |
| adaptive_carry_reset | 15.2057 | 14.2559 | 13.7355 | 13.5328 |
| gated_read_reset | 15.0283 | 14.0924 | 13.5368 | 13.3310 |
| two_contour_carry | 15.9182 | 15.6340 | 15.1038 | 14.8495 |
| two_contour_reset | 15.9182 | 14.7750 | 14.2061 | 14.0351 |
| two_contour_A_only | 15.9182 | 14.7087 | 14.1414 | 13.9683 |

### Text top1 byte accuracy, T4096

| Mode | Top1 % |
|---|---:|
| full | 23.905 |
| local | 25.269 |
| original | 23.735 |
| mlp_original | 26.636 |
| mlp_long | 26.681 |
| short_reset | 25.525 |
| long_carry | 25.765 |
| adaptive_carry | 26.188 |
| gated_read_carry | 26.485 |
| original_reset | 26.314 |
| long_carry_reset | 25.736 |
| adaptive_carry_reset | 26.099 |
| gated_read_reset | 26.444 |

### Adapter training cost (wall seconds)

| Mode | Adapter params | Steps | Scored bytes | Wall s |
|---|---:|---:|---:|---:|
| mlp_long | 377218 | 24 | 36864 | 0.928 |
| short_reset | 377161 | 24 | 36864 | 16.801 |
| long_carry | 377161 | 24 | 36864 | 15.852 |
| adaptive_carry | 377161 | 24 | 36864 | 15.439 |
| gated_read_carry | 377258 | 24 | 36864 | 17.862 |
| two_contour | 377161 | 24 | 36864 | 18.091 |

Pretraining time excluded, two_contour 1 thread, other text runs 2 threads. Some runs overlapped with structured tests. No optimizer state peak measurement.

### Final paired text speed, ms

B1 full forward, 2 threads, 7 alternating wall-time measurements after warmup, no other lab processes running. Not token generation, no actual KV cache.

| T | Full | Local | MLP continued | BPCN original | AMP+read gate |
|---:|---:|---:|---:|---:|---:|
| 64 | 1.680 | 1.458 | 2.399 | 3.431 | 3.494 |
| 256 | 5.155 | 3.688 | 6.800 | 8.910 | 9.123 |
| 1024 | 19.033 | 7.182 | 27.640 | 31.515 | 20.298 |
| 4096 | 164.527 | 25.669 | 71.596 | 89.961 | 77.143 |

Timing variance remains substantial (raw timings included). Native plan sizes (bytes): {'original': 148688, 'gated': 148688}. Native short logit comparison and full-vs-128-step chunking in text.json (same host features; chunk error zero for four checked modes). Weights original total 701065 parameters; AMP+read gate 701162; +388 bytes FP32. AMP alone adds no trainable parameters or state; read gate adds 97. All use 6144-byte recurrent state (+ bool), no peak RSS/VRAM or energy measured.

## Interpretation

AMP is a strong candidate for explicit sparse-write workloads (100% retrieval on 128 delayed cases at T4096 vs 25% original), but the rewrite test exposes a meaningful frequent-write tradeoff. Language quality improved after additional training; best carry PPL 13.372 vs original 15.429, but matched continued MLP PPL 13.285 and same BPCN with reset16 PPL 13.331. Text result does not establish useful long-range state benefit. A-only reset ablation identifies h/m accumulation as main measured source of text degradation in original checkpoint; resetting h/m while retaining A improves over carry but only marginally over full reset. Need train learned write/read policies with retrieval supervision and independent text validation; no claim about full 100M LLM. No changes applied to original project.

## Reproduction

Archive includes three sibling directories. Linux x86-64 AVX2/FMA, Python, torch, numpy, scikit-learn, numba. Lee corpora are not redistributed; set CORPUS_DIR to gensim test data. From BPCN_512_Transfer_Lab build the original shared libraries if needed (native.cpp, train.cpp). From BPCN_Memory_Improvement_Lab build modified native512.cpp:

```sh
g++ -O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared native512.cpp -o libbpcn_native512.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python structured.py
python text_ablation.py
STEPS=24 python text_improve.py
python two_contour.py
python rewrite_test.py
python final_text_speed.py
```

## Input checkpoint and corpus hashes

- mlp_warm_11.pt: 2551e66af64cc4f73ed66dde81a5c3260d08772848f5e6a3d4d59590f303c3ca
- mlp_warm_22.pt: eb534217758c8f5c41f16dea922dea42d554a8bcd856a9355f4b06e4584a3d67
- transformer_warm_11.pt: 43fd26e3a8ea5f5a8e9983b40457e8169266dc53093bac7d920fba66858e6c24
- bpcn.pt: 7bf594f8fcc9e073242f0b9e2b933a79f7d2ab6009f0c35a4f0285f7e8927de8
- mlp.pt: 748b4a5e7d1c3acd13e6a8096f87f2685973c2dbe2de0f4e30e35155ab09ce84
- text_host.pt: 5f89b8a4025cc8853a083a1c712019c9b8fe4fc865cfa86521c7d449c22ffa4c
- lee_background.cor: 5d78d6dafd953bbf65797bef09a9ffb9ec430583381be705f8fd460000f370fb
- lee.cor: a878f9a58f6743c32985c56c2f2f75988386216b38a4023a01fd3bcf7884d93e
