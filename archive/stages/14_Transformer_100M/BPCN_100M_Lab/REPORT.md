# BPCN-ISB512 + Transformer 100M — CPU experiment

## Scope

Actual 12-layer d1024 Transformer, 16 attention heads, FFN width 2048, FP32. Inputs are the existing 24-feature synthetic protocol (explicit event and operation markers), not natural language. The same shared backbone and initial readout are used for each variant. Seed 11. CPU AMD EPYC 9V74, PyTorch 2.10.0+cpu, four threads. No CUDA. Eight shared full-attention SGD steps (B8, 64 samples), followed by freezing the backbone. New 128 samples, four epochs B16 (32 Adam steps), cached full/window8 features. Baseline readout trains on average of full/local losses. BPCN uses local features, with warm (previously trained 512 core) and cold (random core) variants. Matched MLP adapter trained on both full/local features, same 32 steps and fresh samples. BPCN prior training, explicit routing and differing training costs preclude claims of universal superiority or equal total training budget. Native skip_poly16 used at inference. The 100M weights are not saved; reproducible common backbone training in benchmark100.py and controls.py. Only heads and adapters are saved.

## Resources

Base parameters: 100,842,512; BPCN adapter+core parameters: 890,345; total 101,732,857; BPCN active estimate 632,169. FP32 weights: 384.684 MiB vs 388.080 MiB. State: 6144 B plus boolean. Additional native plan 148680 B and torch plan 58368 B. Process lifetime RSS peak 1297.67 MiB, NOT a per-model memory comparison. Plan construction and training feature caching outside inference timing.

## Accuracy: correct counts / test count (memory, sum, rules, joint)

| Case | Mode | Memory | Sum | Rules | Joint | N |
|---|---|---:|---:|---:|---:|---:|
| 24 | full | 11 | 9 | 2 | 0 | 32 |
| 24 | local | 8 | 6 | 5 | 0 | 32 |
| 24 | warm | 28 | 30 | 32 | 26 | 32 |
| 24 | cold | 10 | 16 | 5 | 0 | 32 |
| 96 | full | 10 | 3 | 6 | 1 | 32 |
| 96 | local | 17 | 4 | 5 | 0 | 32 |
| 96 | warm | 30 | 24 | 32 | 22 | 32 |
| 96 | cold | 10 | 11 | 9 | 1 | 32 |
| 96_16 | full | 12 | 5 | 4 | 0 | 32 |
| 96_16 | local | 12 | 9 | 4 | 0 | 32 |
| 96_16 | warm | 29 | 24 | 31 | 22 | 32 |
| 96_16 | cold | 10 | 10 | 8 | 2 | 32 |
| 384_64 | full | 1 | 1 | 2 | 0 | 8 |
| 384_64 | local | 1 | 3 | 3 | 0 | 8 |
| 384_64 | warm | 3 | 6 | 8 | 1 | 8 |
| 384_64 | cold | 1 | 2 | 1 | 0 | 8 |

## Timing: full forward, wall ms, median of three interleaved repetitions

| T_B | Full | Local | Warm BPCN |
|---|---:|---:|---:|
| 24_1 | 45.675 | 46.180 | 60.036 |
| 96_1 | 103.068 | 127.492 | 124.099 |
| 384_1 | 399.565 | 379.961 | 391.876 |
| 96_8 | 665.341 | 688.121 | 709.618 |
| 384_4 | 1581.938 | 1522.478 | 1527.680 |
| 1024_1 | 1141.487 | 931.636 | 956.923 |

## Adaptation and costs

Common training wall 6.117s. Shared feature preparation 6.411s (full+local). Times below exclude feature preparation, earlier warm-core training, and common backbone training. No full native backward.

| Mode | Trainable params | 32 steps, wall s | Final train loss |
|---|---:|---:|---:|
| baseline | 16400 | 0.0711 | 2.372469 |
| warm | 906745 | 2.4864 | 0.058250 |
| cold | 906745 | 2.6716 | 1.105689 |
| Matched MLP | 906741 | 0.7944 | 2.313776 |

## State ablation, matched MLP

| Case | Mode | Memory | Sum | Rules | Joint | N |
|---|---|---:|---:|---:|---:|---:|
| 96 | full_base | 10 | 3 | 6 | 1 | 32 |
| 96 | local_base | 17 | 4 | 5 | 0 | 32 |
| 96 | mlp_full | 6 | 2 | 5 | 0 | 32 |
| 96 | mlp_local | 11 | 4 | 3 | 0 | 32 |
| 96 | bp_full_state | 30 | 24 | 32 | 22 | 32 |
| 96 | bp_chunk_carry | 30 | 24 | 32 | 22 | 32 |
| 96 | bp_chunk_reset | 8 | 3 | 9 | 0 | 32 |

Chunk carry max logit absolute difference vs one BPCN call (96): 2.86102295e-06. Host features computed once, local nonoverlapping blocks; not a streaming KV implementation.

| 96_16 | full_base | 12 | 5 | 4 | 0 | 32 |
| 96_16 | local_base | 12 | 9 | 4 | 0 | 32 |
| 96_16 | mlp_full | 9 | 5 | 3 | 0 | 32 |
| 96_16 | mlp_local | 14 | 9 | 3 | 0 | 32 |
| 96_16 | bp_full_state | 29 | 24 | 31 | 22 | 32 |
| 96_16 | bp_chunk_carry | 29 | 24 | 31 | 22 | 32 |
| 96_16 | bp_chunk_reset | 12 | 7 | 5 | 0 | 32 |

Chunk carry max logit absolute difference vs one BPCN call (96_16): 3.81469727e-06. Host features computed once, local nonoverlapping blocks; not a streaming KV implementation.


## Interpretation and limitations

The warm BPCN improves these synthetic tasks with a short local attention window. Resetting state at each 8-step boundary removes most of the benefit, evidence for the role of the state in this trained model. Cold BPCN is much weaker after 32 updates. The full-attention Transformer is severely undertrained, and the 384/64 test has only 8 samples. No claim of superiority on natural language or a well-trained 100M Transformer. Speed at 1024 measured without quality test. The theoretical FP32 full KV cache is 2*12*1024*4*T bytes; hypothetical local KV buffer at 8 plus BPCN state is 792576 B (+ boolean). No actual KV cache, token decoding, CUDA, or per-model peak RSS/VRAM test. No production sources modified. Native vs BE comparison on 4 samples at T96: max absolute logit difference 3.814697265625e-06, final class mismatches 0.

## Reproduction

Use Python/PyTorch CPU, NumPy, Numba, scikit-learn, Linux AVX2/FMA. Extract sibling folders. Run benchmark100.py then controls.py with OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4. If needed rebuild .so files in BPCN_512_Transfer_Lab: g++ -O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared native512.cpp -o libbpcn_native512.so; similarly native.cpp to libbpcn_native.so and train.cpp to libbpcn_train.so. Raw results JSON and logs included.
