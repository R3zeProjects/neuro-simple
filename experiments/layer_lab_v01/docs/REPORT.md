# СВЯЗЬ Layer Placement Lab v0.1 — исследовательский отчёт

## Scope and method

Исходный архив СВЯЗЬ v0.4 распакован в отдельную директорию; обученные веса ядра не модифицировались. Использован один и тот же унаследованный core512 для соответствующего seed. Исследуется замена половины скрытых FFN-единиц (512 из 1024) в одном слое выходами 512 рекуррентных клеток, а не размещение 512 независимых блоков. Два слоя d64, 4 головы, FP32; FFN expansion 16x выбран специально для эксперимента и не типичен для большинства LLM. Сравнение: local, external full, external_matched (уменьшенный первый FFN с внешним блоком), inside_early (замена первого FFN), inside_late (замена второго FFN). При matching ранний вариант и external_matched имеют одинаковые обычные слои по ширине, число параметров и состояние. Поздний вариант имеет тот же общий бюджет, но уменьшен другой слой. Внешний и встроенный блоки используют одинаковую read projection 512->64 и sigmoid gate; отличия — расположение, вход и дальнейшая обработка. Это не один-в-один эквивалент обычного GELU нейрона. Веса core заморожены; host и адаптеры обучены с нуля. Внешняя SQLite память и FactFusion отключены: измеряется вклад рекуррентного ядра. Не benchmark полной v0.4 QA системы.

CPU Intel Xeon Platinum 8573C, Linux, PyTorch 2.10.0+cpu, 1 thread per process, до 4 concurrent training workers. CPU times reflect allocated process time, not measured energy. Inference paired series after training, 7 alternating wall-time measurements text, 5 structured, persistent native plans prebuilt. All forward passes include host, core, readout; no actual autoregressive token generation/KV cache; no peak RSS/VRAM or GPU. Text time and structured time are separate series.

### Text

Lee background 360082 bytes training, Lee 24658 bytes held out. Byte LM and synthetic 8-class delayed code recall trained together (200 AdamW steps, 8 text + 8 recall sequences per step, alternating T64/T128; 153600 scored training bytes and 1600 recall sequences per seed/mode). Query does not contain code. Same sampling streams within seed; independent train/test corpora, overlapping test byte spans. Non-overlapping causal chunks W16. One recurrent update per observed complete chunk; current chunk reads only previous chunk state. This is equivalent to v0.4 continuous causal adapter without retrieved facts (FactFusion omitted because no facts). Event markers including write and FPN operations remain zero, so 96 FPN cells are inactive and the protected matrix is not written on ordinary text. No claim of arbitrary fact extraction. Text models have all 10 banks. PPL below arithmetic mean of per-seed perplexities (same sample count), not pooled NLL.

### Structured

Independent structured training family: 2048 generated T24 sequences, 120 steps B16 sampled with replacement; identical train data and order within seed. Core from load_final with compact addressed memory, ACC, ten banks. Explicit observed raw event/key/operation markers passed through intact with bounded learned host residual (+/-0.25 on unmasked fields). Recurrent update per step, causal W8. Host-only head trained with final task cross-entropy and intermediate sum/rule labels (loss weight .25 each); no labels passed to forward. Inference separately with inherited frozen direct heads at observable query markers (legacy) and with recurrent residual disabled (disabled), without direct heads. Structured core itself has prior training on this family, local baseline does not; comparisons between hybrid placements share core history. Six held-out conditions: 128 each for T24,T96,T96/16; 64 each for T384/64,T1024 delay,T1024 with 64 rewrites and gap256, per seed. 1152 cases/model across seeds, not all independent due task family. This evaluates four known keys/four value classes and three learned operators on five values, not arbitrary facts or math.

## Parameter count and training costs

| mode | text allocated | text trainable | structured allocated | structured trainable | text CPU s | structured CPU s |
|---|---|---|---|---|---|---|
| Transformer local | 332808 | 332808 | 301392 | 301392 | 18.448 | 2.293 |
| SVYAZ external | 692871 | 368801 | 660642 | 335849 | 16.890 | 23.911 |
| SVYAZ external matched | 626823 | 302753 | 594594 | 269801 | 18.753 | 21.386 |
| SVYAZ FFN1 | 626823 | 302753 | 594594 | 269801 | 16.950 | 20.768 |
| SVYAZ FFN2 | 626823 | 302753 | 594594 | 269801 | 18.268 | 17.346 |

All allocated parameters include frozen masked weights. 66048 ordinary FFN parameters removed in each reduced configuration. State (numeric FP32) continuous 8192 B, compact structured 6656 B per sequence; no state for local baseline, flags excluded. Native plans and host activations separate.

## Text PPL

| mode | 64 | 128 | 512 | 1024 |
|---|---|---|---|---|
| Transformer local | 12.88152 | 13.19116 | 12.78909 | 12.81235 |
| SVYAZ external | 12.86897 | 13.17243 | 12.76613 | 12.78971 |
| SVYAZ external matched | 12.82586 | 13.15705 | 12.72214 | 12.76385 |
| SVYAZ FFN1 | 12.84628 | 13.17843 | 12.75156 | 12.79012 |
| SVYAZ FFN2 | 13.00875 | 13.31827 | 12.90451 | 12.93539 |

## Text delayed code accuracy (%)

| mode | 64 | 128 | 512 | 1024 |
|---|---|---|---|---|
| Transformer local | 12.109 | 10.938 | 11.719 | 10.938 |
| SVYAZ external | 12.109 | 10.938 | 11.719 | 10.938 |
| SVYAZ external matched | 12.109 | 10.938 | 11.719 | 10.938 |
| SVYAZ FFN1 | 12.109 | 10.938 | 11.719 | 10.938 |
| SVYAZ FFN2 | 12.109 | 10.938 | 11.719 | 10.938 |

No useful delayed code retention established; all models near chance 12.5%. Exact counts and disabled-read ablation in summary.json and per-seed results.

## Structured joint accuracy, host-only (%)

| case | Transformer local | SVYAZ external | SVYAZ external matched | SVYAZ FFN1 | SVYAZ FFN2 |
|---|---|---|---|---|---|
| 24 | 1.562 | 99.219 | 99.609 | 100.000 | 99.219 |
| 96 | 0.391 | 88.281 | 88.672 | 94.531 | 86.719 |
| 96_16 | 0.391 | 89.062 | 89.062 | 96.094 | 89.453 |
| 384_64 | 0.000 | 79.688 | 80.469 | 94.531 | 77.344 |
| 1024_delay | 0.781 | 85.156 | 84.375 | 97.656 | 85.938 |
| 1024_rewrite64 | 0.000 | 87.500 | 89.062 | 96.875 | 89.844 |

## Structured joint accuracy with legacy direct heads (%)

| case | SVYAZ external | SVYAZ external matched | SVYAZ FFN1 | SVYAZ FFN2 |
|---|---|---|---|---|
| 24 | 100.000 | 100.000 | 100.000 | 100.000 |
| 96 | 100.000 | 100.000 | 100.000 | 99.219 |
| 96_16 | 100.000 | 100.000 | 100.000 | 99.219 |
| 384_64 | 100.000 | 100.000 | 100.000 | 99.219 |
| 1024_delay | 100.000 | 100.000 | 100.000 | 100.000 |
| 1024_rewrite64 | 100.000 | 100.000 | 100.000 | 100.000 |

## Structured joint accuracy, recurrent read disabled (%)

| case | SVYAZ external | SVYAZ external matched | SVYAZ FFN1 | SVYAZ FFN2 |
|---|---|---|---|---|
| 24 | 0.391 | 0.391 | 0.391 | 1.172 |
| 96 | 0.000 | 0.391 | 0.391 | 0.000 |
| 96_16 | 0.781 | 1.172 | 1.953 | 0.391 |
| 384_64 | 0.000 | 0.781 | 0.000 | 0.781 |
| 1024_delay | 0.000 | 0.000 | 0.781 | 0.000 |
| 1024_rewrite64 | 0.781 | 0.781 | 0.781 | 2.344 |

## Inference timing (ms, mean of medians)

### Text

| T | B | Transformer local | SVYAZ external | SVYAZ external matched | SVYAZ FFN1 | SVYAZ FFN2 |
|---|---|---|---|---|---|---|
| 64 | 1 | 1.0618 | 2.0888 | 1.8963 | 2.0806 | 2.0001 |
| 128 | 1 | 1.8040 | 3.3880 | 2.8650 | 3.1596 | 2.5907 |
| 512 | 1 | 4.8079 | 6.3695 | 5.2593 | 5.8629 | 5.3196 |
| 1024 | 1 | 15.6057 | 16.0984 | 11.7818 | 11.1434 | 12.4945 |
| 128 | 16 | 26.5100 | 29.2470 | 21.1935 | 21.3440 | 23.2540 |
| 512 | 8 | 53.4498 | 65.2087 | 44.6246 | 46.9805 | 47.4240 |

### Structured with legacy heads

| T | B | Transformer local | SVYAZ external | SVYAZ external matched | SVYAZ FFN1 | SVYAZ FFN2 |
|---|---|---|---|---|---|---|
| 24 | 1 | 0.9064 | 2.4169 | 2.2914 | 2.4661 | 2.1035 |
| 96 | 1 | 1.5181 | 3.9725 | 3.3780 | 4.0961 | 3.7955 |
| 384 | 1 | 5.1346 | 10.2356 | 11.0049 | 10.3135 | 9.8754 |
| 96 | 32 | 41.1368 | 88.0913 | 71.8446 | 64.8125 | 69.2035 |
| 96 | 128 | 208.5673 | 384.9068 | 359.6488 | 359.7914 | 346.0456 |
| 1024 | 1 | 9.8238 | 19.4972 | 18.1253 | 19.5524 | 19.4732 |

## Numerical and causal verification

See per-seed paired JSON and summary.json. Text future-token perturbation, reference-vs-native comparison, full-vs-chunked streaming; structured native/reference and chunk carry. Tests are finite samples, not formal proofs.

## Additional controls

Official v0.4 structured MLP checkpoint (different host, no new training); direct test of the existing API.

| case | official v0.4 joint % |
|---|---|
| 24 | 100.000 |
| 96 | 100.000 |
| 96_16 | 100.000 |
| 384_64 | 100.000 |
| 1024_delay | 100.000 |
| 1024_rewrite64 | 100.000 |

Contiguous 1024-byte Lee evaluation, mean PPL over both seeds; disable only previous recurrent contribution, same weights.

| mode | carry | disabled |
|---|---|---|
| Transformer local | 12.91559 | — |
| SVYAZ external | 12.89379 | 12.91290 |
| SVYAZ external matched | 12.86909 | 12.88582 |
| SVYAZ FFN1 | 12.89368 | 12.89814 |
| SVYAZ FFN2 | 13.03834 | 13.04981 |

Corpus hashes and test indices in extra_checks.json and test_data; Lee raw text not distributed.

## Reproduction and limitations

Build the original v0.4 dependency in SVYAZ_v04 using ./build_v04.sh. Set CORPUS_DIR to gensim test data containing the two Lee files (SHA-256 in extra_checks.json). Run sh run_training.sh; then sh run_bench_and_struct.sh; then python extra_checks.py; then python make_report.py. JSON files contain raw metrics and timings, .pt files trained models, test_data holds synthetic inputs/labels and text corpus sampling offsets. Remove *_done sentinel files before fresh reproduction. Do not mix pilot runs with final 200/120 step runs.

The experiment is small, two seeds, short training, frozen BPCN weights, synthetic explicit event protocol for structured tasks. Not a 100M benchmark, no GPU, no end-to-end memory extraction, no full attention baseline, no claim of general superiority or arbitrary facts. Improvements from width reduction must be distinguished from placement effects. The early placement is an experimental candidate, not an accepted production migration.
