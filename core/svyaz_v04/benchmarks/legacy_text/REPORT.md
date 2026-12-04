# SVYAZ v0.3 — frozen text evaluation

## Scope
Actual execution, CPU AMD EPYC 9V74, PyTorch 2.10.0+cpu, one thread. Existing `text_router_v2_11.pt` and `text_router_v2_22.pt`, existing C++ `libfacts.so` from BPCN_SVYAZ_v03, no weight changes or architecture changes. Tested text router and exact store only. The v0.3 text session does not integrate retrieved payloads into a Transformer or the 512-neuron core; this is NOT a perplexity, LLM generation or GPU test. The learned 64->32 numerical semantic address encoder was not used for text because it has no text embedding contract. Default `process` proposes writes instead of committing; automatic-write stress uses explicit opt-in (equivalent to `allow_supported_write=True`).

## Data and method
Six conditions per text type (clean no distractors; 16 potentially misleading statements with no extra news; then those same statements + 290, 1032, 4113, 16398 whitespace-separated words of distractors). There are 16 invented English facts and four Russian facts, updated at every fourth item. Four unknown keys per episode. Controlled English uses the known grammar but new entities/values. Free English/Russian assertions and queries are manually written. Same facts and distractors are reused across conditions and seeds; counts are evaluations, not independent samples. Five historical Lee corpus paragraphs (zero-based lines 1,14,19,21,48) are split at sentence punctuation; repeated as distractors for long contexts. 13 manually annotated facts in separate real-news extraction task, two question formulations per fact. News text is not redistributed, the local gensim test data file is required. Manual annotations are passed only to the oracle API control and evaluation; not to the trained router or grammar-only control. A correct answer is exact UTF-8 equality to the expected payload. No claim that these historical articles describe current facts. Negative statements test a chosen policy: do not automatically replace definite stored values using hypothetical, negated, uncertain or quoted propositions. No new training or tuning on these tests.

## Results: answers after sequential writes, both seeds
| Scenario | Unguarded neural | Neural + grammar guard | Grammar only | Oracle exact API |
|---|---:|---:|---:|---:|
| Controlled English, no ambiguous statements |32/32|32/32|32/32|32/32|
| Controlled English, ambiguous statements, at every tested delay |24/32|27/32|18/32|32/32|
| Free English, every delay |0/32|0/32|0/32|32/32|
| Free Russian, every delay |0/8|0/8|0/8|8/8|
| Actual news, canonical questions |0/26|0/26|not tested|26/26|
| Actual news, free questions |0/26|0/26|not tested|26/26|

In the controlled clean case, all 40 intended writes (20 per seed) and all eight unknown-key MISS outcomes succeed. With ambiguous statements, five erroneous accepted writes across two seeds (four seed 11, one seed 22) cause five incorrect answers; raw neural accepts nine misleading statements even at zero delay; grammar-only accepts 18. At 16398 words, raw neural accepts 87 wrong writes for controlled English (includes repeated distractor statements); guarded still accepts five. Guarded free-form questions on English and Russian are rejected or return MISS rather than answer correctly. Actual news guarded produces zero stored records. Results do not prove general factual understanding or reliable autonomic write authorization.

## Isolation of reading (all correct records explicitly preloaded)
| Data | Canonical English query | Free natural query |
|---|---:|---:|
| Fictional English |32/32|0/32|
| Fictional Russian payload and entity |8/8|0/8|
| Historical news |19/26|0/26|

The canonical Russian condition means English grammar with Russian key spans; not Russian grammar support. Direct API upper bound does not require understanding language. Unknown words can be copied but are not interpreted semantically.

## Timing, actual sequential TextFactSession.process calls
Three wall-time repeats per seed, mean of two seed medians. Includes per-sentence parsing, grammar check, and C++ store operations; excludes model load, document segmentation, LLM and neural core. Not an LLM tokens/s metric. 
| Distractor words | Total sentences in scenario | Mean median ms |
|---:|---:|---:|
|290|69|52.1754|
|4113|232|170.6800|
|16398|756|600.5680|

512-slot exact store allocation: 110680 bytes (~108.09 KiB), independent of processed text length for this capacity. Excludes router weights, framework allocations, core state, other memory. Exact API accepted 64-byte keys, 128-byte values, and corresponding UTF-8 examples; rejected 65-byte keys and 129-byte values. Limits measured in bytes, not characters.

## Conclusions
The storage layer works once addresses/values are supplied. Automatic extraction, query interpretation and policy-aware writes are the primary blockers. No end-to-end LLM integration or speed comparison to a Transformer can be inferred. No modifications to previous branch. Recommended next stage: bilingual span/intent encoder with explicit write/negation/uncertainty/reference handling, supervised on separate data; retain confirmed-write default; evaluate extraction and query independently and against a stronger text retrieval baseline before LLM integration.

## Reproduction
With the original v0.3 archive unpacked and native libraries built, set SVYAZ_ROOT to its directory and LEE_CORPUS to the original gensim lee.cor file. Run test_text.py and query_isolation.py with Python + PyTorch + numpy and dependencies of v0.3. See raw results.json, query_isolation.json, run.log. Corpus SHA-256 and CPU recorded in results.json. This archive contains tests and outputs only, not a new model/checkpoint or raw source corpus.
