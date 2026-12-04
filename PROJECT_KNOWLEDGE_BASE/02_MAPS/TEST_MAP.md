# Карта тестирования

- **Модульные/интеграционные тесты СВЯЗЬ v0.4:** `SVYAZ_v04/tests/test_v04.py` (15 pytest-тестов).
- **Бенчмарки СВЯЗЬ v0.4:** `SVYAZ_v04/benchmarks/` (`store_bench.py`, `qa_bench.py`, `paired_text_speed.py`, `legacy_text/test_text.py`, `query_isolation.py`).
- **Скрипты верификации и абляций Layer Lab:** `layer_trial.py --bench`, `structured_trial.py --bench`, `extra_checks.py`.
- **Тестовые данные:** `test_data/*.npz` (9 файлов), `external_fixture_reference/scikit_learn/digits.csv.gz`.

Детали в [05_TESTING/TEST_REGISTRY.csv](../05_TESTING/TEST_REGISTRY.csv) и [05_TESTING/COVERAGE_MATRIX.csv](../05_TESTING/COVERAGE_MATRIX.csv).
