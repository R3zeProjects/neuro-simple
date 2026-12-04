# Паспорта подсистем

- `V04-svyaz4` (`SVYAZ_v04/svyaz4/`): высокоуровневый Python-пакет (14 модулей: `store`, `session`, `language`, `patterns`, `evidence`, `fusion`, `qa`, `neural`, `system`, `legacy`, `train_router`, `training_data`, `__main__`, `__init__`).
- `V04-CORE` (`SVYAZ_v04/*.py`, `*.cpp`, `*.so`): низкоуровневые ядра (`svyaz.py`, `address_core.py`, `native_merge.*`, `native_address.*`) и бинарные библиотеки.
- `V04-vendor` (`SVYAZ_v04/vendor/`): унаследованные модули BPCN (`brain.py`, `compute.py`, `banks.py`, `isb.py`, `optimize.py`, `native*.cpp`).
- `LAB-ROOT` (`layer_trial.py`, `structured_trial.py`, `extra_checks.py`, `make_report.py`): скрипты обучения, бенчмаркинга и отчётности.
