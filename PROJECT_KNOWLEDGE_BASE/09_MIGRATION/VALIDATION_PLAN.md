# План валидации после миграции
1. Проверка SHA-256 всех перенесённых `.pt`, `.npz` и исходных файлов.
2. Проверка синтаксиса Python (`py_compile`) всех скриптов после обновления путей.
3. На Linux x86-64: `./build_v04.sh`, `pytest -q tests/test_v04.py`, `python make_report.py`.
