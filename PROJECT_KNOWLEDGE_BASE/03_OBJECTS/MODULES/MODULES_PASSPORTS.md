# Паспорта ключевых модулей

| Модуль | Путь | Назначение | Зависимости |
|---|---|---|---|
| `layer_trial` | `layer_trial.py` | Текстовый байтовый LM + delayed recall, 5 режимов размещения | `svyaz4.legacy`, `native_merge`, `svyaz`, `torch` |
| `structured_trial` | `structured_trial.py` | Структурированный протокол T24..T1024 с компактной памятью | `layer_trial`, `operator_train`, `address_core`, `native_address`, `brain`, `compute` |
| `extra_checks` | `extra_checks.py` | Экспорт `.npz` датасетов, проверка official v0.4 и 1024-byte carry/disabled | `layer_trial`, `structured_trial`, `svyaz4.legacy`, `brain`, `compute` |
| `make_report` | `make_report.py` | Генерация `summary.json` и `REPORT.md` | JSON-результаты в корне |
| `svyaz4.system` | `SVYAZ_v04/svyaz4/system.py` | Фасад `SVYAZ` (Store + Session + Evidence + QA) | `.store`, `.session`, `.evidence`, `.neural`, `.qa`, `.fusion` |
| `svyaz4.store` | `SVYAZ_v04/svyaz4/store.py` | SQLite `FactStore` с CAS-ревизиями, лимитами и аудитом | `sqlite3`, `threading.RLock` |
| `svyaz4.session` | `SVYAZ_v04/svyaz4/session.py` | Политика доверия, запись/чтение, разрешение неоднозначности | `.store`, `.language`, `.neural` |
| `svyaz4.fusion` | `SVYAZ_v04/svyaz4/fusion.py` | `FactFusion` и `ContextAdapter` (причинный chunking) | `torch`, `svyaz4.legacy`, `native_merge` |
