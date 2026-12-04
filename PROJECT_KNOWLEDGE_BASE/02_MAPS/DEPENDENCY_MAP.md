# Карта архитектурных зависимостей

Всего в `RELATION_GRAPH.json` зафиксировано **2838** направленных связей:
- `BELONGS_TO`: 1100
- `CONTAINS`: 1040
- `DUPLICATES`: 394
- `DERIVED_FROM`: 159
- `DEPENDS_ON`: 131
- `CALLS`: 5
- `TESTS`: 4
- `DOCUMENTS`: 3
- `GENERATES`: 2

```mermaid
flowchart TD
    LAB_SH["run_training.sh / run_bench_and_struct.sh"] -->|CALLS| LT["layer_trial.py"]
    LAB_SH -->|CALLS| ST["structured_trial.py"]
    EC["extra_checks.py"] -->|DEPENDS_ON| LT
    EC -->|DEPENDS_ON| ST
    MR["make_report.py"] -->|GENERATES| SUM["summary.json / REPORT.md"]
    LT -->|DEPENDS_ON| LEG["svyaz4/legacy.py"]
    LT -->|DEPENDS_ON| NM["native_merge.py / svyaz.py"]
    ST -->|DEPENDS_ON| OP["operator_train.py / address_core.py"]
    ST -->|DEPENDS_ON| NA["native_address.py"]
    LEG -->|DEPENDS_ON| CP["SVYAZ_v04/checkpoints/*.pt"]
    NM -->|CALLS| SO_M["libsvyaz.so"]
    NA -->|CALLS| SO_A["libsvyaz_address.so"]
    SYS["svyaz4/system.py (SVYAZ)"] -->|USES| STORE["svyaz4/store.py"]
    SYS -->|USES| SESS["svyaz4/session.py"]
    SYS -->|USES| EVID["svyaz4/evidence.py"]
    SYS -->|USES| QA["svyaz4/qa.py"]
    QA -->|USES| FUS["svyaz4/fusion.py"]
    S21["stages/21_SVYAZ_v0.4"] -.->|DERIVED_FROM| V04["SVYAZ_v04/"]
```
