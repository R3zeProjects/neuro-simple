# Рекомендуемая структура (Вариант C)

С учётом разрешения на удаление старой организации структуры в пользу новой:

```text
Нейрон/
├── README.md                    # Единая точка входа в проект
├── requirements.txt             # Корневые зависимости
├── core/
│   └── svyaz_v04/               # Единый канонический код СВЯЗЬ v0.4 (без дубля в stages/21)
├── experiments/
│   └── layer_lab_v01/
│       ├── src/                 # layer_trial.py, structured_trial.py, extra_checks.py, make_report.py
│       ├── scripts/             # run_training.sh, run_bench_and_struct.sh
│       ├── checkpoints/         # 20 файлов *.pt
│       ├── results/             # 24 файла *.json + summary.json + extra_checks.json
│       ├── test_data/           # 9 файлов *.npz
│       ├── logs/                # очищенные логи (без 0-байтовых и дубля summary.log)
│       └── docs/                # REPORT.md, SHA256SUMS_LAYER.txt
├── archive/
│   ├── README_RU.md
│   ├── MANIFEST.tsv
│   ├── STAGES.tsv
│   ├── REPORT_INDEX.md
│   ├── PACKAGING_VALIDATION.json
│   ├── additional_documents/
│   ├── external_fixture_reference/
│   └── stages/                  # 01_Core_v0.1.0 .. 20_SVYAZ_Text_Evaluation
└── PROJECT_KNOWLEDGE_BASE/      # Настоящая база знаний
```
