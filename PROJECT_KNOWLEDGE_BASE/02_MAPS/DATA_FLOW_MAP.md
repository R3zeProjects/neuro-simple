# Карта потоков данных

```mermaid
flowchart LR
    LEE["Lee Corpus (CORPUS_DIR)"] -->|read bytes| LT["layer_trial.py"]
    GEN["Synthetics (brain.get_data / stress_data)"] -->|T24..T1024| ST["structured_trial.py"]
    LT -->|saves| PT_T["local/external/inside_*.pt + *.json"]
    ST -->|saves| PT_S["struct_*.pt + struct_*.json"]
    EC["extra_checks.py"] -->|exports| NPZ["test_data/*.npz"]
    EC -->|writes| ECJ["extra_checks.json"]
    PT_T & PT_S & ECJ -->|aggregated by| MR["make_report.py"]
    MR -->|outputs| OUT["summary.json + REPORT.md"]
```
