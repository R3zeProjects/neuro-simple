# BPCN-ISB v0.1

Полная архитектура BPCN-ACC-Operator v0.7 как компактный внешний блок состояния. Исходники v0.7 скопированы без изменений; `isb.py` содержит перенос вычислительного цикла с явным состоянием h, m, A, started. В `Model` четыре причинных Transformer-слоя, локальные окна длиной 8, опциональные блоки после выбранных слоёв. Все десять банков сохранены в каждом BPCN-блоке; топология фиксированная, как в ACC-Operator v0.7. Не реализован универсальный семантический адаптер для текста.

## Воспроизведение

Python 3, torch, numpy, scikit-learn. Запуск из этого каталога:

```sh
python -m pip install torch numpy scikit-learn
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -c 'from run import verify; verify()'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python run.py --skip-verify --epochs 12 --train-n 768 --workers 4 --out results_new.json
python summarize.py
```

`verification.json` — результаты проверки порта, градиентов, квот, состава банков, передачи состояния. `results.json` — результаты обучения, по каждому seed и тесту. `run.log` — журнал. `REPORT.md` — сравнительный отчёт. Приводятся результаты CPU, а не GPU; реальная разреженная реализация не используется. Код исследовательский, не production-библиотека. Обученные веса в архив не входят.

Дополнительная серия: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python extended.py --skip-verify --epochs 20 --train-n 1024 --workers 3 --out results_extended_new.json`. Исходные результаты: `results_extended.json`, `extended.log`.
