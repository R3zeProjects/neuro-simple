# SVYAZ / BPCN-SVYAZ v0.1 Extended

Первый экспериментальный объединенный прототип, созданный в отдельной директории. Исходные BPCN версии не изменены. См. REPORT.md для результатов, ограничений и математических моделей.

## Сборка и запуск

Linux x86-64 с AVX2/FMA, g++ с C++23, Python 3, PyTorch CPU, NumPy, scikit-learn. Для теста текста дополнительно нужен оригинальный корпус Lee (например, из gensim/test/test_data); он не включен в архив.

```sh
./build.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python smoke.py
python experiment.py --seed 11
python experiment.py --seed 22
python timing.py
python tests_extended.py
CORPUS_DIR=/path/to/gensim/test/test_data python hosts.py
python make_report.py
```

Скрипты сохраняют сырые JSON и checkpoint. Для повторного получения таблиц достаточно `python make_report.py` после всех испытаний. Результаты экспериментов включены. Время может зависеть от CPU, загрузки и версии библиотек. Для честных замеров запускайте timing.py отдельно после окончания остальных процессов.

## API исследовательского ядра

`svyaz.merge_from(core, heterogeneous=True, fixed_route=-1.)` преобразует переданный 512-нейронный `FullISB` в MergeCore, сохраняя исходные веса и добавляя router и rate_logits. Это локальное преобразование объекта, поэтому передавайте копию модели, если нужно сохранить оригинальный объект. `fixed_route=-1` — обучаемый выбор, 0 — только долговременное чтение, 1 — только оперативное. Обе матрицы продолжают обновляться. `core(x, state=None)` возвращает скрытую траекторию, исходные головы, MergeState(h,m,fast,long,started), auxiliary loss. Состояние хранится вызывающей стороной; нельзя переносить его из старого формата State без явной миграции. Сохранение и передача состояния допускают фрагменты последовательности; причинный host обязан самостоятельно сохранять свой контекст/позиции. `cp_chunk` включает дифференцируемый checkpointing (без обрезки BPTT). `native_merge.MergePlan(core,5,1,16)` — CPU skip/poly16 план; `NativeMerge` использует его для inference под `torch.no_grad()`. После изменения весов, параметров маршрутизации, маски или политики необходим новый план. Нативный план не поддерживает backward; используйте MergeCore. Перед запуском нативного пути проверяется состояние плана и конечность входа. Без аудита для production не использовать.

## Файлы

- svyaz.py — двуконтурная дифференцируемая модель, реестр банков и их параметры.
- native_merge.cpp / native_merge.py — нативный C++23 backend и binding.
- build_merge.py — воспроизводимое получение C++ merge из исходного ядра v0.4.
- vendor/ — локальные копии зависимостей прошлых версий; изменения только путей и выбор базового backend v0.4.
- checkpoints/ — оригинальные входные и новые обученные checkpoint.
- experiment.py, smoke.py, timing.py, hosts.py, tests_extended.py — проверка и эксперимент.
- REPORT.md, results_*.json, timing.json, hosts.json, verification.json, extended_checks.json — результаты.

Статус: экспериментальный прототип, не production, не полноценная биофизическая модель нейрона. Полный нативный backward, Compact, новые независимые типы нейронных ячеек, строгое E/I, CUDA не реализованы в этой ветке.
