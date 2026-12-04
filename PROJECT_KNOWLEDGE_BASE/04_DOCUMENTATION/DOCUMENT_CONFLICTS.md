# Противоречия и расхождения в документации

1. **CONFLICT-DOC-01 (Двойное назначение корня репозитория):**
   - `README.md` описывает корень как `SVYAZ Layer Placement Lab v0.1`.
   - `README_RU.md` описывает корень как `BPCN / СВЯЗЬ — архив исследований (FULL)`.
   - **Доказательство:** оба файла лежат в `<root>` и описывают разные подпроекты, смешанные в одном корневом каталоге.
2. **CONFLICT-DOC-02 (Дублирование SVYAZ_v04):**
   - `README.md` утверждает: *"The SVYAZ_v04 directory is the original source dependency, with CPU shared libraries compiled for this run."*
   - Фактически `SVYAZ_v04/` дублирует 159 файлов из `stages/21_SVYAZ_v0.4/SVYAZ_v04/` (25.4 МБ).
3. **CONFLICT-DOC-03 (Ограничения биофизической модели):**
   - `BPCN_MASTER_PROMPT_RU_v1.1.md` задаёт требования к 12 семействам биофизических клеток.
   - `SVYAZ_v04/ARCHITECTURE.md` (п. 2) явно фиксирует отступление: *"12 полностью самостоятельных семейств биофизических ячеек не реализованы"*.
4. **CONFLICT-DOC-04 (Сводный отчёт vs raw JSON):**
   - `REPORT.md` генерируется автоматически из `summary.json`, но не содержит информации о 2 пустых лог-файлах (`logs/master2.log`, `logs/train_master.log`) и дубликате `logs/summary.log`.
