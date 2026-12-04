# Реестр исключений

| ID | Нарушаемое правило | Объект | Категория | Обоснование | Устранимо |
|---|---|---|---|---|---|
| EXC-001 | Запрет дублирования файлов | `stages/* (40 групп дубликатов)` | historical | Намеренно сохранённые независимые снимки 21 этапа (README_RU.md) | False |
| EXC-002 | Отсутствие 12 семейств биофизических клеток | `SVYAZ_v04/ARCHITECTURE.md` | intentional_architectural | Упрощение для инженерной интеграции с Transformer (ARCHITECTURE.md п.2) | False |
| EXC-003 | Невключение сырых тестовых данных в репозиторий | `lee.cor, lee_background.cor` | legal_licensing | Лицензионные ограничения; заменено на restore_lee.py и SHA-256 | False |
| EXC-004 | Файлы без расширения | `exit_256, exit_512, exit_aux, exit_extended, exit_run` | historical | Артефакты кодов возврата ранних shell-скриптов | True |
| EXC-005 | Наличие бинарных артефактов .so в репозитории исходников | `SVYAZ_v04/*.so (6 файлов) + stages/*.so (14 файлов)` | platform_specific | Предсобранные библиотеки для Linux x86-64 CPU | True |
