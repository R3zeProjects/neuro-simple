# Терминология и статусы достоверности

## Статусы достоверности
- `CONFIRMED` — подтверждено прямым чтением файла, хешем SHA-256 или AST/CSV-разбором.
- `INFERRED` — обоснованно выведено из структуры и сопоставления артефактов.
- `HYPOTHESIS` — требует экспериментальной проверки (например, запуск на Linux).
- `UNKNOWN` — недостаточно информации.
- `CONFLICT` — обнаружено противоречие между артефактами.
- `RECOMMENDATION` — предлагаемое улучшение.
- `NOT_APPLICABLE` — неприменимо.
- `NOT_EXECUTED` — тест не запускался в текущей сессии.

## Ключевые термины проекта
- **BPCN (Biological/Bio-inspired Predictive/Plasticity Core Network)** — исходное рекуррентное 512-нейронное ядро с 10 банками и разреженной топологией (8192 базовых связей).
- **ACC / ISB / LSU / FPN** — подсистемы памяти и событийного управления ядра BPCN (`AddressCore`, `MergeCore`, `Fast/Long` состояния).
- **СВЯЗЬ (SVYAZ) v0.4** — интегрированная система: унаследованное ядро + `FactStore` (SQLite) + `TextRouter` (BiGRU + 76 грамматических форм) + `Session/Policy` + `EvidenceIndex` (BM25) + `FactFusion`/`ContextAdapter` + `QuestionTransformer`.
- **SVYAZ Layer Placement Lab v0.1** — активная исследовательская ветка в корне репозитория, сравнивающая 5 вариантов размещения рекуррентного ядра (`local`, `external`, `external_matched`, `inside_early`, `inside_late`) на текстовых (Lee) и структурированных задачах.
