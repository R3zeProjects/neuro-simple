# Паспорта систем проекта

```yaml
object_id: SYS-SVYAZ-V04
name: SVYAZ v0.4 Platform
object_type: system
current_path: SVYAZ_v04/
proposed_path: core/svyaz_v04/
primary_owner: SVYAZ_v04/ARCHITECTURE.md
purpose: Интегрированная нейро-символическая система с внешним FactStore, TextRouter, EvidenceIndex и замороженным рекуррентным ядром BPCN.
lifecycle: active
criticality: high
confidence_status: CONFIRMED
```

```yaml
object_id: SYS-LAYER-LAB
name: SVYAZ Layer Placement Lab v0.1
object_type: system
current_path: "<root>, test_data/, logs/"
proposed_path: experiments/layer_placement_v01/
primary_owner: README.md
purpose: Исследование оптимального места интеграции 512 рекуррентных клеток BPCN в двухслойный Transformer (external vs inside_early vs inside_late).
lifecycle: active
criticality: high
confidence_status: CONFIRMED
```

```yaml
object_id: SYS-ARCHIVE
name: BPCN Historical Stages Archive (01..21)
object_type: system
current_path: stages/
proposed_path: archive/stages/ (или удаление дубликата этапа 21 при сохранении контрольных сумм)
primary_owner: README_RU.md
purpose: Хранение 21 неизменяемого исторического снимка эволюции BPCN и СВЯЗЬ.
lifecycle: archived
criticality: medium
confidence_status: CONFIRMED
```
