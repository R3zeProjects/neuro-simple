# Универсальные паспорта ключевых компонентов

```yaml
object_id: COMP-LAYER-MODEL
name: LayerPlacementModel (layer_trial.Model)
object_type: component
current_path: layer_trial.py#L45-L72
proposed_path: experiments/layer_placement_v01/src/layer_trial.py
primary_owner: SYS-LAYER-LAB
purpose: Двухслойный Transformer (d=64, 4 головы, FFN=1024) с подключаемым замороженным MergeCore (512 клеток).
inputs: tokens (B, T) байты, state (опционально)
outputs: logits (B, T, 256), recall_logits (B, 8), next_state
dependencies: [Branch, MergeCore, NativeMerge, torch.nn]
constraints: T кратно W=16; веса ядра заморожены; FFN уменьшается до 512 в режимах external_matched/inside_early/inside_late.
confidence_status: CONFIRMED
```

```yaml
object_id: COMP-STRUCT-BRANCH
name: StructuredBranch (structured_trial.StructuredBranch)
object_type: component
current_path: structured_trial.py#L17-L34
proposed_path: experiments/layer_placement_v01/src/structured_trial.py
primary_owner: SYS-LAYER-LAB
purpose: Подключение замороженного AddressCore (6656 B state) с ограниченным (+/-0.25) residual на немаскированные поля.
inputs: z (B, T, 64), raw_x (B, T, 24), state
outputs: d (B, T, 64), next_state, (h, r)
constraints: Маскируются событийные/ключевые/операционные каналы [8,9,11,12,18..23].
confidence_status: CONFIRMED
```

```yaml
object_id: COMP-SVYAZ-FACADE
name: SVYAZ
object_type: component
current_path: SVYAZ_v04/svyaz4/system.py#L18-L59
proposed_path: core/svyaz_v04/svyaz4/system.py
primary_owner: SYS-SVYAZ-V04
purpose: Единый высокоуровневый API для хранения фактов, поиска свидетельств и ограниченного 4-символьного QA.
invariants: Чтение и evidence search не изменяют FactStore; answer_code воздерживается при несовпадении с прочитанным фактом.
confidence_status: CONFIRMED
```
