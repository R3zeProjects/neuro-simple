# BPCN-СВЯЗЬ v0.3 — Dynamic Fact Memory / Neural Semantic Addressing

Исследовательская ветка от v0.2 Compact Fused. Сохраняет ядро 512 нейронов, 10 банков, 8192 базовых рекуррентных связей, все унаследованные веса и прежний протокол B,T,24. Добавлены независимый ограниченный банк фактов, обучаемая адресация числовых представлений, экспериментальный текстовый маршрутизатор и нативный путь расчета только последнего выхода. Никакой автоматической интеграции с произвольной LLM, полноценного нативного backward или CUDA нет. Все результаты и ограничения приведены в REPORT.md.

## Сборка

Linux x86-64 с AVX2/FMA, g++ (C++23), Python 3.10+, PyTorch CPU, numpy, scikit-learn, numba. В архиве сохранены проверенные MLP checkpoints seeds 11,22 и обученные адресаторы. Бинарные библиотеки пересобираются локально.

```sh
./build.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python verify_compact.py
python legacy_bench.py
python final_text_guard.py
python final_verify.py
```

## API

`FactStore(capacity=64, semantic=False)` — точная память, максимум 65536 слотов, ключ 1..64 байт, значение 0..128 байт. Принимает bytes/str (UTF-8). `put(key, value)` возвращает OK=1, FULL=-1, INVALID=-2. `get(key)` возвращает `(status, bytes|None)`; MISS=0. Повторный ключ перезаписывается, переполнение не уничтожает старые факты. `clear()` сбрасывает банк. `close()` освобождает его. Сохранение на диск и удаление отдельных слотов не реализованы. Один экземпляр — один поток/контекст; синхронизация вызывающей стороны обязательна.

```python
from fact_memory import FactStore, OK, MISS
with FactStore(64, semantic=False) as store:
    assert store.put('Orion|color', 'blue') == OK
    assert store.get('Orion|color') == (OK, b'blue')
    assert store.get('missing') == (MISS, None)
    store.put('Orion|color', 'green')
```

`FactStore(..., semantic=True)` добавляет нормированные векторные адреса FP32 размерности 32. `KeyEncoder` (64->32, 2048 параметров) обучен на конкретном синтетическом распределении, не является универсальной текстовой embedding model. На новых реальных данных нужен свой обученный энкодер и калибровка. В `semantic(feature, threshold, margin)` передается уже закодированный вектор, выход `(status, payload, score)`. AMBIGUOUS=-3. Использованные пороги в `facts_results.json` и `semantic_extended.json` (консервативный режим threshold=0.75, margin=0 для обоих seed). Не переносить пороги без проверки. Точное чтение не зависит от векторных коллизий. Перед записью/чтением адресов не использовать целевые значения в составе запроса.

```python
import torch
from hybrid import HybridSVYAZ, FactEvent
from experiment import make_case
m = HybridSVYAZ(seed=11, capacity=64, semantic=False)
x, _ = make_case(1, 10001, 96)
p, facts, aux = m.forward(x, [FactEvent(0,'write','object|status','ready'),
                              FactEvent(95,'read','object|status')])
# p.shape == (1,1,16); facts contains timestamped operation results.
# Full per-step output: m.forward(x, events, last_only=False).
m.reset(); m.close()
```

Новый банк получает явно заданные события и возвращает payload отдельно от нейросетевых логитов. На данный момент его содержимое НЕ меняет h/m основной BPCN автоматически. Вызывающая сторона может подать извлеченный текст в свой host. Потоковый адаптер поддерживает B=1; для независимых примеров создаются отдельные экземпляры. Внутреннее состояние core переносится между вызовами. Для MLP проверены разбиение 128 и целый проход длиной 4096. Для CNN/Transformer при новом механизме не проверены сквозная интеграция, сохранение контекста host при произвольной нарезке и языковая генерация.

`m.text_session('text_router_v2_11.pt')` использует тот же банк фактов. `propose(text)` возвращает нейросетевое предложение (тип, entity, relation, value, score); `supported(text)` дополнительно сверяет синтаксис с 173 заданными формами. `commit(entity, relation, value)` — явная подтвержденная запись. `process(text)` по умолчанию не записывает данные автоматически. `process(text, allow_supported_write=True)` — экспериментальный opt-in только для совпавшего нейронного и грамматического разбора. Не включать на непроверенном естественном языке: тесты не доказывают отсутствие ложных записей в произвольной речи. `verified_parse` — диагностический детерминированный контроль, НЕ используется как разрешение записи: на новых отрицательных фразах выявлены ошибки. Английская контролируемая грамматика, до 32 токенов; неизвестные слова копируются, но не распознаются по смыслу. Русские/Unicode payload доступны точному API, автоматический русский разбор не обучен.

## Воспроизведение

```sh
python fact_bench.py            # первоначальное сравнение и обучение key encoder
python verify_compact.py       # разделение массивов и повторная точная проверка
python semantic_extended.py    # независимые 1024 векторных ключа и консервативная калибровка
python text_router.py          # первоначальные 18/9 шаблонов, слабый OOD
python text_router_v2.py       # 136 обучающих шаблонов, 37 новых комбинаций
python final_text_guard.py     # 173 разрешенных форм, независимые тестовые фразы
python legacy_bench.py         # регрессии и потоковая композиция
python legacy_bench.py bench   # full vs last-only, серия до fair_speed
python fair_speed.py           # одинаковый last-only выход для трех моделей
python final_verify.py         # 4096/65536 ключей, тест общей памяти и диагноз grammar-only
```

Сохранены raw JSON, лог-файлы (без PID), веса и отчет v0.2. Первоначальный `facts_results.json` содержит размеры до разделения массивов; новый `compact_facts.json` и `facts_final_speed.json` — после. Первоначальные текстовые эксперименты не используются для оценки финального guard. Часть ранних унаследованных скриптов для обучения v0.2 оставлена как исходный материал; для них могут понадобиться дополнительные checkpoints из исходного архива v0.2. Пиковая RSS, VRAM, энергоэффективность, длительная надежность, конкурентный доступ и продуктивная эксплуатация не измерялись.
