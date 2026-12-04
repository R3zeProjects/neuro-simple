import json,statistics,math
from pathlib import Path
ROOT=Path(__file__).parent
NAMES={'gru':'GRU','v04':'BPCN v0.4','banks':'10 банков','cls':'Адресуемая память','gated':'Память + защита записи','predict':'Память + защита + прогноз','develop':'Предыдущая + перестройка связей'}
M=statistics.mean

def summarize(path):
    d=json.loads(path.read_text());rows=d['results'];cfg=d['config'];by={}
    assert len({(r['task'],r['n'],r['mode'],r['seed']) for r in rows})==len(rows)
    for r in rows:
        assert all(math.isfinite(v) for v in r['loss_history']);assert all(0<=a[k]<=1 for a in r['metrics'].values() for k in a if k!='loss')
        if r['edges'] is not None:
            assert r['edges']==r['n']*16 and r['near']==round(.7*r['edges']);assert r['initial']+r['born']-r['removed']==r['edges']
        by.setdefault(r['mode'],[]).append(r)
    print(f'\n{path.name}: {len(rows)}/{d["expected"]}')
    text=[f'## {cfg["n"]} нейронов, {cfg["tasks"][0]}, {len(rows)}/{d["expected"]} прогонов',f'Эпохи: {cfg["epochs"]}; обучающих примеров: {cfg["train_n"]}; seeds: {cfg["seeds"]}.','', '| Конфигурация | Прогонов | N факт. | Активных параметров | Состояний (float) | 24 (%) | 48 (%) | 96 (%) | CPU обучение (с) | CPU вывод (мс) |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in NAMES:
        if k not in by:continue
        v=by[k];numbers=[100*M(a['metrics'][str(t)]['accuracy'] for a in v) for t in (24,48,96)]
        sd=[100*statistics.stdev(a['metrics'][str(t)]['accuracy'] for a in v) if len(v)>1 else 0 for t in (24,48,96)]
        text.append('| '+ ' | '.join([NAMES[k],str(len(v)),str(v[0]['width']),str(v[0]['active']),str(v[0]['state_floats'])]+[f'{a:.2f} ± {b:.2f}' for a,b in zip(numbers,sd)]+[f'{M(a["cpu_s"] for a in v):.2f}',f'{M(a["inference_ms"] for a in v):.2f}'])+' |')
        print(k,len(v), ' '.join(f'{x:.2f}' for x in numbers),f'cpu={M(a["cpu_s"] for a in v):.2f}',f'params={v[0]["active"]}')
    text+=['','Отдельные задачи, 24 / 48 / 96 шагов (%):','','| Конфигурация | Память | Сумма | Правила |','|---|---|---|---|']
    for k in NAMES:
        if k not in by:continue
        v=by[k];vals=[]
        for metric in ('recall','sum','rule'):
            vals.append('/'.join(f'{100*M(a["metrics"][str(t)][metric] for a in v):.2f}' for t in (24,48,96)) if metric in v[0]['metrics']['24'] else '—')
        text.append('| '+' | '.join([NAMES[k]]+vals)+' |')
        print(k,*vals)
    text+=['','Отключение гиппокампального банка на 96 шагах (без дообучения):','','| Конфигурация | Память до (%) | Память после (%) | Сумма до (%) | Сумма после (%) |','|---|---:|---:|---:|---:|']
    for k,v in by.items():
        if v[0]['hippocampus_lesion_96'] is None:continue
        vals=[100*M(a['metrics']['96'][m] for a in v) for m in ('recall','sum')];ls=[100*M(a['hippocampus_lesion_96'][m] for a in v) for m in ('recall','sum')];text.append(f'| {NAMES[k]} | {vals[0]:.2f} | {ls[0]:.2f} | {vals[1]:.2f} | {ls[1]:.2f} |');print('lesion',k,vals,ls)
    return '\n'.join(text),len(rows),d['expected']
if __name__=='__main__':
    hdr='''# BPCN-Dev v0.5 — экспериментальный отчёт

## Методика и ограничения

Повторно использованы оригинальные Banks, DegreeCell и генераторы данных v0.4. Десять банков с пропорциями 6:6:4:2:2:3:2:2:4:1; локальные и дальние связи 70/30 в сумме, 16 исходящих связей на нейрон в среднем. Допустимые межбанковые направления заданы в ROUTES. Шесть корковых слоёв задают предпочтения при первоначальной выборке связей, но не строгую корковую микросхему. Все банки получают общий вход и считываются общим выходным слоем. Названия банков не гарантируют их специализацию. Возбуждающие/тормозные типы и индивидуальные задержки не моделируются.

Архитектуры: gru — ширина по близкому числу активных параметров predict; v04 — исходные 7 банков с фиксированной топологией и обучаемыми коэффициентами; banks — 10 банков с той же двухсостоянийной динамикой; cls — дополнительная быстро изменяемая матрица ассоциаций; gated — эта матрица с сильным априорным сигналом записи из канала 8 (доступен также всем базовым моделям), плюс обучаемое влияние предыдущего состояния банка базальных ганглиев; predict — добавлен прогноз текущего входа из предыдущего мозжечкового состояния, коррекция через ошибку, дополнительная потеря 0.05*MSE; develop — то же с ростом и прунингом. Нет консолидации, повторного проигрывания или долговременного хранения между запросами. Это не полная CLS/PBWM, а отдельные абстрактные механизмы. Матрица памяти A хранится в состоянии каждого примера: k=normalize(Wk*x), v=tanh(Wv*x), read=k^T A, A'=0.995*A+g*k*(v-read)^T. Размер dk*dv; число float указано дополнительно к h,m. Сигнал записи в gated — инженерная подсказка, а не самообученная идентификация важности. Выборки и метки одинаковы для всех моделей внутри серии, но бюджеты реального времени и число переменных состояния не равны. Модель использует плотные маски; не является биофизическим симулятором.

Задача joint: 4 пары ключ-значение (4 класса) и сумма 6 отмеченных +/-1 (7 классов), независимые сигналы подаются одновременно. Triple добавляет цепочку из 4 отмеченных операций над числом по модулю 5: (v+1), 2v, (1-v); выбор 3 операций, остальные отвлекающие. Ответ вычисляется только по отмеченным операциям, 5 классов. Тестовые длины 24/48/96, обучение только на 24, 768 примеров на длину, train seed 41001, test seed 51000+length. Итоговая точность требует всех правильных ответов одновременно; случайное угадывание joint 1/28, triple 1/140. Adam 0.003, batch 128, clipping 1.0, один поток на процесс; CPU process_time, вывод batch128. Разброс — выборочное SD по seeds, значимость не установлена. Гиперпараметры не подбирались по независимой validation. Результаты приводятся только по завершённым прогонам.

'''
    texts=[];done=expected=0
    for f in ('results_joint.json','results_triple.json','results_512.json'):
        if (ROOT/f).exists():
            a,b,c=summarize(ROOT/f);texts.append(a);done+=b;expected+=c
    hdr+=f'Всего завершено {done}/{expected} прогонов в представленных сериях без учета дополнительного CPU-сравнения. Проверены уникальность записей, диапазоны, конечность loss, баланс формирования и удаления связей.\n\n'
    if (ROOT/'results_matched_cpu.json').exists():
        a=json.loads((ROOT/'results_matched_cpu.json').read_text())['results'];b=[r for r in json.loads((ROOT/'results_joint.json').read_text())['results'] if r['mode']=='develop'];assert len({r['seed'] for r in a})==len(a)
        assert all(r['cpu_s']>=r['cpu_budget'] and r['cpu_s']-r['cpu_budget']<1 for r in a)
        t=['## Контроль при сопоставимом CPU-бюджете обучения',f'{len(a)} дополнительных прогонов GRU. Для каждого seed лимит равен измеренному CPU process_time соответствующего develop; одинаковые данные и ширина GRU, допускается больше обновлений. Число обновлений зависит от скорости исполнения, результат не побитово воспроизводим при другом времени выполнения. Не уравнены задержка вывода, число переменных состояния, выделенная память и энергия.','','| Метрика | GRU | BPCN develop |','|---|---:|---:|']
        t.append(f'| CPU обучения, с | {M(r["cpu_s"] for r in a):.3f} | {M(r["cpu_s"] for r in b):.3f} |')
        t.append(f'| Среднее число шагов оптимизатора | {M(r["steps"] for r in a):.1f} | 160 |')
        for metric in ('accuracy','recall','sum'):
            for length in ('24','48','96'):
                t.append(f'| {metric}, {length} шагов (%) | {100*M(r["metrics"][length][metric] for r in a):.2f} | {100*M(r["metrics"][length][metric] for r in b):.2f} |')
        texts.append('\n'.join(t))
    tail='''

## Проверка масштабирования

`scale_probe.py`: 1024 нейрона, 2 шага оптимизатора, 8192 -> 24576 -> 16384 связи, конечные градиенты и корректные квоты. Это техническая проверка, не полноформатный эксперимент качества.

## Воспроизведение

Python, NumPy, PyTorch CPU, scikit-learn. Команды из каталога:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python brain.py --n 256 --tasks joint --seeds 11 22 33 --epochs 20 --train-n 1024 --workers 4 --out results_joint.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python brain.py --n 256 --tasks triple --modes gru v04 banks gated predict develop --seeds 11 22 --epochs 20 --train-n 1024 --workers 4 --out results_triple.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python brain.py --n 512 --tasks joint --modes gru v04 gated predict develop --seeds 11 22 --epochs 16 --train-n 768 --workers 4 --out results_512.json
python scale_probe.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python matched_cpu.py
python summarize.py
```
'''
    (ROOT/'REPORT.md').write_text(hdr+'\n\n'.join(texts)+tail)
