"""Verify completed runs and generate a reproducible report from actual JSON."""
import collections,json,statistics as st
from pathlib import Path
D=Path(__file__).resolve().parent
names={'old':'BPCN v0.3','bank':'Bank topology, original cell','fixed':'Banks, fixed role + learned write','switch':'Banks, learned role + learned write, development','switch_static':'Banks, learned role + learned write, fixed topology','gru':'GRU','rnn':'RNN'}
lengths=('24','48','96')
lines=['# BPCN-Dev v0.4: банки, рабочее состояние и память','',
'## Протокол', '',
'Новая архитектура расширяет v0.3: семь банков (1:2:4:4:2:2:1), средняя исходящая степень 16 после обучения, глобальная квота 70/30 (локальные/межбанковые). Разрешённые маршруты задаются ROUTES в коде; вход и выход остаются общими. Роли банков, кроме различающихся начальных коэффициентов памяти, не обучались на специализированных метках. Их названия не доказывают функциональную специализацию. BPCN v0.3 имеет четыре равные группы, иную инициализацию рекуррентной матрицы; контраст old/bank включает и это отличие. Все новые варианты банков имеют одинаковую инициализацию входов, выхода и, при одинаковой начальной плотности, топологии для данного seed.', '',
'Рабочий кандидат z=0.25 h+0.75 tanh(Ux+b+Wh+0.5m); g=sigmoid(A_g x+b_g+a_g*h+c_g*m); m\'= (1-g)m+g z; r=sigmoid(A_r x+b_r+a_r*h+c_r*m); h\'=r z+(1-r)m\'. Умножения a*h и c*m поэлементные. При фиксированной роли r=0.2 для памяти, 0.85 для остальных. Начальный g=0.10 для памяти и 0.18 для остальных. В switch эти же r являются инициализацией смещения, не ограничением. В bank и old используются исходные уравнения v0.3. Маска рекуррентных связей изменяется между эпохами, а не между шагами входной последовательности.', '',
'В основном эксперименте: 256 нейронов, 3 seed, 7 вариантов, 3 задачи. Во втором: 512 нейронов, 2 seed, совместная задача. Обучение 20 эпох, 1024 примера длиной 24, batch128, Adam 0.003, clipping 1.0. Для каждого размера одинаковые новые данные (train seed 41001, test 51000+длина, 768 примеров на длину), без дообучения на 48/96. Recall: 4 пары ключ-значение, запрос в конце (4 класса). Sum: сумма 6 отмеченных +1/-1 (7 классов). Joint: обе независимые задачи одновременно, общий вход 13 каналов, 11 выходных логитов, две функции cross-entropy усредняются. Joint accuracy означает обе части правильны. Уровни случайного угадывания 25%, 1/7, 1/28 соответственно.', '',
'RNN и GRU подобраны по близкому числу активных параметров полной switch, не по физическому времени. Fixed содержит меньше параметров, поэтому эффект переключения не полностью изолирован от ёмкости. Старый и bank также имеют меньше параметров. Все маски хранятся плотными матрицами. CPU time измеряется process_time, 1 поток на процесс, вывод batch128 на длине 24. Случайная вариативность описывается выборочным SD, статистическая значимость не установлена. Версии среды записаны в JSON.', '',
'## Результаты']
allrows=[]
for fn in ('results_256.json','results_512.json'):
    p=D/fn
    if not p.exists():continue
    doc=json.loads(p.read_text());rows=doc['results'];allrows+=rows
    n=doc['config']['n'];print(fn,len(rows),doc['expected']);assert len({(r['task'],r['mode'],r['seed']) for r in rows})==len(rows)
    group=collections.defaultdict(list)
    for r in rows:
        group[(r['task'],r['mode'])].append(r)
        if r['edges'] is not None:
            assert r['edges']==n*r['k'];assert r['local']==round(.7*r['edges']);assert r['initial']+r['born']-r['removed']==r['edges']
            if r['bank_matrix'] is not None:
                assert sum(map(sum,r['bank_matrix']))==r['edges'];assert sum(r['bank_matrix'][i][i] for i in range(7))==r['local']
        assert all(0<=v['accuracy']<=1 for v in r['metrics'].values())
    lines += ['',f'### N={n}, {len(rows)}/{doc["expected"]} завершённых прогонов','', '| Задача | Вариант | Seed | N факт. | Активные / выделенные параметры | 24 (% ± SD) | 48 (% ± SD) | 96 (% ± SD) | CPU обучение, с | CPU вывод, мс |','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (t,m),rs in sorted(group.items()):
        def acc(l):
            vals=[r['metrics'][l]['accuracy']*100 for r in rs];return f'{st.mean(vals):.2f} ± {st.stdev(vals):.2f}' if len(vals)>1 else f'{vals[0]:.2f}'
        z=rs[0];lines.append(f'| {t} | {names[m]} | {len(rs)} | {z["width"]} | {z["active"]} / {z["allocated"]} | '+ ' | '.join(acc(l) for l in lengths)+f' | {st.mean(r["cpu_s"] for r in rs):.3f} | {st.mean(r["inference_ms"] for r in rs):.3f} |')
    lines+=['','Совместная задача: отдельные показатели памяти и вычислений на каждой длине (средние).','','| Вариант | Память 24/48/96 (%) | Сумма 24/48/96 (%) |','|---|---|---|']
    for (t,m),rs in sorted(group.items()):
        if t!='joint':continue
        fmt=lambda k:'/'.join(f'{100*st.mean(r["metrics"][l][k] for r in rs):.2f}' for l in lengths)
        lines.append(f'| {names[m]} | {fmt("recall")} | {fmt("sum")} |')
    if n==512:
        lines+=['','### Диагностика смены ролей и выключения банков','', 'Доля смены роли — доля пар (пример, нейрон), для которых r пересекал 0.5 в пределах одной последовательности; оценено на первых 128 тестовых примерах длины 24. Lesion: обнуление h и m выбранного банка на каждом шаге, без дообучения. Это измерение чувствительности, а не доказательство изолированной функции банка.','', '| Вариант | Банк | Средний r | Средний g | Доля смены роли (%) | Падение точности памяти (п.п.) | Падение точности суммы (п.п.) |','|---|---|---:|---:|---:|---:|---:|']
        for (t,m),rs in sorted(group.items()):
            if t!='joint' or not all(r.get('lesions') for r in rs):continue
            for name in rs[0]['trace']:
                lines.append(f'| {names[m]} | {name} | {st.mean(r["trace"][name]["work_mean"] for r in rs):.4f} | {st.mean(r["trace"][name]["write_mean"] for r in rs):.4f} | {100*st.mean(r["switch_fraction"][name] for r in rs):.3f} | {100*st.mean(r["metrics"]["24"]["recall"]-r["lesions"][name]["recall"] for r in rs):.2f} | {100*st.mean(r["metrics"]["24"]["sum"]-r["lesions"][name]["sum"] for r in rs):.2f} |')
lines+=['','## Ограничения','', 'Все задачи синтетические. В каждом примере h/m сбрасываются, поэтому речь о памяти внутри последовательности, не о долговременной базе знаний между независимыми запросами. Режимы непрерывно смешиваются, нет дискретного физического переключателя, двойного набора рекуррентных весов, настоящей химической кинетики, асинхронного вычисления или полной оптимизации целых путей. Нейроны не отключаются физически при низком r. Плотные маски не ускоряют операции. Уравнения модели вдохновлены биологией, но не являются моделью человеческой клетки. Выбор архитектуры и гиперпараметров не оптимизировался по независимому validation. Не доказано превосходство при равных CPU/FLOP/энергозатратах и масштабируемость на миллиарды нейронов.','', '## Воспроизведение','', 'Зависимости: Python, NumPy, PyTorch CPU, scikit-learn. Из папки проекта:', '', '```bash','OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python banks_primary.py --n 256 --k 16 --epochs 20 --train-n 1024 --workers 4 --out results_256.json','OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python banks.py --n 512 --k 16 --tasks joint --modes old bank fixed switch switch_static gru --seeds 11 22 --epochs 20 --train-n 1024 --workers 4 --out results_512.json','python summarize.py','```','', 'banks_primary.py — фактически использованный код 256; banks.py добавляет только диагностику для 512. Результаты каждого прогона, история loss и связности, матрицы межбанковых связей и времена находятся в JSON, журналы в .log.', '', f'Проверено {len(allrows)} записей: уникальность конфигураций, итоговые квоты, баланс роста/удаления, матрицы банков, диапазоны точности — PASS.']
(D/'REPORT.md').write_text('\n'.join(lines)+'\n')
