"""Generate Russian markdown tables from completed run files; no synthetic metrics."""
import collections,json,statistics as st
from pathlib import Path
P=Path(__file__).resolve().parent
NAMES={'dense':'RNN плотная','dense_budget':'RNN бюджет','develop':'RNN развитие','state_static':'Два состояния, фикс.','state_develop':'BPCN-Dev','gru_budget':'GRU бюджет','gru_full':'GRU полного размера'}
ORDER=list(NAMES)

def avg(g,f):return st.mean(f(r) for r in g)
def acc(g,l):return avg(g,lambda r:100*r['metrics'][l]['accuracy'])
def sd(g,l):return st.stdev([100*r['metrics'][l]['accuracy'] for r in g]) if len(g)>1 else float('nan')
def tab(rs):
    groups=collections.defaultdict(list)
    for r in rs:groups[(r['n'],r['task'],r['variant'])].append(r)
    lines=[]
    for n,task in sorted({(k[0],k[1]) for k in groups}):
        lines+=['',f'### N={n}, {task}', '', '| Архитектура | Факт. N | Seed | Активные параметры | Выделенные параметры | 24, % | 48, % | 96, % | CPU обучение, с | CPU вывод batch128, мс |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for v in ORDER:
            g=groups.get((n,task,v),[])
            if not g:continue
            r=g[0];metrics=[f'{acc(g,l):.2f} ± {sd(g,l):.2f}' if len(g)>1 else f'{acc(g,l):.2f}' for l in ('24','48','96')]
            lines.append(f"| {NAMES[v]} | {r['width']} | {len(g)} | {r['active_parameters']} | {r['allocated_parameters']} | {' | '.join(metrics)} | {avg(g,lambda r:r['train_cpu_seconds']):.3f} | {avg(g,lambda r:r['inference_cpu_ms']):.3f} |")
    return lines

def main():
    lines=['# BPCN-Dev — масштабирование и более сложные задачи','', '## Протокол','', 'Используется неизменённая модель Recurrent из прототипа v0.1 (`reference_v01.py`). Отличия: новые генераторы задач, размеры сетей и режимы сравнения. Это сокращённая модель с двумя состояниями, не полный биофизический нейрон.','', 'Recall: 4 различных ключа с независимыми значениями из 4 классов, записи в первой трети последовательности; отвлекающие ключи/значения без флага записи; запрос в конце. Случайное угадывание: 25%. Sum: 6 отмеченных операндов ±1 среди неотмеченных отвлекающих сигналов; равномерный выбор числа положительных операндов 0..6; нужно точно восстановить это число, эквивалентное сумме. Случайное угадывание: 1/7.','', 'Обучение только на длине 24, тесты на 24, 48, 96 по 768 примеров, без дообучения. Фиксированные независимые seed для train/test; одинаковые данные и порядок батчей у сопоставляемых архитектур. Adam 0.003, batch 128, клиппинг градиента 1. Начальные веса и перестройка: seed 11, 22. Два seed недостаточны для утверждения статистической значимости.','', 'Маска развивается от 10% до ~30% и затем до 20% рекуррентных пар, квота 70/30 внутри/между четырьмя группами. Варианты с бюджетом подбираются по числу активных параметров на конец обучения, а не по времени или RAM. Обучение и вывод замерены по CPU process time (1 поток на процесс; процессы могли выполняться параллельно). Вывод на 24 шагах и batch 128; это не wall-clock. Физической разреженности нет: маска и веса плотные.','', 'Точность — среднее ± выборочное SD по seed; это описательная статистика, не доверительный интервал. Все результаты из JSON, включая неудачные.']
    count=0
    for filename,title in [('results.json','Короткий протокол: 128 и 256, 16 эпох, 1024 примера'),('results_512.json','Короткий протокол: 512, 16 эпох, 1024 примера'),('results_long.json','Увеличенный бюджет: 256, 32 эпохи, 3072 примера')]:
        file=P/filename
        if not file.exists():continue
        d=json.loads(file.read_text());rs=d['results'];count+=len(rs)
        expected=len(d['config']['sizes'])*len(d['config']['tasks'])*len(d['config']['seeds'])*len(d['config']['variants'])
        lines+=['',f'## {title}',f'Завершено {len(rs)} из {expected} запланированных прогонов.']+tab(rs)
    f=P/'results_digits.json'
    if f.exists():
        d=json.loads(f.read_text());rs=d['results'];count+=len(rs);g=collections.defaultdict(list)
        for r in rs:g[r['variant']].append(r)
        lines+=['','## Реальные данные: sklearn digits','',f'Завершено {len(rs)} из 10 прогонов. 256 нейронов BPCN; 24 эпохи; 1347 обучающих и 450 тестовых примеров; стратифицированный split seed 2026. 64 пикселя подаются последовательно парами (32 шага), тест также с гауссовым шумом SD=0.20 в шкале [0,1].','', '| Вариант | Факт. N | Seed | Активные параметры | Чистые, % | Шум, % | CPU обучение, с |','|---|---:|---:|---:|---:|---:|---:|']
        for v in ORDER:
            a=g.get(v,[])
            if not a:continue
            lines.append(f"| {NAMES[v]} | {a[0]['width']} | {len(a)} | {a[0]['active_parameters']} | {avg(a,lambda r:100*r['clean']['accuracy']):.2f} | {avg(a,lambda r:100*r['noise_0.20']['accuracy']):.2f} | {avg(a,lambda r:r['train_cpu_seconds']):.3f} |")
    lines+=['',f'Всего завершённых прогонов: {count}.','', '## Ограничения','', 'Тесты не доказывают универсальное преимущество, равенство физических затрат или масштабирование к миллиардам клеток. Небольшие фиксированные наборы синтетических данных, только два seed, одинаковые гиперпараметры без индивидуального тюнинга, CPU. Нет LSTM/Transformer и плотной двухсостоянийной сети. Градиенты роста вычисляются по последнему батчу эпохи, как в v0.1. Контракты данных и маски проверяются assert в коде; сохранены истории ошибки, индивидуальные seed и времена. Нет проверки на языковой модели.','', '## Воспроизведение','', 'Требования: Python, numpy, torch, scikit-learn. Из папки проекта:','', '```bash','OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmark.py --sizes 128 256 --seeds 11 22 --epochs 16 --train-n 1024 --workers 3 --out results.json','OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmark.py --sizes 512 --seeds 11 22 --epochs 16 --train-n 1024 --workers 3 --variants dense dense_budget state_static state_develop gru_budget --out results_512.json','OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmark.py --sizes 256 --seeds 11 22 --epochs 32 --train-n 3072 --workers 3 --variants dense_budget state_static state_develop gru_budget gru_full --out results_long.json','OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python digits_sequence.py','python make_report.py','```']
    (P/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
