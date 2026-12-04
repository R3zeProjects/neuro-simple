from pathlib import Path
import json,statistics as S,hashlib
p=Path('.')
def load(n):return json.loads((p/n).read_text()) if (p/n).exists() else None
def mean(a):return S.mean(a)
def pct(x):return f'{100*x:.3f}'
def modes(rows):return list(dict.fromkeys(r['mode'] for r in rows))
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)+'\n'
a=load('results.json');b=load('final_results.json');tr=load('training_results.json');me=load('memory_results.json');ct=load('continue_results.json') or [];tm=load('train_memory.json') or []
assert len(a['results'])==36 and len(b)==12 and len(tr)==36 and len(me)==12
assert a['checkpoint_hashes']=={f'weights_{s}.pt':hashlib.sha256((p/f'weights_{s}.pt').read_bytes()).hexdigest() for s in (11,22)}
assert all(q['disagree']==0 for r in b for q in r['quality'].values())
assert all(r['grad_max']<1e-5 for r in tr)
text='''# BPCN-ISB Native Optimization Lab — C++23 / AVX2

## Назначение и статус

Экспериментальный стенд поверх неизменённой BPCN-ISB256 (10 банков, ACC-Operator, 4096 связей, h/m/A). Исходный эталон сравнения — B+E из предыдущего Optimization Lab. На этапе вывода одинаковые исходные веса для каждого seed, без обучения и изменения топологии. Нативное ядро привязано к конфигурации 256 нейронов. Сохраняется интерфейс состояния h,m,A,started, траектория h, оригинальные три выходных головы, сумма ошибки прогнозирования, внешняя сеть Transformer. Нативное ядро не заменяет внешний Transformer или его входные/выходные проекции. Два независимых checkpoint (11/22), синтетические задачи с явными маркерами, 384 примера на 24/96/96_16, 128 на 384_64; 2560 последовательностей суммарно по двум seed. CPU Intel Xeon Platinum 8573C, PyTorch 2.10 CPU, 1 поток на проход, FP32; C++23 AVX2/FMA. CUDA/GPU недоступны. Результаты CPU process_time, медианы 5 измерений (первая серия), 7 (повторная серия), среднее двух seed; порядок чередуется, прогрев и persistent build вне тайминга. Возможны колебания частоты и среды. Нельзя смешивать времена разных серий для оценки ускорения. Отдельные процессы обучения могли выполняться одновременно на других ядрах. Raw CPU/wall данные сохранены.

Первая серия 18×2 = 36 конфигураций. Повторная серия 6×2 = 12 конфигураций. Обучение forward/backward: 9×2 seed×2 длины = 36 сравнений. Пиковая память вывода: 6×2 длины, seed11. В режиме B+E из предыдущего Lab backward отсутствовал; BE_train — новый дифференцируемый эквивалент по проверенным выходам и градиентам (срезы без padded temporary, событийный пропуск, функциональная сборка состояний, стек траекторий). Нельзя называть это полным нативным backward всего ISB. Полный нативный forward поддерживает только CPU inference. Отдельная C++ autograd ячейка поддерживает first-order backward, не second-order. Нативные планы работают с фиксированными весами; после изменения весов или маски план должен быть перестроен. Только конечные FP32 входы. Код стенда не является production API, нет полного аудита многопоточности/памяти/ошибок, на Windows не проверялся.

## Методы

- Native Fusion: весь временной цикл состояния в одном вызове C++ с локальными переиспользуемыми буферами, входные проекции и host в PyTorch; `dense_scalar` без явных AVX2 dot, компилятор может сам векторизовать.
- Persistent: неизменяемый план весов, CSR/CSC и коэффициентов; сравнение с созданием C++-плана при каждом вызове `csr_rebuild` (подготовка PyTorch массивов вынесена). Не GPU persistent kernel; нет гарантии L1/L2 residency.
- AVX2/FMA: dot, gather CSR, векторная динамика состояния. Порядок FP32 суммирования отличается от PyTorch, битовая эквивалентность не заявляется.
- Sparse: входящие CSR по ненулевым весам, CSC delta exact; полный refresh каждый 32 такта и при новом вызове. Кеш локален для вызова. `skip`: строки drive 72..95 не используются в operator cell; 48..71 нужны только на арифметическом событии. Пропускаются также неиспользуемые базовые gates в неактивных вычислительных подгруппах. Сами маска, веса, десять банков, исходящие связи и память остаются.
- Polynomial: кусочно-кубическая интерполяция Hermite tanh на [0,9] с симметрией и saturation, коэффициенты вычисляются заранее по tanh и его производной. t=|x|*sub-floor(|x|*sub). p(t)=((a3*t+a2)*t+a1)*t+a0, AVX2 gather + FMA. sigmoid(x)=0.5+0.5*tanh(x/2). Аппроксимируются базовая динамика, gates памяти (в т.ч. FPN), не активации вычислительных переходов ACC, не Transformer. Это не строгая FP32 эквивалентность. Тест чисел [-18,18] на сетке 1,000,001 точки, не доказательство максимума на всех вещественных числах.
- Rank: настоящая факторизация W≈U_r Sigma_r V_r, два матрично-векторных произведения на активном символе; без дообучения. Изменяет функцию, не без потерь.
- INT8/INT4: только активные рекуррентные веса, CSR, симметричная шкала на строку, динамическая симметричная INT8 шкала на входной вектор, int32 accumulator; INT4 упакован по два знаковых 4-bit числа в байт и распаковывается в цикле. Не Tensor Core и не полная квантованная сеть. Модель PyTorch сохраняет FP32 оригинал для сравнения.
- Training: аналитический backward двойного состояния. Пусть z=.25h+.75tanh(d), g=sigmoid(G), r=sigmoid(R), m1=(1-g)m+gz, h1=rz+(1-r)m1. Для входных adjoints dh1,dm1,dg1: v=dm1+dh1(1-r); dz=dh1*r+v*g; dG=(dg1+v(z-m))*g*(1-g); dR=dh1*(z-m1)*r*(1-r); dh=.25dz+dG*wh+dR*rh; dm=v*(1-g)+dG*wm+dR*rm; dd=.75dz*(1-tanh(d)^2). Градиенты весов — суммы соответствующих произведений по batch. Используются исходные активации, не polynomial backward.
- Checkpointing: nonreentrant, блоки 8/24 или вся ISB-траектория; состояния передаются дифференцируемо, BPTT не обрезается; host не checkpointed. Отдельный контроль одной функции потерь с промежуточными метками. Сохранённый логический объём тензоров и уникальных storage не равны peak RAM.

## Аппроксимации

'''
text+=table(['Mode','max tanh error','max sigmoid error'],[[r['mode'],f'{r["tanh_max"]:.8g}',f'{r["sigmoid_max"]:.8g}'] for r in a['activation']])
for title,rows in [('Первая серия',a['results']),('Повторная серия',b)]:
 text+=f'\n## {title}: время полного прохода host+ISB, мс\n\n'
 base=[r for r in rows if r['mode']=='BE'];out=[]
 for k in modes(rows):
  q=[r for r in rows if r['mode']==k];v=[mean(r['timing'][x]['cpu_ms'] for r in q) for x in ('24_b1','24_b128','96_b1','96_b128')];out.append([k,*[f'{x:.3f}' for x in v],f'{mean(r["timing"]["96_b1"]["cpu_ms"] for r in base)/v[2]:.3f}',f'{mean(r["timing"]["96_b128"]["cpu_ms"] for r in base)/v[3]:.3f}',f'{mean(r["plan_bytes"] for r in q)/1024:.2f}'])
 text+=table(['Mode','24 B1','24 B128','96 B1','96 B128','Speedup B1','Speedup B128','Native plan KiB'],out)
 text+='\nКачество: joint (%), расхождение финальных отдельных классов — максимум по seed/условию, max logit error — максимум всех временных шагов.\n\n'
 out=[]
 for k in modes(rows):
  q=[r for r in rows if r['mode']==k];out.append([k,*[pct(mean(r['quality'][x]['joint'] for r in q)) for x in ('24','96','96_16','384_64')],pct(max(z['disagree'] for r in q for z in r['quality'].values())),f'{max(z["max_error"] for r in q for z in r["quality"].values()):.8g}'])
 text+=table(['Mode','24','96','96/16','384/64','Disagree % max','Max logit error'],out)
text+='\n## Перенос состояния и дополнительные проверки\n\n'+table(['Mode','Chunk max','h max','m max','A max','Aux max','Fractional input max','Edges 96 B128 (seed11)'],[[k,*[f'{max(r["state"][x] for r in b if r["mode"]==k):.8g}' for x in ('chunk','h','m','A','aux')],f'{max(r.get("fractional_max",0) for r in b if r["mode"]==k):.8g}',next(r['timing']['96_b128']['edges'] for r in b if r['mode']==k)] for k in modes(b)])
text+='\n## Память вывода\n\nPyTorch memory timeline: peak tracked, суммарные выделения, seed11. Нативные массивы не отслеживаются профилировщиком; plan отдельно. Scratch локальные массивы порядка 10 КиБ на вызов, не растут с T или batch; прочие расходы аллокатора/Python/RSS не измерены. Дополнительный PyTorch план (маскированная проекция, gate weights) учитывается при измерении используемых тензоров; отдельно указан размер. Не складывать без проверки во избежание двойного счета.\n\n'
text+=table(['Mode','T','Peak tracked MiB','Cumulative MiB','Native plan KiB','Torch plan KiB'],[[r['mode'],r['length'],f'{r["peak_tracked_bytes"]/1048576:.3f}',f'{r["cumulative_create_bytes"]/1048576:.3f}',f'{r["native_plan_bytes"]/1024:.2f}',f'{r["torch_plan_bytes"]/1024:.2f}'] for r in me])
text+='\n## Обучение: forward + backward, B16\n\nМедианы трех чередующихся проходов, одинаковые weights, loss и промежуточные метки. Отслеживаемые saved tensors отдельно от чистого времени, не peak.\n\n'
text+=table(['Mode','T','CPU ms','Logical saved MiB','Unique storage MiB','Max gradient abs error','Max rel L2 error'],[[k,t,f'{mean(r["ms"] for r in q):.3f}',f'{mean(r["logical"] for r in q)/1048576:.3f}',f'{mean(r["unique"] for r in q)/1048576:.3f}',f'{max(r["grad_max"] for r in q):.8g}',f'{max(r["grad_rel_l2"] for r in q):.8g}'] for t in (24,96) for k in modes(tr) for q in [[r for r in tr if r['mode']==k and r['length']==t]]])
text+='\n## Короткое продолжение обучения с Adam\n\n8 шагов Adam lr=0.0005 на 1024 новых синтетических примерах (24 шага, B128), одинаковые initial checkpoint, optimizer state с нуля и batches. Первый шаг исключён из времени; это не полное переобучение. Результаты по завершённым seed, без экстраполяции.\n\n'
if ct:
 text+=table(['Seed','Mode','Median step ms','Final loss','Weight/buffer max abs diff vs BE_train','Joint24 %','Joint96 %','Joint96/16 %'],[[r['seed'],r['mode'],f'{r["ms"]:.3f}',f'{r["losses"][-1]:.8f}',f'{r["max_weight_or_float_buffer_error"]:.8g}',*[pct(r['quality'][x]['joint']) for x in ('24','96','96_16')]] for r in ct])
text+='\n## Пик отслеживаемой памяти обучения (B16, T96, seed11)\n\nВключает один проход forward/backward, clip/Adam/project после прогрева. PyTorch memory timeline; не RSS, не VRAM, C++ внешние массивы не отслеживаются.\n\n'
if tm:text+=table(['Mode','Peak tracked MiB','Peak increment MiB','Cumulative MiB'],[[r['mode'],f'{r["peak_tracked_bytes"]/1048576:.3f}',f'{r["peak_increment_bytes"]/1048576:.3f}',f'{r["cumulative_create_bytes"]/1048576:.3f}'] for r in tm])
text+='''
## Решение и ограничения

Рекомендуемый экспериментальный режим вывода: `skip_poly16`, если допустимы небольшие численные расхождения; `skip_exact`/`csr_avx2` при запрете аппроксимаций; B+E как fallback при необходимости эталонной реализации. В повторной серии все классы совпали, включая сложный 384/64, но исходный joint на этом тесте лишь 6.64%. Нет доказательства универсальной точности, бесконечной устойчивости или языковых задач. Polynomial 1/16 дает max activation error порядка 1.79e-7 на проверенной сетке, но рекурсия может увеличить ошибку; max logit error в длинном тесте около 0.00126. LSU не является оптимальным default по времени, оставлен опционально. Rank и INT меняют ответы: не включать в режим без обнаруженной потери качества. Rank4/8 — отдельный исследовательский режим, возможное улучшение длинных последовательностей требует проверки. INT4 имеет экономию packed weights, но не эффективен на этом CPU в данной реализации. Persistent CPU plan не означает GPU persistent execution. CUDA, VRAM, энергопотребление, target Ryzen/RTX, deployment Windows, полное native обучение и real LLM не испытаны. Не изменены оригинальные веса и исходные проекты. Результат является экспериментальной веткой, не автоматической заменой BPCN.

## Воспроизведение

Linux x86-64 с AVX2/FMA, g++ с C++23, Python, torch, numpy, numba, scikit-learn. Компиляция:

```
g++ -O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared native.cpp -o libbpcn_native.so
g++ -O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared train.cpp -o libbpcn_train.so
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python native_bench.py
python training.py
python final_bench.py
python train_continue.py
python make_report.py
```

Исходные checkpoint SHA256:
'''
for n,h in a['checkpoint_hashes'].items():text+=f'- {n}: `{h}`\n'
(p/'REPORT.md').write_text(text)
print('report',len(text),'continued',len(ct),'training memory',len(tm))
