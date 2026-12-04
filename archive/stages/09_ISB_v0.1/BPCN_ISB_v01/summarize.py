"""Summarize completed runs; no inferred or simulated metrics."""
import json, statistics as st
from pathlib import Path
from collections import defaultdict
ORDER=['full','window','rnn','gru','lstm','A','B','C','D','A256','A384','A512']
NAMES={'full':'Transformer (полный)','window':'Transformer (окно 8)','rnn':'RNN','gru':'GRU','lstm':'LSTM','A':'A: 1×128','B':'B: 2×128','C':'C: 4×128','D':'D: 3×128','A256':'A: 1×256','A384':'A: 1×384','A512':'A: 1×512'}

def load(path):
    r=json.loads(Path(path).read_text());groups=defaultdict(list)
    for z in r['results']:groups[z['mode']].append(z)
    assert len({(z['mode'],z['seed']) for z in r['results']})==len(r['results'])
    for z in r['results']:
        assert all(0<=v<=1 for m in z['metrics'].values() for v in m.values())
        assert all(m['joint']<=min(m['memory'],m['sum'],m['rules']) for m in z['metrics'].values())
    return r,groups

def rows(groups):
    for k in ORDER:
        if k in groups:yield k,groups[k]

def avg(g,fn):return st.mean(fn(z) for z in g)
def table(g):
    out=[]
    for test in ('24','96','96_16'):
        out+=['',f'### {test}', '', '| Конфигурация | n | Память, % | Сумма, % | Правила, % | Все три, % |', '|---|---:|---:|---:|---:|---:|']
        for k,rs in rows(g):
            vals=[]
            for m in ('memory','sum','rules','joint'):
                a=[z['metrics'][test][m]*100 for z in rs];vals.append(f'{st.mean(a):.2f} ± {st.stdev(a):.2f}' if len(a)>1 else f'{a[0]:.2f}')
            out.append('| '+ ' | '.join([NAMES[k],str(len(rs)),*vals])+' |')
    out+=['','### Ресурсы','','| Конфигурация | BPCN-нейроны | Состояние float | Выделено параметров | Активно (оценка) | CPU обучение, с | CPU вывод 24, мс | CPU вывод 96, мс |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,rs in rows(g):
        z=rs[0];out.append('| '+' | '.join([NAMES[k],*[str(z[m]) for m in ('neurons','state_floats','allocated','active_est')],f'{avg(rs,lambda z:z["train_s"]):.2f}',*[f'{avg(rs,lambda z:z["infer_ms"][l]):.2f}' for l in ('24','96')]])+' |')
    return '\n'.join(out)

if __name__=='__main__':
    r,g=load('results.json');print(f'{len(r["results"])}/{r["expected"]}');print(table(g))
