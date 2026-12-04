"""Checks exported measurements for completeness, finite metrics and graph accounting."""
import json, math
from pathlib import Path
P=Path(__file__).resolve().parent
for p in ('results.json','results_512.json','results_long.json'):
    d=json.loads((P/p).read_text()); rr=d['results'];c=d['config']; expected={(n,t,v,s) for n in c['sizes'] for t in c['tasks'] for v in c['variants'] for s in c['seeds']};seen=set()
    for r in rr:
        key=(r['n'],r['task'],r['variant'],r['seed']);assert key not in seen;seen.add(key)
        assert len(r['loss_history'])==c['epochs'];assert all(math.isfinite(x) for x in r['loss_history'])
        assert all(0<=v['accuracy']<=1 and math.isfinite(v['loss']) for v in r['metrics'].values())
        if r['variant'] in ('state_develop','develop','state_static'):
            n=r['n'];e=round(.2*n*(n-1));assert r['edges']==e and r['local_edges']==round(.7*e)
            if r['variant']!='state_static':assert r['births']-r['deaths']==e-round(.1*n*(n-1))
    assert seen==expected,(p,len(seen),len(expected));print(p,len(rr),'PASS')
d=json.loads((P/'results_digits.json').read_text());rr=d['results']; assert len(rr)==10 and len({(r['variant'],r['seed']) for r in rr})==10
for r in rr:
    assert r['train_n']==1347 and r['test_n']==450
    assert all(0<=r[k]['accuracy']<=1 and math.isfinite(r[k]['loss']) for k in ('clean','noise_0.20'))
    if r['variant'].startswith('state'):assert r['edges']==13056
print('results_digits.json',len(rr),'PASS')
