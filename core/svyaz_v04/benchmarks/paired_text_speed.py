"""Direct v0.3/v0.4 timing on the same legacy text stream, same CPU, same one-thread settings.
The paths have different semantics: v0.4 explicit mode skips unsupported assertions.
"""
from pathlib import Path
import os,importlib.util,time,statistics,json
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('SVYAZ_ROOT',str(ROOT));sp=importlib.util.find_spec('gensim')
if not os.environ.get('LEE_CORPUS') and sp:os.environ['LEE_CORPUS']=str(Path(sp.origin).parent/'test'/'test_data'/'lee.cor')
from benchmarks.legacy_text.test_text import episode,ITEMS,RU,TextFactSession
from svyaz4.store import FactStore
from svyaz4.session import Session

out=[]
for seed in (11,22):
    old=TextFactSession(str(ROOT/f'text_router_v2_{seed}.pt'),512)
    for style,words in [('controlled',256),('controlled',16384),('free_english',16384)]:
        ev,n=episode(style,ITEMS,words,True);mode='explicit' if style=='controlled' else 'controlled';rows={'v03':[],'v04':[]}
        def go_old():
            old.store.clear();t=time.perf_counter();res=[old.process(x,True) for x,_ in ev];return (time.perf_counter()-t)*1000
        def go_new():
            with FactStore(capacity=512,audit_limit=0) as st:
                s=Session(st,checkpoint=ROOT/'weights_v04'/f'router_{seed}.pt');t=time.perf_counter()
                for x,_ in ev:s.process(x,mode=mode,trusted=True,allow_update=True)
                return (time.perf_counter()-t)*1000
        go_old();go_new()
        for i in range(3):
            for k,fn in ([('v03',go_old),('v04',go_new)] if i%2==0 else [('v04',go_new),('v03',go_old)]):rows[k].append(fn())
        r=dict(seed=seed,style=style,words=n,sentences=len(ev),new_mode=mode,ms=rows,median={k:statistics.median(v) for k,v in rows.items()});out.append(r);print(r,flush=True)
    old.close()
Path('benchmarks/paired_text_speed.json').write_text(json.dumps(out,indent=2));print('DONE')
