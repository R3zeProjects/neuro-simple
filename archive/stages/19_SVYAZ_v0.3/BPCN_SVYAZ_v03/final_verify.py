import json,time,torch,numpy as np
from pathlib import Path
from fact_memory import FactStore,OK,MISS,FULL
from hybrid import HybridSVYAZ,FactEvent
from experiment import make_case
import text_router as tr
from text_router_v2 import TRAIN,HOLD,NOVEL,VOCAB,verified_parse,batch,strict

def run():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);output={'large_exact':[],'grammar':[],'integration':[]}
 for seed in (11,22):
  rng=np.random.default_rng(5500210+seed)
  for k in (4096,65536):
   t=time.perf_counter()
   with FactStore(k,semantic=False) as st:
    keys=[rng.bytes(16) for _ in range(k)];ref={}
    for key in keys:
     v=rng.bytes(int(rng.integers(0,129)));assert st.put(key,v)==OK;ref[key]=v
    for _ in range(2*k):
     key=keys[int(rng.integers(k))];v=rng.bytes(int(rng.integers(0,129)));assert st.put(key,v)==OK;ref[key]=v
    for key in keys:assert st.get(key)==(OK,ref[key])
    for _ in range(1024):
     missing=rng.bytes(16);assert missing not in ref;assert st.get(missing)==(MISS,None) and st.put(missing,b'x')==FULL
    output['large_exact'].append(dict(seed=seed,capacity=k,read_correct=k,rewrites=2*k,unknown=1024,bytes=st.bytes,seconds=time.perf_counter()-t));print('LARGE',output['large_exact'][-1],flush=True)
  # The grammar validator is an explicitly deterministic control and optional fallback, not neural results.
  for i,(name,templates) in enumerate((('supported',TRAIN),('heldout_combinations',HOLD),('new_words',NOVEL))):
   rows=batch(np.random.default_rng(3500000+seed+i*100000),1536,templates);pred=[verified_parse(r[0]) for r in rows];me=tr.metrics(pred,rows);output['grammar'].append(dict(seed=seed,case=name,metrics=me));print('GRAMMAR',seed,name,me,flush=True)
  with torch.no_grad():
   model=HybridSVYAZ(seed=seed,capacity=16,semantic=False);session=model.text_session(f'text_router_v2_{seed}.pt');e='Orion Sigma';r='colour';v='ultramarine blue';slots={'{E}':e,'{R}':r,'{V}':v};write=tr.render(next(t for t in TRAIN if t[0]==1),slots)[0];query=tr.render(next(t for t in TRAIN if t[0]==2),slots)[0];assert session.process(write)[0]=='proposal';assert len(model.store)==0;assert session.process(write,True)==('write',OK)
   x,_=make_case(1,3700000+seed,4096);p,reads,_=model.forward(x,[FactEvent(4095,'read',tr.key(e,r))]);assert reads[0][2]==(OK,v.encode());assert session.process(query)==('read',(OK,v.encode()));session.close();assert model.store.get(tr.key(e,r))==(OK,v.encode());model.reset();assert model.store.get(tr.key(e,r))==(MISS,None);model.close();output['integration'].append(dict(seed=seed,steps=4096,shared_store=True,confirmation_required_default=True,reset=True));print('SHARED PASS',seed,flush=True)
  Path('final_verify.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':run()
