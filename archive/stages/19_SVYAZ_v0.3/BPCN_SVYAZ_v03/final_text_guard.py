"""Final guard test, fresh examples after prior exploratory diagnostics.
All 173 grammar templates are explicitly specified in validator, only 136 in training.
No grammar-only fallback writes. Negative cues are not considered universally solved.
"""
import json,torch,numpy as np
import text_router as tr
from text_router_v2 import TRAIN,HOLD,NOVEL,VOCAB,SUPPORTED,strict,batch,TextFactSession
from fact_memory import OK
from pathlib import Path

def run():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);out=[]
 for seed in (11,22):
  ck=f'text_router_v2_{seed}.pt';sd=torch.load(ck,weights_only=True);m=tr.Router(VOCAB);m.load_state_dict(sd['state']);m.eval()
  for i,(name,templates) in enumerate((('supported_train',TRAIN),('supported_heldout',HOLD),('new_words',NOVEL))):
   rows=batch(np.random.default_rng(5500000+seed+i*100000),3072,templates);texts=[r[0] for r in rows];pr=tr.infer(m,texts,sd['threshold']);good=[strict(p,t) for p,t in zip(pr,texts)];a=tr.metrics(pr,rows);b=tr.metrics(good,rows);out.append(dict(seed=seed,case=name,proposal=a,guarded=b));print('FINAL GUARD',seed,name,a,b,flush=True)
  s=TextFactSession(ck,16);slots={'{E}':'Orion Sigma','{R}':'colour','{V}':'ultramarine blue'};w=tr.render(next(t for t in TRAIN if t[0]==1),slots)[0];q=tr.render(next(t for t in TRAIN if t[0]==2),slots)[0];assert s.process(w)[0]=='proposal' and len(s.store)==0;assert s.process(w,True)==('write',OK);assert s.process(q)==('read',(OK,b'ultramarine blue'));s.close()
 Path('final_text_guard.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
