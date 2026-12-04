import json,numpy as np,torch
from fact_bench import generate,embed,scores,KeyEncoder,FactStore,OK
from pathlib import Path

def datasets(m,seed,groups):
 for k in (64,256,1024):
  for noise in (.15,.45,.9):
   for w,q,v,keys in generate(seed+k*11+int(noise*100),k,noise,groups):
    ww,qq=embed(w,m),embed(q,m);idx,top,margin=scores(ww,qq);yield k,noise,idx,top,margin,ww,qq,keys,v

def calibrate(m,seed):
 dat=[(k,idx,top,mg) for k,_,idx,top,mg,*_ in datasets(m,seed,4)];n=sum(k for k,*_ in dat);best=None
 for th in np.arange(.55,.901,.025):
  for mg in (0.,.025,.05,.1,.15,.2):
   known=unknown=wrong=0
   for k,idx,top,margin in dat:
    accept=(top>=th)&(margin>=mg);known+=int((accept[:k]&(idx[:k]==np.arange(k))).sum());unknown+=int(accept[k:].sum());wrong+=int((accept[:k]&(idx[:k]!=np.arange(k))).sum())
   if unknown/n<=.001 and wrong/n<=.001 and (best is None or known>best[0]):best=(known,float(th),float(mg),unknown/n,wrong/n,n)
 return best

def run():
 torch.set_num_threads(1);torch.set_num_interop_threads(1);out=[]
 base=json.load(open('facts_results.json'))
 for seed in (11,22):
  m=KeyEncoder();m.load_state_dict(torch.load(f'key_encoder_{seed}.pt',weights_only=True));m.eval();cal=calibrate(m,2700000+seed);assert cal;std=base['thresholds'][0 if seed==11 else 1]['thresholds']['learned'][1:3];print('cal',seed,cal,flush=True)
  mets={}
  for k,noise,idx,top,mg,w,q,keys,v in datasets(m,2900000+seed,4):
   for name,(th,margin) in [('standard',std),('conservative',cal[1:3])]:
    mm=mets.setdefault((k,noise,name),[0,0,0,0,0]);accept=(top>=th)&(mg>=margin);good=idx[:k]==np.arange(k);mm[0]+=k;mm[1]+=int(good.sum());mm[2]+=int((accept[:k]&good).sum());mm[3]+=int((accept[:k]&~good).sum());mm[4]+=int((~accept[k:]).sum())
   # Native implementation equality after optional array change (conservative mode, all queries).
   with FactStore(k) as s:
    for a,b,c in zip(keys,v,w):assert s.put(a,a+b.tobytes(),c)==OK
    th,margin=cal[1:3];accept=(top>=th)&(mg>=margin)
    for i,feat in enumerate(q):
     status,got,_=s.semantic(feat,th,margin);assert (status==OK)==bool(accept[i]);assert got==(keys[idx[i]]+v[idx[i]].tobytes() if accept[i] else None)
  out.append(dict(seed=seed,calibration=cal,rows=[dict(keys=k,noise=noise,mode=name,n=v[0],top1=v[1],correct=v[2],wrong=v[3],unknown_rejected=v[4]) for (k,noise,name),v in mets.items()]));print('extended',seed,'PASS',flush=True)
 Path('semantic_extended.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
