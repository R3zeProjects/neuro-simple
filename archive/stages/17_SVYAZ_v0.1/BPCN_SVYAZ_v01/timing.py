"""Paired CPU timing; run after training, without other lab processes."""
from svyaz import *
from smoke import load
from experiment import native,make_case
import time,statistics,json

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];checks=[]
    for seed in (11,22):
        models={};plans={}
        for mode in ('original','amp','merge_trained'):
            m=load(seed);c=m.block.core
            if mode=='merge_trained':
                merge_from(c,True);m.load_state_dict(torch.load(ROOT/'checkpoints'/f'svyaz_{seed}.pt',weights_only=True))
            plans[mode]=native(m,mode);models[mode]=m
        for T,B in ((96,1),(1024,1),(4096,1),(96,32),(96,128)):
            x,y=make_case(B,410000+seed,T);ts={k:[] for k in models}
            for m in models.values():m(x)
            for j in range(7):
                keys=list(models);keys=keys[j%len(keys):]+keys[:j%len(keys)]
                for k in keys:
                    st=time.perf_counter();models[k](x);ts[k].append(1000*(time.perf_counter()-st))
            for k,v in ts.items():rows.append(dict(seed=seed,T=T,B=B,mode=k,ms=statistics.median(v),raw=v))
            print(seed,T,B,{k:round(statistics.median(v),3) for k,v in ts.items()},flush=True)
        m=models['merge_trained'];c=m.block.core;plan=plans['merge_trained'];x,y=make_case(2,450000+seed,96,4,0);a,s,_=m(x);c.__class__=MergeCore;b,t,_=m(x)
        checks.append({'seed':seed,'max_logit':float((a-b).abs().max()),'max_state':max(float((v-w).abs().max()) for v,w in zip(s[:4],t[:4])),'plan_bytes':plan.plan_bytes,'plan_python_bytes':sum(v.numel()*v.element_size() for v in (*plan.rates,plan.input_weight,plan.gh)),'param_count':sum(p.numel() for p in m.parameters())})
        for p in plans.values():p.close()
    (ROOT/'timing.json').write_text(json.dumps({'rows':rows,'checks':checks,'threads':1,'repetitions':7},indent=2));print('DONE',flush=True)
if __name__=='__main__':
    with torch.no_grad():main()
