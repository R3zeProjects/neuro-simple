"""Matched-data controlled QA test: facts are random and never present in query text.
Value supplied to memory adapter only through actual exact store retrieval, or zero on miss.
Train/test object IDs, values and RNG streams independent. Fact store is reset per mini-episode.
"""
from __future__ import annotations
import argparse,json,random,time,statistics,string
from pathlib import Path
import torch
from torch.nn import functional as F
from svyaz4.store import FactStore
from svyaz4.fusion import encode_values
from svyaz4.qa import QuestionTransformer

ALPHABET=string.ascii_uppercase+string.digits

def data(n,seed,ood=False):
    rng=random.Random(seed);queries=[];values=[];targets=[]
    with FactStore(capacity=n,payload_budget=16*1024*1024,audit_limit=0) as st:
        keys=[]
        for i in range(n):
            e='Unit-'+''.join(rng.choices(ALPHABET,k=10))+'-'+str(i);r='access code';v=''.join(rng.choices(ALPHABET,k=4));keys.append(e);st.put(e,r,v)
        # Randomize order independently of inserted values; all query text excludes target.
        rng.shuffle(keys)
        for i,e in enumerate(keys):
            forms=[f'What is the code of {e}?',f'Lookup {e} | access code',f'Give me the access code for {e}.',f'Какой код у {e}?'] if not ood else [f'Find the recorded code for {e}.',f'Назови код для {e}.']
            q=rng.choice(forms);f=st.get(e,'access code');assert f is not None
            queries.append(q);values.append(f.value);targets.append([a+1 for a in f.value.encode('ascii')])
    return encode_values(queries,96),encode_values(values,16),torch.tensor(targets)

@torch.no_grad()
def assess(m,data,memory=True,core=True):
    q,v,y=data;total=0;chars=0;loss=0
    for a,b,c in zip(q.split(64),v.split(64),y.split(64)):
        p,_=m(a,b,memory=memory,core=core);z=p.argmax(-1);total+=int((z==c).all(1).sum());chars+=int((z==c).sum());loss+=float(F.cross_entropy(p.flatten(0,1),c.flatten(),reduction='sum'))
    return dict(n=len(y),exact=total/len(y),chars=chars/(4*len(y)),ce=loss/(4*len(y)))

def run(seed,steps=220):
    torch.set_num_threads(2);torch.manual_seed(seed);out={};train=data(4096,seed+720000);test=data(768,seed+820000,True);val=data(256,seed+920000)
    for mode in ('base','fusion','svyaz'):
        torch.manual_seed(seed);m=QuestionTransformer(mode=mode,seed=seed);opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.002);rng=torch.Generator().manual_seed(seed+7);hist=[];t0=time.perf_counter();m.train()
        for i in range(steps):
            idx=torch.randint(len(train[0]),(48,),generator=rng);q,v,y=[a[idx] for a in train]
            p,_=m(q,v);l=F.cross_entropy(p.flatten(0,1),y.flatten());opt.zero_grad(set_to_none=True);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            if i%50==0 or i==steps-1:hist.append((i+1,float(l.detach())));print(seed,mode,hist[-1],flush=True)
        m.eval();sec=time.perf_counter()-t0
        row=dict(seed=seed,mode=mode,steps=steps,train_s=sec,params=sum(p.numel() for p in m.parameters()),trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),history=hist,test=assess(m,test),validation=assess(m,val))
        if mode!='base':row['masked_memory']=assess(m,test,memory=False)
        if mode=='svyaz':
            row['core_bypassed']=assess(m,test,core=False)
            with torch.no_grad():
                q,v,_=[a[:8] for a in test];p,s=m(q,v);m.adapter.enable_native();z,t=m(q,v);row['native_logit_max']=float((p-z).abs().max());row['native_state_max']=max(float((a-b).abs().max()) for a,b in zip(s[:4],t[:4]));row['native']=assess(m,test)
        with torch.no_grad():
            for B in (1,32,128):
                q,v=[a[:B] for a in test[:2]];m(q,v);tt=[]
                for _ in range(7):t=time.perf_counter();m(q,v);tt.append((time.perf_counter()-t)*1000)
                row[f'forward_ms_B{B}']=statistics.median(tt)
        if mode=='svyaz':m.adapter.disable_native()
        torch.save(m.state_dict(),Path('weights_v04')/f'qa_{mode}_{seed}.pt');out[mode]=row;print('RESULT',seed,mode,row,flush=True)
        Path(f'benchmarks/qa_{seed}.json').write_text(json.dumps(out,indent=2))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=11);p.add_argument('--steps',type=int,default=220);a=p.parse_args();run(a.seed,a.steps)
