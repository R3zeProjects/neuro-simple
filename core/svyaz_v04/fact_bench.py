"""Synthetic latent views, disjoint train/calibration/test RNG streams; not natural language."""
import time,json,statistics
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from fact_memory import *
ROOT=Path(__file__).parent
R=np.linalg.qr(np.random.default_rng(128871).normal(size=(64,64)))[0].astype(np.float32)
def views(rng,latent,noise):
    n=len(latent);v=np.concatenate((latent+noise*rng.normal(size=latent.shape),1.5*rng.normal(size=(n,32))),1).astype(np.float32);return v@R
def normal(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def train(seed):
    rng=np.random.default_rng(110000+seed);torch.manual_seed(seed);m=KeyEncoder();initial=KeyEncoder();initial.load_state_dict(m.state_dict());opt=torch.optim.AdamW(m.parameters(),lr=.004);t=time.perf_counter();losses=[]
    for i in range(256):
        lat=rng.normal(size=(128,32)).astype(np.float32);x=views(rng,lat,rng.uniform(.1,.55));y=views(rng,lat,rng.uniform(.1,.55));p=m(torch.from_numpy(x));q=m(torch.from_numpy(y));z=p@q.T/.12;target=torch.arange(len(p));loss=(F.cross_entropy(z,target)+F.cross_entropy(z.T,target))*.5;opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
    torch.save(m.state_dict(),ROOT/f'key_encoder_{seed}.pt')
    return m,initial,dict(seed=seed,steps=256,pairs=32768,params=2048,seconds=time.perf_counter()-t,loss_first=losses[0],loss_last=losses[-1])
def generate(seed,k,noise,groups=8):
    rng=np.random.default_rng(seed)
    for _ in range(groups):
        latent=rng.normal(size=(k,32)).astype(np.float32);unseen=rng.normal(size=(k,32)).astype(np.float32);wr=views(rng,latent,.15);qr=views(rng,np.concatenate((latent,unseen)),noise);vals=rng.integers(0,2,size=(k,32),dtype=np.int8);keys=[rng.bytes(16) for i in range(k)];yield wr,qr,vals,keys
def embed(x,m):return normal(x) if m is None else m.encode(x)
def scores(w,q):
    s=q@w.T;idx=s.argmax(1);top=s[np.arange(len(s)),idx];second=np.partition(s,-2,axis=1)[:,-2] if w.shape[0]>1 else np.full(len(q),-2.);return idx,top,top-second
def tune(m,seed):
    dat=[]
    for k in (16,64,256):
        for noise in (.15,.45,.9):
            for w,q,_,_ in generate(500000+seed+k*10+int(noise*100),k,noise,groups=4):
                idx,top,margin=scores(embed(w,m),embed(q,m));dat.append((idx,top,margin,k))
    best=None
    for th in np.arange(.25,.951,.025):
        for mg in (0.,.025,.05,.1,.15,.2):
            correct=unknown=wrong=tot=0
            for idx,top,margin,k in dat:
                accept=(top>=th)&(margin>=mg);correct+=int((accept[:k]&(idx[:k]==np.arange(k))).sum());unknown+=int((~accept[k:]).sum());wrong+=int((accept[:k]&(idx[:k]!=np.arange(k))).sum());tot+=k
            metric=(correct+unknown-wrong)/(2*tot)
            if best is None or metric>best[0]:best=(metric,float(th),float(mg),correct/tot,unknown/tot)
    return best
def eval_semantic(models,thresholds,seed):
    rows=[]
    for k in (4,16,64,256):
        for noise in (.15,.45,.9):
            met={n:dict(n=0,top1=0,accepted_correct=0,accepted_wrong=0,rejected_positive=0,unknown_rejected=0,native_mismatch=0) for n in models};met.update({n:dict(n=0,exact=0,bit_correct=0) for n in ('delta','amp')})
            for wr,qr,vals,keys in generate(900000+seed+k*10+int(noise*100),k,noise):
                for name,model in models.items():
                    w,q=embed(wr,model),embed(qr,model);idx,top,margin=scores(w,q);th,mg=thresholds[name][1:3];accept=(top>=th)&(margin>=mg);mm=met[name];ok=idx[:k]==np.arange(k);mm['n']+=k;mm['top1']+=int(ok.sum());mm['accepted_correct']+=int((accept[:k]&ok).sum());mm['accepted_wrong']+=int((accept[:k]&~ok).sum());mm['rejected_positive']+=int((~accept[:k]).sum());mm['unknown_rejected']+=int((~accept[k:]).sum())
                    if name=='learned':
                        with FactStore(k) as st:
                            data=[key+v.tobytes() for key,v in zip(keys,vals)]
                            for key,value,f in zip(keys,data,w):assert st.put(key,value,f)==OK
                            for i,feat in enumerate(q):
                                status,got,_=st.semantic(feat,th,mg);expect=data[idx[i]] if accept[i] else None;mm['native_mismatch']+=int(got!=expect or (status==OK)!=bool(accept[i]))
                # Generous analog-memory control: 32 key dimensions vs old 16, 32 binary values.
                w,q=embed(wr,models['learned']),embed(qr,models['learned'])[:k];v=vals.astype(np.float32)*2-1
                for name in ('delta','amp'):
                    A=np.zeros((32,32),np.float32)
                    for key,value in zip(w,v):A=.995*A+np.outer(key,value-key@A) if name=='delta' else A+np.outer(key,value-key@A)
                    if name=='delta':A*=.995**1024
                    pred=(q@A>=0).astype(np.int8);mm=met[name];mm['n']+=k;mm['exact']+=int((pred==vals).all(1).sum());mm['bit_correct']+=int((pred==vals).sum())
            rows.append(dict(seed=seed,keys=k,noise=noise,metrics=met))
    return rows
def exact(seed):
    rng=np.random.default_rng(610000+seed);rows=[]
    for k in (4,16,64,256,1024):
        for bits in (64,0) if k<=256 else (64,):
            with FactStore(k,bits) as st:
                ref={};keys=[];correct=total=0
                for i in range(k):
                    key=rng.bytes(int(rng.integers(16,65)));value=rng.bytes(int(rng.integers(0,129)));assert st.put(key,value)==OK;ref[key]=value;keys.append(key)
                for key in keys:correct+=int(st.get(key)==(OK,ref[key]));total+=1
                for _ in range(4096):
                    key=keys[int(rng.integers(k))];value=rng.bytes(int(rng.integers(0,129)));assert st.put(key,value)==OK;ref[key]=value
                for key in keys:correct+=int(st.get(key)==(OK,ref[key]));total+=1
                for _ in range(256):
                    miss=rng.bytes(32);assert miss not in ref;assert st.get(miss)==(MISS,None);assert st.put(miss,b'x')==FULL
                for key in keys:correct+=int(st.get(key)==(OK,ref[key]));total+=1
                assert st.put(keys[0],b'x'*129)==INVALID and st.put(b'',b'x')==INVALID;assert st.get(keys[0])==(OK,ref[keys[0]]);assert st.put(keys[0],b'x',np.full(32,np.nan,np.float32))==INVALID;assert st.get(keys[0])==(OK,ref[keys[0]])
                rows.append(dict(seed=seed,keys=k,hash_bits=bits,correct=correct,total=total,rewrites=4096,misses=256,full_rejected=256,bytes=st.bytes));st.clear();assert len(st)==0 and st.get(keys[0])==(MISS,None)
    with FactStore(2) as st:
        key='объект:雪|цвет';value='произвольный факт 🧪';assert st.put(key,value)==OK and st.get(key)==(OK,value.encode());f=np.arange(1,33,dtype=np.float32);assert st.put('a','1',f)==OK;assert st.semantic(f,.9,.05)[1]==b'1';assert st.put(key,'2',f)==OK;assert st.semantic(f,.9,.05)[0]==AMBIGUOUS;assert st.semantic(np.zeros(32),.9,.05)[0]==INVALID
    return rows
def speed(seed):
    rng=np.random.default_rng(seed);result=[]
    for k in (16,64,256,1024):
        keys=[rng.bytes(16) for _ in range(k)];vals=[rng.bytes(32) for _ in range(k)];f=normal(rng.normal(size=(k,32)).astype(np.float32));idx=rng.integers(k,size=4096);q=[keys[i] for i in idx];feats=[f[i] for i in idx]
        with FactStore(k) as st:
            d=dict(zip(keys,vals));[st.put(kk,v,ff) for kk,v,ff in zip(keys,vals,f)];modes={'native_exact':lambda:[st.get(kk) for kk in q],'python_dict':lambda:[d.get(kk) for kk in q],'native_semantic':lambda:[st.semantic(v,.5,0.) for v in feats]};times={n:[] for n in modes}
            for fn in modes.values():fn()
            for rep in range(7):
                for n in list(modes)[rep%3:]+list(modes)[:rep%3]:
                    t=time.perf_counter_ns();modes[n]();times[n].append((time.perf_counter_ns()-t)/len(q)/1000)
            result.append(dict(keys=k,us={n:statistics.median(v) for n,v in times.items()},raw=times,state_bytes=st.bytes))
    return result
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out={'train':[],'thresholds':[],'semantic':[],'exact':[],'timing':[]}
    for seed in (11,22):
        model,init,trainlog=train(seed);out['train'].append(trainlog);print('TRAIN',trainlog,flush=True);models={'raw':None,'random':init,'learned':model};thr={n:tune(m,seed) for n,m in models.items()};out['thresholds'].append(dict(seed=seed,thresholds=thr));print('CALIBRATION',thr,flush=True);rows=eval_semantic(models,thr,seed);out['semantic']+=rows;print('SEMANTIC',seed,[(r['keys'],r['noise'],r['metrics']['learned']) for r in rows],flush=True);out['exact']+=exact(seed);print('EXACT',seed,'PASS',flush=True);(ROOT/'facts_results.json').write_text(json.dumps(out,indent=2))
    out['timing']=speed(87218);(ROOT/'facts_results.json').write_text(json.dumps(out,indent=2));print('DONE',flush=True)
