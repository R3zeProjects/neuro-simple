"""Real dataset: sequential optical digits (32 steps, 2 pixels per step)."""
import json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from benchmark import init,evaluate
from reference_v01 import Recurrent,GRUBaseline,dense_width,budget

def run(variant,seed,n=256,epochs=24):
    d=load_digits();x=torch.tensor(d.data/16.,dtype=torch.float32).reshape(-1,32,2);y=torch.tensor(d.target,dtype=torch.long)
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=2026,stratify=d.target)
    assert not set(tr)&set(te)
    xtr,ytr=x[tr],y[tr];xt,yt=x[te],y[te]
    noise=torch.Generator().manual_seed(444);noisy=(xt+.20*torch.randn(xt.shape,generator=noise)).clamp(0,1)
    torch.manual_seed(seed); target=round(.2*n*(n-1))+n*(2+10+1)+10
    if variant=='gru_budget':
        width=min(range(1,n+1),key=lambda k:abs(3*k*(2+k)+6*k+10*k+10-target));m=GRUBaseline(2,width,10)
    else:
        width=dense_width(n,2,10) if variant=='dense_budget' else n;m=Recurrent(2,width,10,variant,seed)
    opt=torch.optim.Adam(m.parameters(),lr=.003);order=torch.Generator().manual_seed(seed+999)
    start=time.process_time();hist=[]
    for ep in range(epochs):
        m.train(); batches=torch.randperm(len(tr),generator=order).split(128);loss_sum=0.
        for j,idx in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            capture=isinstance(m,Recurrent) and m.dynamic and j==len(batches)-1 and ep+1<epochs and ep/(epochs-1)<.75
            pred=m(xtr[idx],capture=capture) if isinstance(m,Recurrent) else m(xtr[idx])
            loss=F.cross_entropy(pred,ytr[idx]);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();loss_sum+=float(loss.detach())*len(idx)
            if isinstance(m,Recurrent):
                with torch.no_grad():m.w.mul_(m.mask)
                if capture:
                    t=(ep+1)/(epochs-1);m.develop(budget(ep+1,epochs),.12*max(0.,1-t/.75),opt);m.effective=None
        hist.append(loss_sum/len(tr))
    cpu=time.process_time()-start;alloc=sum(p.numel() for p in m.parameters());active=alloc;edges=None
    if isinstance(m,Recurrent):m.check(.2);edges=int(m.mask.sum());active=alloc-m.w.numel()+edges
    return {'variant':variant,'seed':seed,'n':n,'width':width,'epochs':epochs,'train_n':len(tr),'test_n':len(te),'train_cpu_seconds':cpu,'active_parameters':active,'allocated_parameters':alloc,'edges':edges,'clean':evaluate(m,xt,yt),'noise_0.20':evaluate(m,noisy,yt),'loss_history':hist}
if __name__=='__main__':
    init(); results=[]
    for seed in (11,22):
        for variant in ('dense','dense_budget','state_static','state_develop','gru_budget'):
            r=run(variant,seed);results.append(r);print(variant,seed,r['clean']['accuracy'],r['noise_0.20']['accuracy'],r['train_cpu_seconds'],flush=True)
            Path('results_digits.json').write_text(json.dumps({'dataset':'sklearn load_digits, stratified 75/25 split seed 2026; 32 steps of 2 pixels; Gaussian test noise sd .20','results':results},indent=2))
