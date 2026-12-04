import argparse,concurrent.futures as cf,json,time,platform
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from isb import Model,FullISB,MODES,Adapter
from optimize import FastACC,stress_data
from brain import get_data,loss
from compute import intermediate
from benchmark import init

def verify():
    init();torch.manual_seed(3);x,y=get_data('triple',8,10,24)
    a=FastACC(128,5,'operator');b=FullISB(128,5);b.load_state_dict(a.state_dict());p=a(x,steps=True);_,q,s,aux=b(x)
    e=float((p-q).detach().abs().max());assert torch.allclose(p,q,atol=1e-6,rtol=1e-5)
    _,q1,s1,_=b(x[:,:8]);_,q2,s2,_=b(x[:,8:16],s1);_,q3,s3,_=b(x[:,16:],s2)
    assert torch.allclose(q,torch.cat((q1,q2,q3),1),atol=2e-6,rtol=1e-5)
    assert all(torch.allclose(i,j,atol=2e-6,rtol=1e-5) for i,j in zip(s[:3],s3[:3]))
    loss(p[:,-1],y,'triple').backward();loss(q[:,-1],y,'triple').backward();ge=max(float((v.grad-w.grad).abs().max()) for v,w in zip(a.parameters(),b.parameters()) if v.grad is not None and w.grad is not None);assert ge<2e-6
    out={}
    for mode in MODES:
        m=Model(mode,5);p,st,_=m(x);loss(p[:,-1],y,'triple').backward();assert all(v.grad is None or torch.isfinite(v.grad).all() for v in m.parameters())
        for block in m.blocks.values():
            if isinstance(block,Adapter):block.core.check(.2);assert len(block.core.group.unique())==10
        if mode!='full':
            with torch.no_grad():
                st=None;parts=[]
                for j in range(0,24,8):
                    z,st,_=m(x[:,j:j+8],st,j);parts.append(z)
                err=float((p-torch.cat(parts,1)).detach().abs().max());assert err<1e-5,(mode,err)
        else:err=None
        out[mode]=m.size()|{'chunk_error':err}
    print('PASS port',e,'grad',ge,'layouts',out,flush=True)
    Path('verification.json').write_text(json.dumps({'port_error':e,'gradient_error':ge,'layouts':out},indent=2))

@torch.no_grad()
def assess(m,x,y):
    m.eval();p=torch.cat([m(b)[0][:,-1] for b in x.split(128)]);assert torch.isfinite(p).all()
    z=torch.stack([a.argmax(1)==y[:,i] for i,a in enumerate(p.split((4,7,5),-1))],1)
    return dict(zip(['memory','sum','rules','joint'],[float(v) for v in [*z.float().mean(0),z.all(1).float().mean()]]))

def run(spec):
    mode,seed,epochs,train_n=spec;torch.manual_seed(seed);m=Model(mode,seed)
    x,y=get_data('triple',train_n,41001,24);s,r=intermediate(x,y)
    tests={'24':get_data('triple',384,51024,24),'96':get_data('triple',384,51096,96),'96_16':stress_data(384,95096,96,16)}
    opt=torch.optim.Adam(m.parameters(),lr=.003);rng=torch.Generator().manual_seed(seed+999);hist=[];start=time.process_time()
    for ep in range(epochs):
        m.train();total=0.
        for idx in torch.randperm(len(x),generator=rng).split(128):
            opt.zero_grad(set_to_none=True);xx=x[idx];p,_,aux=m(xx);sm=xx[:,:,11]>0;rm=(xx[:,:,21]+xx[:,:,22])>0
            l=loss(p[:,-1],y[idx],'triple')+.25*(F.cross_entropy(p[:,:,4:11][sm],s[idx][sm])+F.cross_entropy(p[:,:,11:][rm],r[idx][rm]))+.05*aux
            assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();m.project();total+=float(l.detach())*len(idx)
        hist.append(total/len(x))
    sec=time.process_time()-start;metrics={k:assess(m,*v) for k,v in tests.items()}
    with torch.no_grad():
        ts={}
        for key in ('24','96'):
            batch=tests[key][0][:128];m(batch);times=[]
            for j in range(4):
                st=time.process_time();m(batch);times.append((time.process_time()-st)*1000)
            ts[key]=float(np.median(times))
    return dict(mode=mode,seed=seed,epochs=epochs,train_n=train_n,history=hist,metrics=metrics,train_s=sec,infer_ms=ts,**m.size())

def main():
    p=argparse.ArgumentParser();p.add_argument('--modes',nargs='+',default=MODES,choices=MODES);p.add_argument('--seeds',nargs='+',type=int,default=[11,22]);p.add_argument('--epochs',type=int,default=12);p.add_argument('--train-n',type=int,default=768);p.add_argument('--workers',type=int,default=4);p.add_argument('--out',default='results.json');p.add_argument('--skip-verify',action='store_true');a=p.parse_args()
    if not a.skip_verify:verify()
    specs=[(m,s,a.epochs,a.train_n) for m in a.modes for s in a.seeds];rows=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers,initializer=init) as pool:
        for f in cf.as_completed([pool.submit(run,s) for s in specs]):
            z=f.result();rows.append(z);print(len(rows),len(specs),z['mode'],z['seed'],round(z['train_s'],2),{k:[round(v*100,2) for v in d.values()] for k,d in z['metrics'].items()},flush=True)
            dest=Path(a.out);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(dict(config=vars(a),environment={'torch':torch.__version__,'python':platform.python_version(),'threads_per_worker':1},expected=len(specs),results=rows),indent=2));tmp.replace(dest)
if __name__=='__main__':main()
