"""Paired experiments; train only 21 new parameters, all inherited weights frozen.
Train and held-out examples generated independently. Labels never enter forward.
"""
from svyaz import *
from smoke import load
from native_merge import MergePlan,NativeMerge
from native512_backend import NativePlan,NativeISB
from training import set_mode
from brain import get_data,loss
from optimize import stress_data
import argparse,json,time,statistics,hashlib

def make_case(n,seed,T,writes=0,gap=0,stable=False):
    if T==24:return get_data('triple',n,seed,T)
    x,y=get_data('triple',n,seed,24);g=torch.Generator().manual_seed(seed+500009);t=T-24
    z=torch.zeros(n,t,24);rr=torch.arange(n)[:,None].expand(-1,t);tt=torch.arange(t)[None].expand(n,-1)
    z[rr,tt,torch.randint(4,(n,t),generator=g)]=1;z[rr,tt,4+torch.randint(4,(n,t),generator=g)]=1;z[:,:,10]=torch.randint(2,(n,t),generator=g).float()*2-1;z[rr,tt,18+torch.randint(3,(n,t),generator=g)]=1
    if writes:
        end=t-1-gap
        if end+1<writes:raise ValueError('write budget')
        pos=torch.linspace(0,end,writes).long() if writes>1 else torch.tensor([end]);q=x[:,-1,:4].argmax(1);new=(y[:,0]+torch.randint(1,4,(n,),generator=g))%4
        keys=torch.randint(4,(n,writes),generator=g);vals=torch.randint(4,(n,writes),generator=g)
        if stable:keys=(q[:,None]+torch.randint(1,4,(n,writes),generator=g))%4
        else:keys[:,-1]=q;vals[:,-1]=new;y=y.clone();y[:,0]=new
        for j,pp in enumerate(pos):
            z[:,pp,:10]=0;z[torch.arange(n),pp,keys[:,j]]=1;z[torch.arange(n),pp,4+vals[:,j]]=1;z[:,pp,8]=1
    a=torch.cat((x[:,:23],z,x[:,23:]),1)
    for i in range(n):
        q=int(a[i,-1,:4].argmax());marked=a[i,(a[i,:,8]==1)&(a[i,:,:4].argmax(1)==q)];assert len(marked)>0 and int(marked[-1,4:8].argmax())==int(y[i,0])
    return a,y

def heldout(seed,n=64):
    a={f'delay{T}':make_case(n,88000+seed,T) for T in (24,96,256,1024,4096)}
    a['rules16']=stress_data(n,95096+seed,96,16)
    for w in (1,4,16,64):
        for gap in (0,256):a[f'rewrite{w}_gap{gap}']=make_case(n,190000+seed,1024,w,gap)
    for gap in (0,256):a[f'stable64_gap{gap}']=make_case(n,195000+seed,1024,64,gap,True)
    return a

def train_router(m,seed,steps=24):
    c=m.block.core
    for p in m.parameters():p.requires_grad_(False)
    c.router.requires_grad_(True);c.rate_logits.requires_grad_(True)
    opt=torch.optim.Adam([c.router,c.rate_logits],lr=.035);hist=[];start=time.process_time()
    m.train()
    for i in range(steps):
        T=96 if i%2==0 else 256;kind=(i//2)%6;w=(0,1,4,16,32,16)[kind];gap=(T//4 if (i//12)%2 else 0) if w else 0
        x,y=make_case(8,270000+seed*100+i,T,w,gap,kind==5)
        opt.zero_grad(set_to_none=True);p,_,aux=m(x);l=loss(p[:,-1],y,'triple');l.backward();assert all(torch.isfinite(v.grad).all() for v in (c.router,c.rate_logits));opt.step();hist.append(float(l.detach()))
    m.eval();return dict(steps=steps,train_n=steps*8,cpu_s=time.process_time()-start,loss=hist,router=c.router.tolist(),rates=c.rate_logits.sigmoid().tolist())

def native(m,mode):
    c=m.block.core
    if mode in ('original','amp'):
        c.memory_policy=0 if mode=='original' else 2;p=NativePlan(c,5,1,16);c.__class__=NativeISB
    else:
        p=MergePlan(c,5,1,16);c.__class__=NativeMerge
    c.native_plan=p;return p

@torch.no_grad()
def assess(m,x,y):
    ps=[];a_max=0.
    for xx in x.split(8):
        p,s,_=m(xx);assert torch.isfinite(p).all();ps.append(p[:,-1]);a_max=max(a_max,max(float(v.abs().max()) for v in s[2:-1]))
    p=torch.cat(ps);ok=torch.stack([a.argmax(-1) for a in p.split((4,7,5),-1)],-1)==y
    return {'n':len(y),'memory':int(ok[:,0].sum()),'sum':int(ok[:,1].sum()),'rules':int(ok[:,2].sum()),'joint':int(ok.all(-1).sum()),'max_associative':a_max}

def main(seed,steps,n):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);tests=heldout(seed,n);rows=[];out={'seed':seed,'n':n,'rows':rows};path=ROOT/f'results_{seed}.json'
    def save():path.write_text(json.dumps(out,indent=2))
    for mode in ('original','amp','dual_router','merge_init','merge_trained'):
        m=load(seed);c=m.block.core
        if mode not in ('original','amp'):merge_from(c,mode!='dual_router')
        if mode=='merge_trained':
            out['training']=train_router(m,seed,steps);torch.save(m.state_dict(),ROOT/'checkpoints'/f'svyaz_{seed}.pt');save();print('TRAIN',seed,out['training'],flush=True)
        with torch.no_grad():p=native(m,mode)
        for k,(x,y) in tests.items():
            r={'mode':mode,'case':k,**assess(m,x,y)};rows.append(r);save();print(seed,r,flush=True)
        p.close();del m
    print('DONE',seed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=24);p.add_argument('--n',type=int,default=64);a=p.parse_args();main(a.seed,a.steps,a.n)
