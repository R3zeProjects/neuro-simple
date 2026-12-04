from experiment import *
from group_model import *
import time,json

def train(seed):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);m=load_group(seed,trained=False);m.eval();xs=[];rs=[];ss=[];us=[];ys=[];qs=[];ts=time.perf_counter()
    with torch.no_grad():
        # Equal examples per length; mix delayed, overwrite and genuine longer operator chains.
        for i in range(32):
            T=(96,192,256,384)[i%4];kind=(i//4)%8;w=(0,1,4,16,32,16,0,0)[kind];gap=T//4 if w and i%2 else 0
            if kind>=6:x,y=stress_data(32,810000+seed*100+i,T,16 if kind==6 else 64)
            else:x,y=make_case(32,810000+seed*100+i,T,w,gap,kind==5)
            out,_,_,r,s,u=m.group_features(x);xs.append(out[:,-1]);rs.append(r[:,-1]);ss.append(s[:,-1]);us.append(u[:,-1]);ys.append(y);qs.append(x[:,-1])
    a,r,s,u,y,q=(torch.cat(v) for v in (xs,rs,ss,us,ys,qs));a=a[:,None];r=r[:,None];s=s[:,None];u=u[:,None];q=q[:,None];features_sec=time.perf_counter()-ts
    params=[*m.sum_head.parameters(),*m.rule_head.parameters(),m.fpn_mix];opt=torch.optim.Adam(params,lr=.02);rng=torch.Generator().manual_seed(seed+21);hist=[];st=time.perf_counter()
    m.assoc_head.requires_grad_(False);m.read_mix.requires_grad_(False)
    for ep in range(24):
        for ix in torch.randperm(len(y),generator=rng).split(64):
            opt.zero_grad(set_to_none=True);lgt=m.group_combine(a[ix],r[ix],s[ix],u[ix],q[ix])[:,0];l=(F.cross_entropy(lgt[:,4:11],y[ix,1])+F.cross_entropy(lgt[:,11:16],y[ix,2]))/2;l.backward();opt.step()
        with torch.no_grad():
            lgt=m.group_combine(a,r,s,u,q)[:,0];hist.append([float(F.cross_entropy(lgt[:,4:11],y[:,1])),float(F.cross_entropy(lgt[:,11:16],y[:,2]))])
    dur=time.perf_counter()-st
    torch.save(dict(sum=m.sum_head.state_dict(),rules=m.rule_head.state_dict(),mix=m.fpn_mix.detach()),ROOT/'checkpoints'/f'group_{seed}.pt')
    out=dict(seed=seed,n=len(y),steps=24*16,feature_wall_s=features_sec,train_wall_s=dur,loss=hist,mix=m.fpn_mix.detach().sigmoid().tolist(),params=sum(p.numel() for p in params))
    (ROOT/f'group_train_{seed}.json').write_text(json.dumps(out,indent=2));print('TRAIN',out,flush=True)
    with torch.no_grad():
        for name,(x,y) in heldout(seed,64).items():print('HELDOUT',seed,name,assess(m,x,y),flush=True)
    m.base.block.core.native_plan.close()
if __name__=='__main__':
    import sys;train(int(sys.argv[1]))
