from experiment import *
from selective_model import *
import time,json

def train(seed):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    m=new_model(seed);m.eval();xs=[];rs=[];ys=[];ts=time.perf_counter()
    # Cache query features on independent, mixed training cases; inherited model frozen.
    with torch.no_grad():
        for i in range(24):
            T=(96,192,256,384)[i%4];w=(0,1,4,16,32,16)[(i//4)%6];gap=T//4 if w and i%2 else 0
            x,y=make_case(32,700000+seed*100+i,T,w,gap,((i//4)%6)==5)
            out,_,_,r=m.features(x);xs.append(out[:,-1]);rs.append(r[:,-1]);ys.append(y)
    a=torch.cat(xs)[:,None];r=torch.cat(rs)[:,None];y=torch.cat(ys);features_sec=time.perf_counter()-ts
    opt=torch.optim.Adam([*m.assoc_head.parameters(),m.read_mix],lr=.03);rng=torch.Generator().manual_seed(seed+13);hist=[];st=time.perf_counter()
    for ep in range(16):
        for ix in torch.randperm(len(y),generator=rng).split(64):
            opt.zero_grad(set_to_none=True);logits=m.combine(a[ix],r[ix],torch.ones(len(ix),1,1))[:,0,:4];l=F.cross_entropy(logits,y[ix,0]);l.backward();opt.step()
        with torch.no_grad():hist.append(float(F.cross_entropy(m.combine(a,r,torch.ones(len(y),1,1))[:,0,:4],y[:,0])))
    dur=time.perf_counter()-st
    state={'head':m.assoc_head.state_dict(),'mix':m.read_mix.detach(),'seed':seed};torch.save(state,ROOT/'checkpoints'/f'selective_{seed}.pt')
    out=dict(seed=seed,n=len(y),steps=16*12,feature_wall_s=features_sec,train_wall_s=dur,loss=hist,mix=float(m.read_mix.sigmoid()),params=133)
    (ROOT/f'train_{seed}.json').write_text(json.dumps(out,indent=2));print('TRAIN',out,flush=True)
    with torch.no_grad():
        for name,(x,y) in heldout(seed,64).items():
            print('HELDOUT',seed,name,assess(m,x,y),flush=True)
    m.base.block.core.native_plan.close()
if __name__=='__main__':
    import sys;train(int(sys.argv[1]))
