"""Continue the isolated ACC operator on real marked sequences, with intermediate supervision.
Only operator parameters and two rule readouts change; no arithmetic formula enters forward.
"""
from group_model import *
from experiment import make_case,heldout,assess
from optimize import stress_data
from compute import intermediate
import time,json

def load_final(seed,native=True,compact=False,fused=False):
    m=load_group(seed,native=False);c=m.base.block.core
    sd=torch.load(ROOT/'checkpoints'/f'operator_{seed}.pt',weights_only=True)
    c.compact_address=bool(compact);c.fused_address=bool(fused);c.cells[1].load_state_dict(sd['cell']);c.heads[1].load_state_dict(sd['core_head']);m.rule_head.load_state_dict(sd['rule_head']);m.fpn_mix.data.copy_(sd['mix'])
    if native:
        p=AddressPlan(c,5,1,16);c.native_plan=p;c.__class__=NativeAddress
    return m.eval()

def cache(m,seed,count):
    r=[];b=m.base;d=b.embed.out_features
    with torch.no_grad():
        for i in range(count):
            T,ops=((24,4),(96,16),(192,32),(384,64),(384,128),(96,4))[i%6]
            x,y=stress_data(64,840000+seed*100+i,T,ops)
            pos=torch.arange(T,dtype=x.dtype)[:,None];freq=torch.exp(-torch.arange(0,d,2,dtype=x.dtype)*(9.21034/d));pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2)
            h=b.embed(x)+.1*pe
            for layer in b.layers:h=layer(h,tl.WIN)
            inp=x+.25*b.block.encode(h).tanh()*b.block.data_mask
            # Compact only actual marked operator inputs. Initialization always at t0.
            mask=x[:,:,21]>0;idx=torch.where(mask,torch.arange(T)[None,:],T).sort(1).values[:,:ops]
            rows=torch.arange(len(x))[:,None];op=inp[rows,idx,18:21];_,rt=intermediate(x,y);labels=torch.cat((rt[:,0:1],rt[rows,idx]),1)
            r.append((inp[:,0,13:18].contiguous(),op.contiguous(),labels.contiguous()))
    return r

def train(seed):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);m=load_group(seed,native=False);c=m.base.block.core;cell=c.cells[1];t=time.perf_counter();data=cache(m,seed,24);feature_s=time.perf_counter()-t
    for p in m.parameters():p.requires_grad_(False)
    for mod in (cell,c.heads[1],m.rule_head):mod.requires_grad_(True)
    params=[p for p in m.parameters() if p.requires_grad];ref=[p.detach().clone() for p in cell.parameters()];opt=torch.optim.Adam(params,lr=.0008);rng=torch.Generator().manual_seed(seed+4102);hist=[];t=time.perf_counter()
    for ep in range(10):
        total=0
        for k in torch.randperm(len(data),generator=rng).tolist():
            init,ops,ys=data[k];opt.zero_grad(set_to_none=True);h=cell.start(init).tanh();states=[h]
            for i in range(ops.shape[1]):
                h=cell.step(h,h,ops[:,i],torch.zeros(len(h),1,dtype=torch.bool));states.append(h)
                if (i+1)%16==0:h=h.detach()
            states=torch.stack(states,1);a=c.heads[1](states);b=m.rule_head(states)
            l=.5*(F.cross_entropy(a.flatten(0,1),ys.flatten())+F.cross_entropy(b.flatten(0,1),ys.flatten()))+ .02*sum((p-r).square().mean() for p,r in zip(cell.parameters(),ref));l.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step();total+=float(l.detach())
        hist.append(total/len(data));print('EPOCH',seed,ep+1,hist[-1],flush=True)
    # The explicit rule query receives predominantly specialized operator readout.
    mix=m.fpn_mix.detach().clone();mix[1]=-5.;m.fpn_mix.data.copy_(mix)
    torch.save(dict(cell=cell.state_dict(),core_head=c.heads[1].state_dict(),rule_head=m.rule_head.state_dict(),mix=mix),ROOT/'checkpoints'/f'operator_{seed}.pt')
    out=dict(seed=seed,n=sum(len(v[0]) for v in data),steps=len(data)*10,feature_wall_s=feature_s,train_wall_s=time.perf_counter()-t,loss=hist,trained_params=sum(p.numel() for p in params))
    (ROOT/f'operator_train_{seed}.json').write_text(json.dumps(out,indent=2));print('TRAIN',out,flush=True)
    with torch.no_grad():
        p=AddressPlan(c,5,1,16);c.native_plan=p;c.__class__=NativeAddress
        # A separate validation stream; not used in training.
        for T,op in ((24,4),(96,16),(384,64),(384,128)):
            x,y=stress_data(64,890000+seed,T,op);print('VALID',seed,T,op,assess(m,x,y),flush=True)
        for T,w,g,st in ((4096,0,0,False),(1024,64,0,False),(1024,64,256,False),(1024,64,0,True)):
            x,y=make_case(64,890001+seed,T,w,g,st);print('VALID',seed,T,w,g,st,assess(m,x,y),flush=True)
        p.close()
if __name__=='__main__':
    import sys;train(int(sys.argv[1]))
