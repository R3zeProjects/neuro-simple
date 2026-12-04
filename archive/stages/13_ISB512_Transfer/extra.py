"""Independent compression and training-memory experiments; no edits to checkpoint files."""
import copy,json,time,statistics,os
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F
from isb import Model
from brain import get_data
from optimize import stress_data
from benchmark import init
from lab import quality,measure

def fake_quant(m,bits):
    # Per-output row symmetric, integer values then reconstruct FP32; no integer kernel claimed.
    total=0;rows=0;params=0;levels=2**(bits-1)-1
    for p in m.parameters():
        if p.ndim<2:continue
        z=p.flatten(0,-2);scale=z.abs().amax(-1,keepdim=True).clamp_min(1e-12)/levels
        p.copy_((torch.round(z/scale).clamp(-levels,levels)*scale).reshape_as(p));total+=p.numel();rows+=len(z)
    return dict(quantized_weights=total,scale_rows=rows,estimated_storage_bytes=(total*bits+7)//8+rows*4+(sum(p.numel() for p in m.parameters())-total)*4)

def lowrank(m,rank):
    w=m.blocks['3'].core.cells[1].ops;u,s,v=torch.linalg.svd(w,full_matrices=False);err=(s[...,rank:]**2).sum().sqrt()/s.square().sum().sqrt();w.copy_((u[...,:rank]*s[:,None,:rank])@v[:,:rank]);return dict(relative_weight_error=float(err),original_weights=w.numel(),factor_weights=w.shape[0]*rank*(w.shape[1]+w.shape[2]))

def grad_case(m,x,y,use_cp):
    m.zero_grad(set_to_none=True);records=[]
    def pack(t):records.append((t.numel()*t.element_size(),t.untyped_storage().data_ptr(),t.untyped_storage().nbytes()));return t
    a=time.process_time_ns()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        def fn(inp):p,_,aux=m(inp);return p,aux
        out,aux=checkpoint(fn,x,use_reentrant=False) if use_cp else fn(x)
        # Intermediate training labels omitted intentionally; compare identical final loss and auxiliary loss.
        loss=sum(F.cross_entropy(v,y[:,i]) for i,v in enumerate(out[:,-1].split((4,7,5),-1)))+.05*aux
    loss.backward();dt=(time.process_time_ns()-a)/1e6
    return dict(ms=dt,save_bytes=sum(v[0] for v in records),unique_storage_bytes=sum(dict((v[1],v[2]) for v in records).values()),loss=float(loss.detach()),out=out.detach(),grad={n:p.grad.detach().clone() for n,p in m.named_parameters() if p.grad is not None})

def main():
    init();torch.set_num_interop_threads(1);results=[];train=[]
    for seed in (11,22):
        torch.manual_seed(seed);base=Model('A256',seed);base.load_state_dict(torch.load(f'weights_{seed}.pt',weights_only=True));base.eval()
        cases={'24':get_data('triple',384,51024,24),'96':get_data('triple',384,51096,96),'96_16':stress_data(384,95096,96,16)}
        with torch.no_grad():
            ref={k:torch.cat([base(z)[0] for z in x.split(128)]) for k,(x,y) in cases.items()}
            for mode in ('int8_fake','int4_fake','op_rank4','op_rank8','op_rank12','op_rank16','no_bias'):
                m=copy.deepcopy(base);extra={}
                if mode.startswith('int'):extra=fake_quant(m,int(mode[3]))
                elif mode.startswith('op_rank'):extra=lowrank(m,int(mode[7:]))
                else:
                    for n,p in m.named_parameters():
                        if n.endswith('bias'):p.zero_()
                q={}
                for k,(x,y) in cases.items():
                    a=torch.cat([m(z)[0] for z in x.split(128)]);assert torch.isfinite(a).all();q[k]=quality(a,ref[k],y)
                results.append(dict(mode=mode,seed=seed,quality=q,extra=extra));print('compression',seed,mode,round(q['96']['joint']*100,2),round(q['96_16']['joint']*100,2),flush=True)
        for length in (24,96):
            x,y=cases[str(length)];x=x[:16].clone();y=y[:16]
            # warmup then three alternating comparisons, same trained weights and loss
            grad_case(base,x,y,False);grad_case(base,x,y,True);runs=[[],[]]
            for repeat in range(3):
                for i in (range(2) if repeat%2==0 else (1,0)):
                    r=grad_case(base,x,y,bool(i));runs[i].append(r)
            a,b=runs[0][-1],runs[1][-1];assert set(a['grad'])==set(b['grad']);gerr=max(float((a['grad'][n]-b['grad'][n]).abs().max()) for n in a['grad']);assert gerr<1e-5
            def summary(rs):return {k:statistics.median(v[k] for v in rs) for k in ('ms','save_bytes','unique_storage_bytes','loss')}
            train.append(dict(seed=seed,length=length,batch=16,original=summary(runs[0]),checkpoint=summary(runs[1]),max_grad_error=gerr,max_output_error=float((a['out']-b['out']).abs().max())));print('train',train[-1],flush=True)
        Path('extra_results.json').write_text(json.dumps(dict(compression=results,training=train),indent=2))
if __name__=='__main__':main()
