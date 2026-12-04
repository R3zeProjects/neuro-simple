"""Separate sparse scaling smoke test, not the full v0.2 benchmark.
Uses SciPy CSR for matmul and sampled edge gradients in Numba, with no N^2 masks.
Checks exact quotas, two growth/pruning events, finite loss and gradient parity.
"""
import json,time,platform,resource
from pathlib import Path
import numpy as np
import scipy, scipy.sparse as sp
import numba
import torch
from torch import nn
from torch.nn import functional as F
from benchmark import dataset

@numba.njit(fastmath=True,cache=True)
def edgegrad(rows,cols,gt,xt):
    out=np.empty(len(rows),np.float32)
    for e in range(len(rows)):
        a=np.float32(0.)
        for b in range(gt.shape[1]):a+=gt[rows[e],b]*xt[cols[e],b]
        out[e]=a
    return out

class SparseLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,w,rows,cols,n):
        r=rows.numpy();c=cols.numpy();a=sp.csr_matrix((w.detach().numpy(),(r,c)),shape=(n,n))
        ctx.a=a;ctx.save_for_backward(h,rows,cols)
        return torch.from_numpy(a.dot(h.detach().numpy().T).T.copy())
    @staticmethod
    def backward(ctx,g):
        h,rows,cols=ctx.saved_tensors;gt=np.ascontiguousarray(g.detach().numpy().T);xt=np.ascontiguousarray(h.detach().numpy().T)
        dh=ctx.a.T.dot(gt).T.copy();dw=edgegrad(rows.numpy(),cols.numpy(),gt,xt)
        return torch.from_numpy(dh),torch.from_numpy(dw),None,None,None

def check_parity():
    torch.manual_seed(8);n=17;r=torch.tensor([0,1,2,2,3,8,10,16]);c=torch.tensor([2,3,4,5,7,5,12,0]);w=torch.randn(len(r),requires_grad=True);h=torch.randn(5,n,requires_grad=True)
    g=torch.randn_like(h);y=SparseLinear.apply(h,w,r,c,n);gr=torch.autograd.grad(y,(h,w),g)
    dense=torch.zeros(n,n).index_put((r,c),w);y2=F.linear(h,dense);gd=torch.autograd.grad(y2,(h,w),g)
    err=[float((a-b).abs().max().detach()) for a,b in [(y,y2),*zip(gr,gd)]];assert max(err)<1e-5,err
    return err

def quotas(n,k):
    total=n*k;near=round(.7*total);return near,total-near

def local_mask(ids,n):return (ids//n)//(n//4)==(ids%n)//(n//4)

def new_ids(n,need,local,excluded,rng):
    # Rejection sampling; no dense candidate matrix. For these sparse regimes
    # acceptance is high. Draw oversampled unique IDs and retain random order.
    picked=[];used=set(excluded);group=n//4
    while len(picked)<need:
        count=max(64,2*(need-len(picked)))
        r=rng.integers(0,n,count);g=r//group
        if local:c=g*group+rng.integers(0,group,count)
        else:c=((g+rng.integers(1,4,count))%4)*group+rng.integers(0,group,count)
        for a,b in zip(r,c):
            z=int(a*n+b)
            if a!=b and z not in used:
                used.add(z);picked.append(z)
                if len(picked)==need:break
    return np.asarray(picked,dtype=np.int64)

class Cell(nn.Module):
    def __init__(self,n,seed):
        super().__init__();self.n=n;self.rng=np.random.default_rng(seed);self.input=nn.Linear(3,n);self.output=nn.Linear(n,7)
        self.register_buffer('beta',torch.exp(torch.linspace(np.log(.025),np.log(.25),n)))
        nodes=np.arange(n);g=n//4;self.protected=set((nodes*n+(nodes//g*g+(nodes-1)%g)).tolist())
        a,b=quotas(n,16);p=np.asarray(sorted(self.protected));ids=np.sort(np.r_[p,new_ids(n,a-n,True,p,self.rng),new_ids(n,b,False,p,self.rng)])
        fan=np.bincount(ids//n,minlength=n);w=self.rng.normal(size=len(ids)).astype(np.float32)/np.sqrt(fan[ids//n]).astype(np.float32)
        self.set_edges(ids,w);self.validate(16)
    def set_edges(self,ids,weights):
        self.ids=ids;self.rows=torch.from_numpy(ids//self.n);self.cols=torch.from_numpy(ids%self.n);self.w=nn.Parameter(torch.from_numpy(weights.copy()))
    def forward(self,x):
        h=x.new_zeros((len(x),self.n));s=torch.zeros_like(h);u=self.input(x)
        for t in range(x.shape[1]):
            h=.25*h+.75*torch.tanh(u[:,t]+SparseLinear.apply(h,self.w,self.rows,self.cols,self.n)+.5*s)
            s=(1-self.beta)*s+self.beta*h
        return self.output(h)
    def validate(self,k):
        n=self.n;ids=self.ids;near=int(local_mask(ids,n).sum());assert (near,len(ids)-near)==quotas(n,k);assert len(set(ids))==len(ids);assert np.all(ids//n!=ids%n);assert self.protected.issubset(set(ids));assert np.all(np.bincount(ids//n,minlength=n)>0);assert np.all(np.bincount(ids%n,minlength=n)>0);assert torch.isfinite(self.w).all()
    def resize(self,k,x,y):
        # Candidate edges are sampled, not all N^2 dormant pairs. Evaluate actual
        # candidate gradient in a zero-weight expansion, then prune and rank.
        n=self.n;old=self.ids.copy();oldw=self.w.detach().numpy().copy();oldlocal=local_mask(old,n);targets=quotas(n,k)
        candidates=[]
        for local,target in zip((True,False),targets):
            count=int((oldlocal==local).sum());grow=max(0,target-count)+round(.05*min(count,target))
            candidates.append(new_ids(n,2*grow,local,old,self.rng))
        cand=np.concatenate(candidates);allids=np.r_[old,cand];self.set_edges(allids,np.r_[oldw,np.zeros(len(cand),np.float32)])
        loss=F.cross_entropy(self(x),y);grad=torch.autograd.grad(loss,self.w)[0].detach().numpy();assert np.isfinite(grad).all()
        keep=np.ones(len(old),bool);born=[];cl=local_mask(cand,n)
        for local,target in zip((True,False),targets):
            reg=(oldlocal==local);count=int(reg.sum());pool=np.flatnonzero(reg & ~np.isin(old,np.asarray(sorted(self.protected))))
            drop=max(0,count-target)+round(.05*min(count,target));grow=target-count+drop
            if drop:keep[pool[np.argsort(np.abs(oldw[pool]))[:drop]]]=False
            if grow:
                cp=np.flatnonzero(cl==local);born.append(cand[cp[np.argsort(-np.abs(grad[len(old)+cp]))[:grow]]])
        born=np.concatenate(born);ids=np.r_[old[keep],born];weights=np.r_[oldw[keep],np.zeros(len(born),np.float32)];order=np.argsort(ids)
        self.set_edges(ids[order],weights[order]);self.validate(k)
        assert len(old)+len(born)-int((~keep).sum())==len(ids)
        return {'born':len(born),'removed':int((~keep).sum()),'active':len(ids),'candidates':len(cand)}

def main():
    torch.set_num_threads(1);torch.manual_seed(11);errors=check_parity();results=[];out=Path(__file__).with_name('results_scale_probe.json');print('parity',errors,flush=True)
    x,y=dataset('sum',32,20261,24);xt,yt=dataset('sum',128,20286,24)
    for n in (512,1024,2048,4096):
        torch.manual_seed(11);m=Cell(n,11);start=time.process_time();hist=[];events=[]
        # Three stages, two batches per stage. Optimizer restarts on topology
        # replacement: intentionally a structural smoke test, not quality evidence.
        for stage,k in enumerate((16,48,32)):
            if stage:events.append(m.resize(k,x[:16],y[:16]))
            opt=torch.optim.Adam(m.parameters(),lr=.003)
            for xx,yy in zip(x.split(16),y.split(16)):
                opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(xx),yy);loss.backward();assert all(torch.isfinite(p.grad).all() for p in m.parameters());torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();hist.append(float(loss.detach()));m.validate(k)
        train=time.process_time()-start
        with torch.no_grad():
            a=time.process_time();pred=torch.cat([m(b) for b in xt.split(16)]);ms=(time.process_time()-a)/8*1000
            acc=float((pred.argmax(1)==yt).float().mean())
        r={'n':n,'initial_edges':n*16,'peak_edges':n*48,'final_edges':len(m.ids),'local_edges':int(local_mask(m.ids,n).sum()),'events':events,'losses':hist,'cpu_s':train,'batch16_inference_ms':ms,'accuracy_smoke_only':acc,'allocated_parameters':sum(p.numel() for p in m.parameters()),'edge_array_bytes':m.ids.nbytes+m.rows.numel()*m.rows.element_size()+m.cols.numel()*m.cols.element_size()+m.w.numel()*m.w.element_size(),'process_peak_rss_kib_cumulative':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        results.append(r);print(r,flush=True);out.write_text(json.dumps({'parity_max_abs':errors,'environment':{'torch':torch.__version__,'scipy':scipy.__version__,'numba':numba.__version__,'platform':platform.platform()},'results':results},indent=2))
if __name__=='__main__':main()
