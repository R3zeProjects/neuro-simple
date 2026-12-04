"""Inference-only experiment. Preserve all BPCN dynamics except W*h.
Cache last transmitted h per sample/source and its linear contribution.
Native CPU kernels compiled by Numba. No quantization of stored h or m.
"""
import numpy as np
import torch
from torch.nn import functional as F
from isb import FullISB, State
from optimize import Transition
from numba import njit

@njit(cache=True)
def full_sparse(h, ptr, dst, weight, out, ref):
    b,n=h.shape
    for i in range(b):
        for j in range(n):
            out[i,j]=0.
        for j in range(n):
            v=h[i,j];ref[i,j]=v
            for e in range(ptr[j],ptr[j+1]):
                out[i,dst[e]]+=weight[e]*v
    return b*n,b*len(weight)

@njit(cache=True)
def update_sparse(h, ptr, dst, weight, out, ref, eps):
    b,n=h.shape;changed=0;edges=0
    for i in range(b):
        for j in range(n):
            v=h[i,j];d=v-ref[i,j]
            if abs(d)>eps[j]:
                ref[i,j]=v;changed+=1;edges+=ptr[j+1]-ptr[j]
                for e in range(ptr[j],ptr[j+1]):
                    out[i,dst[e]]+=weight[e]*d
    return changed,edges

class Recurrence:
    def __init__(self, core, mode, eps=0., refresh=32):
        assert mode in ('sparse','lazy') and refresh>0
        self.mode=mode;self.refresh=refresh
        with torch.no_grad():
            w=(core.w*core.mask).detach().cpu().numpy()
            mask=core.mask.detach().cpu().numpy().T
        src,dst=np.nonzero(mask)
        self.ptr=np.r_[0,np.cumsum(np.bincount(src,minlength=core.n))].astype(np.int32)
        self.dst=dst.astype(np.int32);self.weight=np.ascontiguousarray(w[dst,src],dtype=np.float32)
        self.eps=np.full(core.n,eps,np.float32)
        # Preserve all transmitted FPN states exactly, including ACC updates.
        for a,z,_,_ in core.ranges:self.eps[a:z]=0
        self.total=0;self.sent=0;self.all_edges=0;self.done_edges=0;self.refresh_count=0
    def begin(self,h):
        assert h.device.type=='cpu' and h.dtype==torch.float32 and not torch.is_grad_enabled()
        self.out=np.zeros(tuple(h.shape),np.float32);self.ref=np.empty_like(self.out);self.tout=torch.from_numpy(self.out)
    def step(self,h,j):
        v=h.detach().numpy();b,n=v.shape
        if self.mode=='sparse' or j%self.refresh==0:
            c,e=full_sparse(v,self.ptr,self.dst,self.weight,self.out,self.ref);self.refresh_count+=1
        else:c,e=update_sparse(v,self.ptr,self.dst,self.weight,self.out,self.ref,self.eps)
        self.total+=b*n;self.sent+=c;self.all_edges+=b*len(self.weight);self.done_edges+=e
        return self.tout
    def reset_stats(self):self.total=self.sent=self.all_edges=self.done_edges=self.refresh_count=0
    def stats(self):
        return dict(neuron_skipped=1-self.sent/max(1,self.total),edge_skipped=1-self.done_edges/max(1,self.all_edges),total_neuron_checks=self.total,active_edge_ops=self.done_edges,all_edge_ops=self.all_edges,full_refreshes=self.refresh_count)

class LazyISB(FullISB):
    """Attach recurrence after loading trained weights; fixed-weight CPU inference only."""
    def forward(self,x,state=None):
        if x.ndim!=3 or x.shape[-1]!=24 or x.shape[1]<1:raise ValueError('expected [B,T,24], T>=1')
        state=self.initial_state(x) if state is None else state
        h,m,mem,started=state;b,t,_=x.shape
        if h.shape!=(b,self.n) or m.shape!=h.shape or mem.shape!=(b,self.dk,self.dv):raise ValueError('state shape')
        w=self.w*self.mask
        self.recurrence.begin(h)
        u=F.linear(x,self.input.weight*self.input_route,self.input.bias)
        gw=self.write(x);gr=self.role(x)
        key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=torch.tanh(self.value(x))
        gate=self.mem_gate(x)+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9])
        aux=x.new_zeros(());h0,h1=self.hip;b0,b1=self.bg;c0,c1=self.cb
        prepared=[]
        for q,(a,end,i0,i1) in enumerate(self.ranges):
            c=x[:,:,i0:i1];cell=self.cells[q]
            if isinstance(cell,Transition):prepared.append(cell.prepare(c))
            else:prepared.append((cell.inp(c),cell.selector(c).softmax(-1),F.linear(c,cell.gate.weight[:,:c.shape[-1]],cell.gate.bias),cell.gate.weight[:,c.shape[-1]:]))
        hs=[]
        for j in range(t):
            drive=u[:,j]+self.recurrence.step(h,j)+.5*m
            k=key[:,j];g=torch.sigmoid(gate[:,j]+self.bg_gate(h[:,b0:b1]));old=torch.bmm(k[:,None,:],mem).squeeze(1)
            mem=self.fast_decay*mem+g[:,:,None]*k[:,:,None]*(val[:,j]-old)[:,None,:]
            drive=drive+F.pad(self.read(old),(h0,self.n-h1))
            err=x[:,j]-self.prediction(h[:,c0:c1]);use=started.to(x.dtype) if j==0 else 1.
            aux=aux+use*err.square().mean();drive=drive+use*F.pad(self.correction(err),(c0,self.n-c1))
            z=.25*h+.75*torch.tanh(drive);gg=torch.sigmoid(gw[:,j]+self.write_h*h+self.write_m*m);r=torch.sigmoid(gr[:,j]+self.role_h*h+self.role_m*m)
            mnew=(1-gg)*m+gg*z;hnew=r*z+(1-r)*mnew
            parts=[];mp=[];last=0
            for q,(a,end,i0,i1) in enumerate(self.ranges):
                event=x[:,j,11:12] if q==0 else torch.maximum(x[:,j,21:22],x[:,j,22:23]);prev=h[:,a:end];cell=self.cells[q]
                if isinstance(cell,Transition):
                    initial,op=prepared[q];work=cell.step(prev,initial[:,j],op[:,j],x[:,j,22:23]>0)
                else:
                    inp,weights,gate0,gh=prepared[q]
                    delta=(cell.up(cell.down(prev)).reshape(b,cell.experts,cell.d)*weights[:,j,:,None]).sum(1)
                    candidate=torch.tanh(inp[:,j]+delta+drive[:,a:end]);g=torch.sigmoid(gate0[:,j]+F.linear(prev,gh));work=prev+g*(candidate-prev)
                memory=(1-gg[:,a:end])*m[:,a:end]+gg[:,a:end]*work
                parts.extend((hnew[:,last:a],prev+event*(work-prev)));mp.extend((mnew[:,last:a],m[:,a:end]+event*(memory-m[:,a:end])));last=end
            h=torch.cat((*parts,hnew[:,last:]),1);m=torch.cat((*mp,mnew[:,last:]),1);hs.append(h)
        hs=torch.stack(hs,1)
        logits=torch.cat((self.output(hs),*(head(hs[:,:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),-1)
        return hs,logits,State(h,m,mem,torch.ones_like(started)),aux

def attach(model, mode, eps=0., refresh=32):
    core=model.blocks['3'].core
    core.__class__=LazyISB
    core.recurrence=Recurrence(core,mode,eps,refresh)
    return core.recurrence

def detach(model):
    core=model.blocks['3'].core
    if isinstance(core,LazyISB):
        del core.recurrence;core.__class__=FullISB
