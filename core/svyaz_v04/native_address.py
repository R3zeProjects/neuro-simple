"""Frozen-model C++23 CPU backend. CPU AVX2 required, no native autograd.
Build: g++ -O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared native_merge.cpp -o libsvyaz.so
"""
import ctypes as C
from pathlib import Path
import torch
from torch.nn import functional as F
from svyaz import MergeCore,MergeState
from address_core import AddressCore
lib=C.CDLL(str(Path(__file__).with_name('libsvyaz_address.so')))
P=C.POINTER(C.c_float);PP=C.POINTER(P)
lib.plan_create.argtypes=[PP,C.c_int,C.c_int,C.c_int,C.c_int];lib.plan_create.restype=C.c_void_p
lib.plan_memory.argtypes=[C.c_void_p,C.c_float,C.c_int];lib.plan_memory.restype=None
lib.plan_merge.argtypes=[C.c_void_p,P,P,P,C.c_float,C.c_int];lib.plan_merge.restype=None
lib.plan_address.argtypes=[C.c_void_p,C.c_int,C.c_float,C.c_int,C.c_int];lib.plan_address.restype=None
lib.plan_destroy.argtypes=[C.c_void_p];lib.plan_bytes.argtypes=[C.c_void_p];lib.plan_bytes.restype=C.c_size_t
lib.plan_run.argtypes=[C.c_void_p,PP,PP,C.c_int,C.c_int,C.c_int];lib.plan_run.restype=None
lib.plan_run_last.argtypes=lib.plan_run.argtypes;lib.plan_run_last.restype=None
lib.activation_eval.argtypes=[C.c_void_p,P,P,P,C.c_int];lib.activation_eval.restype=None

def ptr(v):return C.cast(v.data_ptr(),P)
def pack(v):return (P*len(v))(*(ptr(t) for t in v))
class AddressPlan:
    def __init__(self,c,mode=1,simd=1,approx=0,rank=0,persistent=True):
        assert c.n==512 and c.ranges==[(96,144,10,13),(144,192,13,24)] and c.hip==(320,368) and c.bg==(368,400) and c.cb==(432,496) and c.dk==16 and c.dv==32 
        assert mode in range(6) and approx in (0,4,8,16,32) and rank in (0,4,8,12)
        self.address_config=(1 if c.read_route=='query' else 2,float(c.strength),int(c.compact_address),int(getattr(c,'fused_address',False)));self.basis=c.address_basis.detach().contiguous();self.basis_version=(c.address_basis.data_ptr(),c.address_basis._version);self.memory_config=(float(c.fast_decay),0);self.merge_config=(float(c.fixed_route),bool(c.heterogeneous));self.rates=[z.detach().contiguous() for z in (*c.rates(),c.router)];self.config=(mode,simd,approx,rank);self.persistent=persistent;self.handle=None
        if not 0<=c.fast_decay<=1 or (c.fixed_route!=-1 and not 0<=c.fixed_route<=1):raise ValueError('invalid plan configuration')
        if any(not torch.isfinite(v).all() for v in c.parameters()):raise ValueError('nonfinite weights')
        self.buffer_versions={name:(v.data_ptr(),v._version) for name,v in c.named_buffers() if name in ('mask','input_route','group')}
        self.versions={name:(p.data_ptr(),p._version) for name,p in c.named_parameters()};self.mask_version=c.mask._version
        self.input_weight=(c.input.weight*c.input_route).contiguous();self.gh=c.cells[0].gate.weight[:,3:].contiguous();self.empty=torch.empty(0)
        if rank:
            u,s,v=torch.linalg.svd(c.cells[1].ops,full_matrices=False);a=(u[:,:,:rank]*s[:,None,:rank]).contiguous();b=v[:,:rank,:].contiguous()
        else:a=b=self.empty
        self.params=[(c.w*c.mask).contiguous(),c.write_h,c.write_m,c.role_h,c.role_m,c.bg_gate.weight,c.read.weight,torch.zeros(48),c.prediction.weight,c.prediction.bias,c.correction.weight,c.cells[0].down.weight,c.cells[0].up.weight,self.gh,c.cells[1].ops,c.cells[1].bias,a,b]
        self.params=[p.detach().contiguous() for p in self.params]
        if persistent:self.handle=self.create()
        h=self.handle or self.create();self.plan_bytes=int(lib.plan_bytes(h));
        if not persistent:lib.plan_destroy(h)
        # Packed native plan owns a copy; avoid retaining a second dense masked W/factors in persistent mode.
        if persistent:self.params=None
    def create(self):
        h=lib.plan_create(pack(self.params),*self.config)
        if not h:raise MemoryError('native plan')
        lib.plan_memory(h,*self.memory_config);lib.plan_merge(h,*(ptr(z) for z in self.rates),*self.merge_config);lib.plan_address(h,*self.address_config)
        return h
    def close(self):
        if self.handle:lib.plan_destroy(self.handle);self.handle=None
    def __del__(self):self.close()
    def check(self,c):
        if (c.address_basis.data_ptr(),c.address_basis._version)!=self.basis_version or (1 if c.read_route=='query' else 2,float(c.strength),int(c.compact_address),int(getattr(c,'fused_address',False)))!=self.address_config:raise RuntimeError('stale address plan')
        if self.persistent and self.handle is None:raise RuntimeError('closed plan')
        if any((v.data_ptr(),v._version)!=self.buffer_versions[n] for n,v in c.named_buffers() if n in self.buffer_versions):raise RuntimeError('stale plan: buffer changed')
        if (float(c.fixed_route),bool(c.heterogeneous))!=self.merge_config or float(c.fast_decay)!=self.memory_config[0] or c.mask._version!=self.mask_version or any((p.data_ptr(),p._version)!=self.versions[n] for n,p in c.named_parameters()):raise RuntimeError('stale plan: rebuild after changing weights/mask')
    def run(self,inputs,outputs,b,t,started,last_only=False):
        h=self.handle or self.create()
        try:(lib.plan_run_last if last_only else lib.plan_run)(h,pack(inputs),pack(outputs),b,t,int(started))
        finally:
            if not self.persistent:lib.plan_destroy(h)

class NativeAddress(AddressCore):
    def forward(self,x,state=None):return self.forward_with_reads(x,state)[:4]
    def forward_with_reads(self,x,state=None,last_only=False):
        assert not torch.is_grad_enabled() and x.device.type=='cpu' and x.dtype==torch.float32
        p=self.native_plan;p.check(self);state=self.initial_state(x) if state is None else state;b,t,_=x.shape
        if x.ndim!=3 or x.shape[-1]!=24 or t<1 or b<1:raise ValueError('input shape')
        self.validate(x,state);h,m,mem,longmem,started=state
        if any(not torch.isfinite(z).all() for z in (x,h,m,mem,longmem)):raise ValueError('nonfinite input/state')
        if h.shape!=(b,512) or m.shape!=h.shape or mem.shape!=(b,16,32):raise ValueError('state shape')
        u=F.linear(x,p.input_weight,self.input.bias);gw=self.write(x);gr=self.role(x);key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=self.value(x).tanh();gate=self.mem_gate(x)+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9]);cell=self.cells[0];c=x[:,:,10:13]
        inp=cell.inp(c);sel=cell.selector(c).softmax(-1);g0=F.linear(c,cell.gate.weight[:,:3],cell.gate.bias);initial,op=self.cells[1].prepare(x[:,:,13:24]);inputs=[z.contiguous() for z in (x,u,gw,gr,key,val,gate,inp,sel,g0,initial,op,h,m,mem,longmem,self.address(x) if not (self.compact_address and getattr(self,'fused_address',False)) else p.empty)]
        hs=x.new_empty(b,1 if last_only else t,512);h1=x.new_empty(b,512);m1=x.new_empty(b,512);a1=x.new_empty(b,16,32);al1=x.new_empty(b,4 if self.compact_address else 16,32);aux=x.new_empty(());stat=x.new_empty(())
        lr=x.new_empty(b,1 if last_only else t,32);p.run(inputs,[hs,h1,m1,a1,aux,stat,al1,lr],b,t,bool(started),last_only);self.last_edge_ops=float(stat)
        logits=torch.cat((self.output(hs),*(head(hs[:,:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),-1)
        return hs,logits,MergeState(h1,m1,a1,al1,torch.ones_like(started)),aux,lr
