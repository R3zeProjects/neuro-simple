"""Frozen-model C++23 CPU backend. CPU AVX2 required, no native autograd.
Build: g++ -O3 -std=c++23 -mavx2 -mfma -ffp-contract=off -fPIC -shared native.cpp -o libbpcn_native512.so
"""
import ctypes as C
from pathlib import Path
import torch
from torch.nn import functional as F
from isb import FullISB,State
lib=C.CDLL(str(Path(__file__).with_name('libbpcn_native512.so')))
P=C.POINTER(C.c_float);PP=C.POINTER(P)
lib.plan_create.argtypes=[PP,C.c_int,C.c_int,C.c_int,C.c_int];lib.plan_create.restype=C.c_void_p
lib.plan_memory.argtypes=[C.c_void_p,C.c_float,C.c_int];lib.plan_memory.restype=None
lib.plan_destroy.argtypes=[C.c_void_p];lib.plan_bytes.argtypes=[C.c_void_p];lib.plan_bytes.restype=C.c_size_t
lib.plan_run.argtypes=[C.c_void_p,PP,PP,C.c_int,C.c_int,C.c_int];lib.plan_run.restype=None
lib.plan_run_last.argtypes=lib.plan_run.argtypes;lib.plan_run_last.restype=None
lib.activation_eval.argtypes=[C.c_void_p,P,P,P,C.c_int];lib.activation_eval.restype=None

def ptr(v):return C.cast(v.data_ptr(),P)
def pack(v):return (P*len(v))(*(ptr(t) for t in v))
class NativePlan:
    def __init__(self,c,mode=1,simd=1,approx=0,rank=0,persistent=True):
        assert c.n==512 and c.ranges==[(96,144,10,13),(144,192,13,24)] and c.hip==(320,368) and c.bg==(368,400) and c.cb==(432,496) and c.dk==16 and c.dv==32 
        assert mode in range(6) and approx in (0,4,8,16,32) and rank in (0,4,8,12)
        self.memory_config=(float(c.fast_decay),int(getattr(c,"memory_policy",0)));self.config=(mode,simd,approx,rank);self.persistent=persistent;self.handle=None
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
        lib.plan_memory(h,*self.memory_config)
        return h
    def close(self):
        if self.handle:lib.plan_destroy(self.handle);self.handle=None
    def __del__(self):self.close()
    def check(self,c):
        if c.mask._version!=self.mask_version or any((p.data_ptr(),p._version)!=self.versions[n] for n,p in c.named_parameters()):raise RuntimeError('stale plan: rebuild after changing weights/mask')
    def run(self,inputs,outputs,b,t,started,last_only=False):
        h=self.handle or self.create()
        try:(lib.plan_run_last if last_only else lib.plan_run)(h,pack(inputs),pack(outputs),b,t,int(started))
        finally:
            if not self.persistent:lib.plan_destroy(h)

class NativeISB(FullISB):
    def forward(self,x,state=None,last_only=False):
        assert not torch.is_grad_enabled() and x.device.type=='cpu' and x.dtype==torch.float32
        p=self.native_plan;p.check(self);state=self.initial_state(x) if state is None else state;b,t,_=x.shape
        if x.ndim!=3 or x.shape[-1]!=24 or t<1 or b<1:raise ValueError('input shape')
        h,m,mem,started=state
        if h.shape!=(b,512) or m.shape!=h.shape or mem.shape!=(b,16,32):raise ValueError('state shape')
        u=F.linear(x,p.input_weight,self.input.bias);gw=self.write(x);gr=self.role(x);key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=self.value(x).tanh();gate=self.mem_gate(x)+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9]);cell=self.cells[0];c=x[:,:,10:13]
        inp=cell.inp(c);sel=cell.selector(c).softmax(-1);g0=F.linear(c,cell.gate.weight[:,:3],cell.gate.bias);initial,op=self.cells[1].prepare(x[:,:,13:24]);inputs=[z.contiguous() for z in (x,u,gw,gr,key,val,gate,inp,sel,g0,initial,op,h,m,mem)]
        hs=x.new_empty(b,1 if last_only else t,512);h1=x.new_empty(b,512);m1=x.new_empty(b,512);a1=x.new_empty(b,16,32);aux=x.new_empty(());stat=x.new_empty(())
        p.run(inputs,[hs,h1,m1,a1,aux,stat],b,t,bool(started),last_only);self.last_edge_ops=float(stat)
        logits=torch.cat((self.output(hs),*(head(hs[:,:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),-1)
        return hs,logits,State(h1,m1,a1,torch.ones_like(started)),aux
