import ctypes as C,json,time,statistics
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.autograd.function import once_differentiable
from isb import FullISB,State,Model
from optimize import Transition,stress_data
from compute import intermediate
from brain import get_data,loss
from benchmark import init
from native_backend import P,ptr
lib=C.CDLL(str(Path(__file__).resolve().parent.parent/'BPCN_512_Transfer_Lab'/'libbpcn_train.so'))
lib.cell_forward.argtypes=[P]*15+[C.c_int,C.c_int];lib.cell_forward.restype=None
lib.cell_backward.argtypes=[P]*23+[C.c_int,C.c_int];lib.cell_backward.restype=None
class FusedState(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,m,d,gw,gr,wh,wm,rh,rm):
        h,m,d,gw,gr,wh,wm,rh,rm=[v.contiguous() for v in (h,m,d,gw,gr,wh,wm,rh,rm)];b,n=h.shape
        hn,mn,g,z,r,th=[torch.empty_like(h) for _ in range(6)]
        lib.cell_forward(*(ptr(v) for v in (h,m,d,gw,gr,wh,wm,rh,rm,hn,mn,g,z,r,th)),b,n)
        ctx.save_for_backward(h,m,wh,wm,rh,rm,mn,g,z,r,th)
        return hn,mn,g
    @staticmethod
    @once_differentiable
    def backward(ctx,dh1,dm1,dg1):
        h,m,wh,wm,rh,rm,mn,g,z,r,th=ctx.saved_tensors;b,n=h.shape;dh1,dm1,dg1=[v.contiguous() for v in (dh1,dm1,dg1)]
        outs=[torch.empty_like(h) for _ in range(5)]+[torch.empty_like(wh) for _ in range(4)]
        lib.cell_backward(*(ptr(v) for v in (h,m,wh,wm,rh,rm,mn,g,z,r,th,dh1,dm1,dg1,*outs)),b,n)
        return tuple(outs)

class TrainISB(FullISB):
    def forward(self,x,state=None):
        # Checkpoint chunk states are explicit inputs, no truncated BPTT.
        step=self.cp_chunk
        if not step or not torch.is_grad_enabled():return self.execute(x,state)
        state=self.initial_state(x) if state is None else state
        hs=[];ps=[];aux=x.new_zeros(())
        for xx in x.split(step,1):
            def f(inp,h,m,A,started):
                hs,p,s,a=self.execute(inp,State(h,m,A,started));return hs,p,*s,a
            zz,p,h,m,A,start,a=checkpoint(f,xx,*state,use_reentrant=False);state=State(h,m,A,start);hs.append(zz);ps.append(p);aux=aux+a
        return torch.cat(hs,1),torch.cat(ps,1),state,aux
    def execute(self,x,state=None):
        flags=self.train_flags;state=self.initial_state(x) if state is None else state;h,m,mem,started=state;b,t,_=x.shape;w=self.w*self.mask
        if 'P' in flags:
            mods=[self.input,self.write,self.role,self.key,self.value,self.mem_gate];pw=torch.cat([self.input.weight*self.input_route]+[m.weight for m in mods[1:]]);pb=torch.cat([m.bias for m in mods]);u,gw,gr,key,val,gate=F.linear(x,pw,pb).split([m.out_features for m in mods],-1);key=F.normalize(key,dim=-1,eps=1e-6);val=val.tanh()
        else:u=F.linear(x,self.input.weight*self.input_route,self.input.bias);gw=self.write(x);gr=self.role(x);key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=self.value(x).tanh();gate=self.mem_gate(x)
        gate=gate+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9]);aux=x.new_zeros(());h0,h1=self.hip;b0,b1=self.bg;c0,c1=self.cb
        prepared=[]
        for q,(a,end,i0,i1) in enumerate(self.ranges):
            c=x[:,:,i0:i1];cell=self.cells[q]
            if isinstance(cell,Transition):prepared.append(cell.prepare(c))
            else:prepared.append((cell.inp(c),cell.selector(c).softmax(-1),F.linear(c,cell.gate.weight[:,:c.shape[-1]],cell.gate.bias),cell.gate.weight[:,c.shape[-1]:]))
        ev=[x[:,:,11:12],torch.maximum(x[:,:,21:22],x[:,:,22:23])];idle=[(~v.bool().any(0).squeeze(-1)).tolist() for v in ev];hs=[]
        for j in range(t):
            drive=u[:,j]+F.linear(h,w)+.5*m;k=key[:,j];g=torch.sigmoid(gate[:,j]+self.bg_gate(h[:,b0:b1]));old=torch.bmm(k[:,None,:],mem).squeeze(1);marker=x[:,j,8:9].clamp(0,1);policy=getattr(self,'memory_policy',0)
            if policy in (1,2):g=g*marker
            elif policy==3:g=g*(marker>=.5).to(g.dtype)
            decay=(1-(1-self.fast_decay)*g)[:,:,None] if policy in (2,3) else self.fast_decay
            mem=decay*mem+g[:,:,None]*k[:,:,None]*(val[:,j]-old)[:,None,:]
            # Fresh drive not used in an earlier nonlinear op; slice updates avoid padded temporaries.
            drive[:,h0:h1].add_(self.read(old));err=x[:,j]-self.prediction(h[:,c0:c1]);use=started.to(x.dtype) if j==0 else 1.;aux=aux+use*err.square().mean();drive[:,c0:c1].add_(use*self.correction(err))
            if 'F' in flags:hnew,mnew,gg=FusedState.apply(h,m,drive,gw[:,j],gr[:,j],self.write_h,self.write_m,self.role_h,self.role_m)
            else:
                z=.25*h+.75*torch.tanh(drive);gg=torch.sigmoid(gw[:,j]+self.write_h*h+self.write_m*m);r=torch.sigmoid(gr[:,j]+self.role_h*h+self.role_m*m);mnew=(1-gg)*m+gg*z;hnew=r*z+(1-r)*mnew
            parts=[];mp=[];last=0
            for q,(a,end,i0,i1) in enumerate(self.ranges):
                event=ev[q][:,j];prev=h[:,a:end];cell=self.cells[q]
                if idle[q][j]:hn=prev;mn=m[:,a:end]
                else:
                    if isinstance(cell,Transition):initial,op=prepared[q];work=cell.step(prev,initial[:,j],op[:,j],x[:,j,22:23]>0)
                    else:
                        inp,weights,gate0,gh=prepared[q];delta=(cell.up(cell.down(prev)).reshape(b,cell.experts,cell.d)*weights[:,j,:,None]).sum(1);candidate=torch.tanh(inp[:,j]+delta+drive[:,a:end]);g=torch.sigmoid(gate0[:,j]+F.linear(prev,gh));work=prev+g*(candidate-prev)
                    memory=(1-gg[:,a:end])*m[:,a:end]+gg[:,a:end]*work;hn=prev+event*(work-prev);mn=m[:,a:end]+event*(memory-m[:,a:end])
                parts.extend((hnew[:,last:a],hn));mp.extend((mnew[:,last:a],mn));last=end
            h=torch.cat((*parts,hnew[:,last:]),1);m=torch.cat((*mp,mnew[:,last:]),1);hs.append(h)
        hs=torch.stack(hs,1);logits=torch.cat((self.output(hs),*(head(hs[:,:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),-1)
        return hs,logits,State(h,m,mem,torch.ones_like(started)),aux

MODES={'ref':(None,0),'BE_train':('BE',0),'BEP_train':('BEP',0),'BEF_train':('BEF',0),'BEPF_train':('BEPF',0),'BE_cp8':('BE',8),'BE_cp24':('BE',24),'BE_cp_full':('BE',9999),'BEPF_cp24':('BEPF',24)}
def set_mode(c,mode):
    flags,chunk=MODES[mode];c.__class__=FullISB if flags is None else TrainISB;c.train_flags=flags;c.cp_chunk=chunk

def step(model,x,y,ss,rr,measure_mem=False):
    model.zero_grad(set_to_none=True);records=[]
    def pack(t):records.append((t.numel()*t.element_size(),t.untyped_storage().data_ptr(),t.untyped_storage().nbytes()));return t
    import contextlib
    t0=time.process_time_ns()
    with (torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t) if measure_mem else contextlib.nullcontext()):
        p,_,aux=model(x);sm=x[:,:,11]>0;rm=(x[:,:,21]+x[:,:,22])>0
        l=loss(p[:,-1],y,'triple')+.25*(F.cross_entropy(p[:,:,4:11][sm],ss[sm])+F.cross_entropy(p[:,:,11:][rm],rr[rm]))+.05*aux
    l.backward();t=(time.process_time_ns()-t0)/1e6
    grad={n:(v.grad.detach().clone() if v.grad is not None else torch.zeros_like(v)) for n,v in model.named_parameters()}
    assert all(torch.isfinite(v).all() for v in grad.values())
    return dict(ms=t,logical=sum(v[0] for v in records),unique=sum(dict((v[1],v[2]) for v in records).values()),loss=float(l.detach()),logits=p.detach(),grad=grad)

def main():
    init();torch.set_num_interop_threads(1);rows=[]
    for seed in (11,22):
        torch.manual_seed(seed);m=Model('A256',seed);m.load_state_dict(torch.load(f'weights_{seed}.pt',weights_only=True));m.train();c=m.blocks['3'].core
        for T in (24,96):
            x,y=get_data('triple',16,51000+T,T);s,r=intermediate(x,y);times={k:[] for k in MODES};res={}
            for k in MODES:
                set_mode(c,k);res[k]=step(m,x,y,s,r,True)
            for i in range(3):
                for k in (list(MODES) if i%2==0 else list(MODES)[::-1]):
                    set_mode(c,k);times[k].append(step(m,x,y,s,r)['ms'])
            ref=res['ref']
            for k,z in res.items():
                ge=max(float((z['grad'][n]-ref['grad'][n]).abs().max()) for n in ref['grad']);norm=(sum(float((z['grad'][n]-ref['grad'][n]).square().sum()) for n in ref['grad'])/max(1e-30,sum(float(v.square().sum()) for v in ref['grad'].values())))**.5
                row=dict(seed=seed,length=T,batch=16,mode=k,ms=statistics.median(times[k]),raw_ms=times[k],logical=z['logical'],unique=z['unique'],loss=z['loss'],grad_max=ge,grad_rel_l2=norm,logit_max=float((z['logits']-ref['logits']).abs().max()))
                rows.append(row);print(row,flush=True)
            Path('training_results.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
