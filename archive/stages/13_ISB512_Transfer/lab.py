"""Independent fixed-weight inference lab; never edits the original project."""
import itertools,json,time,platform,os
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from numba import njit
from isb import Model,FullISB,State
from optimize import Transition,stress_data
from lazy import Recurrence
from brain import get_data
from benchmark import init

@njit(cache=True)
def fused_state(h,m,d,gw,gr,wh,wm,rh,rm):
    b,n=h.shape;hn=np.empty_like(h);mn=np.empty_like(h);gg=np.empty_like(h)
    one=np.float32(1);a=np.float32(.25);c=np.float32(.75)
    for i in range(b):
        for j in range(n):
            v=h[i,j];s=m[i,j];z=a*v+c*np.tanh(d[i,j]);g=one/(one+np.exp(-(gw[i,j]+wh[j]*v+wm[j]*s)));r=one/(one+np.exp(-(gr[i,j]+rh[j]*v+rm[j]*s)))
            mm=(one-g)*s+g*z;hn[i,j]=r*z+(one-r)*mm;mn[i,j]=mm;gg[i,j]=g
    return hn,mn,gg

class Plan:
    def __init__(self,c,flags):
        self.flags=flags;self.extra=0;self.rec=None;self.extra_per_example=0
        if 'P' in flags:
            self.w=(c.w*c.mask).contiguous();self.extra+=self.w.numel()*4
            mods=[c.input,c.write,c.role,c.key,c.value,c.mem_gate]
            self.pw=torch.cat([c.input.weight*c.input_route]+[m.weight for m in mods[1:]]);self.pb=torch.cat([m.bias for m in mods]);self.sizes=[m.out_features for m in mods]
            self.extra+=(self.pw.numel()+self.pb.numel())*4
        if 'L' in flags or 'S' in flags:
            self.rec=Recurrence(c,'lazy' if 'L' in flags else 'sparse',0.,32)
            self.extra+=sum(v.nbytes for v in (self.rec.ptr,self.rec.dst,self.rec.weight,self.rec.eps));self.extra_per_example=2*c.n*4

class LabISB(FullISB):
    def forward(self,x,state=None):
        assert not torch.is_grad_enabled() and x.device.type=='cpu' and x.dtype==torch.float32
        plan=self.lab_plan;flags=plan.flags;P='P' in flags;B='B' in flags;Q='F' in flags;E='E' in flags
        state=self.initial_state(x) if state is None else state;h,m,mem,started=state;b,t,_=x.shape
        w=plan.w if P else self.w*self.mask
        if plan.rec:plan.rec.begin(h)
        if P:
            u,gw,gr,key,val,gate=F.linear(x,plan.pw,plan.pb).split(plan.sizes,-1);key=F.normalize(key,dim=-1,eps=1e-6);val=val.tanh()
        else:
            u=F.linear(x,self.input.weight*self.input_route,self.input.bias);gw=self.write(x);gr=self.role(x);key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=self.value(x).tanh();gate=self.mem_gate(x)
        gate=gate+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9]);aux=x.new_zeros(());h0,h1=self.hip;b0,b1=self.bg;c0,c1=self.cb
        prepared=[]
        for q,(a,end,i0,i1) in enumerate(self.ranges):
            c=x[:,:,i0:i1];cell=self.cells[q]
            if isinstance(cell,Transition):prepared.append(cell.prepare(c))
            else:prepared.append((cell.inp(c),cell.selector(c).softmax(-1),F.linear(c,cell.gate.weight[:,:c.shape[-1]],cell.gate.bias),cell.gate.weight[:,c.shape[-1]:]))
        if E:
            ev=[x[:,:,11:12],torch.maximum(x[:,:,21:22],x[:,:,22:23])]
            if not all(bool(((v==0)|(v==1)).all()) for v in ev):E=False
            else:idle=[(~v.bool().any(0).squeeze(-1)).tolist() for v in ev]
        hs=torch.empty((t,b,self.n),dtype=x.dtype) if B else []
        for j in range(t):
            drive=u[:,j]+(plan.rec.step(h,j) if plan.rec else F.linear(h,w))+.5*m
            k=key[:,j];g=torch.sigmoid(gate[:,j]+self.bg_gate(h[:,b0:b1]));old=torch.bmm(k[:,None,:],mem).squeeze(1);mem=self.fast_decay*mem+g[:,:,None]*k[:,:,None]*(val[:,j]-old)[:,None,:]
            if B:drive[:,h0:h1].add_(self.read(old))
            else:drive=drive+F.pad(self.read(old),(h0,self.n-h1))
            err=x[:,j]-self.prediction(h[:,c0:c1]);use=started.to(x.dtype) if j==0 else 1.;aux=aux+use*err.square().mean();corr=use*self.correction(err)
            if B:drive[:,c0:c1].add_(corr)
            else:drive=drive+F.pad(corr,(c0,self.n-c1))
            if Q:
                hnew,mnew,gg=(torch.from_numpy(v) for v in fused_state(*(v.detach().numpy() for v in (h,m,drive,gw[:,j],gr[:,j],self.write_h,self.write_m,self.role_h,self.role_m))))
            else:
                z=.25*h+.75*torch.tanh(drive);gg=torch.sigmoid(gw[:,j]+self.write_h*h+self.write_m*m);r=torch.sigmoid(gr[:,j]+self.role_h*h+self.role_m*m);mnew=(1-gg)*m+gg*z;hnew=r*z+(1-r)*mnew
            parts=[];mp=[];last=0
            for q,(a,end,i0,i1) in enumerate(self.ranges):
                event=x[:,j,11:12] if q==0 else torch.maximum(x[:,j,21:22],x[:,j,22:23]);prev=h[:,a:end];cell=self.cells[q]
                if E and idle[q][j]:hn=prev;mn=m[:,a:end]
                else:
                    if isinstance(cell,Transition):
                        initial,op=prepared[q];work=cell.step(prev,initial[:,j],op[:,j],x[:,j,22:23]>0)
                    else:
                        inp,weights,gate0,gh=prepared[q];delta=(cell.up(cell.down(prev)).reshape(b,cell.experts,cell.d)*weights[:,j,:,None]).sum(1);candidate=torch.tanh(inp[:,j]+delta+drive[:,a:end]);g=torch.sigmoid(gate0[:,j]+F.linear(prev,gh));work=prev+g*(candidate-prev)
                    memory=(1-gg[:,a:end])*m[:,a:end]+gg[:,a:end]*work;hn=prev+event*(work-prev);mn=m[:,a:end]+event*(memory-m[:,a:end])
                if B:hnew[:,a:end]=hn;mnew[:,a:end]=mn
                else:parts.extend((hnew[:,last:a],hn));mp.extend((mnew[:,last:a],mn));last=end
            if B:h,m=hnew,mnew;hs[j].copy_(h)
            else:h=torch.cat((*parts,hnew[:,last:]),1);m=torch.cat((*mp,mnew[:,last:]),1);hs.append(h)
        hs=hs.transpose(0,1).contiguous() if B else torch.stack(hs,1)
        logits=torch.cat((self.output(hs),*(head(hs[:,:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),-1)
        return hs,logits,State(h,m,mem,torch.ones_like(started)),aux

def switch(c,p):
    if p is None:c.__class__=FullISB;c.__dict__.pop('lab_plan',None)
    else:c.__class__=LabISB;c.lab_plan=p

def pred(x):return torch.stack([z.argmax(-1) for z in x.split((4,7,5),-1)],-1)
def quality(q,p,y):
    z=pred(q[:,-1])==y
    return dict(memory=float(z[:,0].float().mean()),sum=float(z[:,1].float().mean()),rules=float(z[:,2].float().mean()),joint=float(z.all(-1).float().mean()),disagree=float((pred(q[:,-1])!=pred(p[:,-1])).float().mean()),max_error=float((q-p).abs().max()),mean_error=float((q-p).abs().mean()))
def measure(fn):
    a=time.perf_counter_ns();c=time.process_time_ns();fn();return [(time.perf_counter_ns()-a)/1e6,(time.process_time_ns()-c)/1e6]
def profile(m,x):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:m(x)
    return [dict(op=e.key,self_cpu_ms=e.self_cpu_time_total/1000,calls=e.count,self_cpu_memory_bytes=e.self_cpu_memory_usage) for e in sorted(prof.key_averages(),key=lambda e:e.self_cpu_time_total,reverse=True)[:20]]

@torch.inference_mode()
def main():
    init();torch.set_num_interop_threads(1)
    combos=[''.join(c) for n in range(1,5) for c in itertools.combinations('PBFE',n)]
    modes=['original']+combos+['S','L','PBL','PBFEL','bf16']
    tests={'24':get_data('triple',384,51024,24),'96':get_data('triple',384,51096,96),'96_16':stress_data(384,95096,96,16),'384_64':stress_data(128,95384,384,64)}
    result=dict(environment=dict(cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),torch=torch.__version__,numpy=np.__version__,threads=1,cuda=torch.cuda.is_available()),methods=modes,results=[],profile=[])
    for seed in (11,22):
        torch.manual_seed(seed);model=Model('A256',seed);model.load_state_dict(torch.load(f'weights_{seed}.pt',map_location='cpu',weights_only=True));model.eval();core=model.blocks['3'].core
        plans={k:None if k in ('original','bf16') else Plan(core,k) for k in modes}
        cur={k:dict(mode=k,seed=seed,quality={},timing={},chunk={},extra_bytes=(0 if plans[k] is None else plans[k].extra),extra_per_example=(0 if plans[k] is None else plans[k].extra_per_example)) for k in modes}
        def run(k,x,s=None,offset=0):
            switch(core,plans[k]);
            if k=='bf16':
                with torch.autocast('cpu',dtype=torch.bfloat16):return model(x,s,offset)
            return model(x,s,offset)
        if seed==11:
            run('original',tests['96'][0][:128]);result['profile']=profile(model,tests['96'][0][:128])
        for case,(x,y) in tests.items():
            p=torch.cat([run('original',z)[0] for z in x.split(128)])
            for k in modes:
                q=torch.cat([run(k,z)[0] for z in x.split(128)]);assert torch.isfinite(q).all(),(k,case)
                cur[k]['quality'][case]=quality(q,p,y)
            print('quality',seed,case,[(k,round(cur[k]['quality'][case]['max_error'],5),round(cur[k]['quality'][case]['joint']*100,2)) for k in modes],flush=True)
        x=tests['96'][0][:8];base,bs,_=run('original',x)
        for k in modes:
            outs=[];s=None
            for i in range(0,96,8):o,s,_=run(k,x[:,i:i+8],s,i);outs.append(o)
            full,fs,_=run(k,x);chunk=torch.cat(outs,1)
            cur[k]['chunk']=dict(vs_own_full=float((chunk-full).abs().max()),vs_original=float((chunk-base).abs().max()),h_error=float((s['3'].h-bs['3'].h).abs().max()),m_error=float((s['3'].m-bs['3'].m).abs().max()),A_error=float((s['3'].A-bs['3'].A).abs().max()))
        for case in ('24','96'):
            for b in (1,128):
                x=tests[case][0][:b].contiguous();times={k:[] for k in modes}
                for k in modes:run(k,x)
                for r in range(5):
                    order=modes[(r*5)%len(modes):]+modes[:(r*5)%len(modes)]
                    for k in order:times[k].append(measure(lambda:run(k,x)))
                for k in modes:
                    t=np.array(times[k]);cur[k]['timing'][f'{case}_b{b}']=dict(wall_ms=float(np.median(t[:,0])),cpu_ms=float(np.median(t[:,1])),raw=times[k])
                print('timing',seed,case,b,[(k,round(cur[k]['timing'][f'{case}_b{b}']['cpu_ms'],2)) for k in modes],flush=True)
        result['results'].extend(cur.values());Path('lab_results.json').write_text(json.dumps(result,indent=2))
    print('DONE',len(result['results']),flush=True)
if __name__=='__main__':main()
