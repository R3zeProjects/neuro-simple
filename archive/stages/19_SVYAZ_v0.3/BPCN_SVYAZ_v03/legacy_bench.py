import json,time,statistics,torch
from pathlib import Path
from final_path import load_final,forward_last
from fresh_eval import tests,baseline
from experiment import make_case
from hybrid import HybridSVYAZ,FactEvent
from fact_memory import OK,MISS
ROOT=Path(__file__).parent
@torch.no_grad()
def run():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];timing=[];integr=[]
    for seed in (11,22):
        m=load_final(seed,compact=True,fused=True);tt=tests(seed,n=16)
        for case,(x,y) in tt.items():
            n=0;maxlog=maxstate=maxaux=0.;correct=diff=0
            for xx,yy in zip(x.split(4),y.split(4)):
                p,s,a=m(xx);q,t,b=forward_last(m,xx);maxlog=max(maxlog,float((p[:,-1:]-q).abs().max()));maxstate=max(maxstate,max(float((v-w).abs().max()) for v,w in zip(s[:4],t[:4])));maxaux=max(maxaux,float((a-b).abs()));assert bool(s.started)==bool(t.started);pred=torch.stack([r.argmax(-1) for r in q[:,0].split((4,7,5),-1)],-1);old=torch.stack([r.argmax(-1) for r in p[:,-1].split((4,7,5),-1)],-1);diff+=int((pred!=old).any(-1).sum());correct+=int((pred==yy).all(-1).sum());n+=len(xx)
            rows.append(dict(seed=seed,case=case,n=n,correct=correct,class_diff=diff,maxlog=maxlog,maxstate=maxstate,maxaux=maxaux));print('LEGACY',rows[-1],flush=True)
        m.base.block.core.native_plan.close()
        model=HybridSVYAZ(seed=seed,capacity=64);x,y=make_case(1,985021+seed,4096);ref,rs,_=model.core(x);ev=[FactEvent(0,'write',b'arbitrary\x00key',b'first'),FactEvent(9,'write','object:17|colour','green'),FactEvent(15,'write',b'arbitrary\x00key',b'updated'),FactEvent(4095,'read',b'arbitrary\x00key'),FactEvent(4095,'read','object:17|colour'),FactEvent(4095,'read','missing')];p,out,_=model.forward(x,ev);assert out[-3][2]==(OK,b'updated') and out[-2][2]==(OK,b'green') and out[-1][2]==(MISS,None);maxlog=float((p-ref[:,-1:]).abs().max());model.reset();allout=[]
        for i in range(0,4096,128):
            e=[FactEvent(v.step-i,v.op,v.key,v.value,v.view) for v in ev if i<=v.step<i+128];q,oo,_=model.forward(x[:,i:i+128],e);allout+=oo
        assert allout==out;sterr=max(float((v-w).abs().max()) for v,w in zip(rs[:4],model.state[:4]));chunkerr=float((p-q).abs().max());integr.append(dict(seed=seed,events=len(ev),steps=4096,legacy_logit_error=maxlog,chunk_logit_error=chunkerr,chunk_state_error=sterr,exact_reads=True,allocated_fact_bytes=model.store.bytes));print('INTEGRATION',integr[-1],flush=True);model.close()
        (ROOT/'legacy_results.json').write_text(json.dumps(dict(rows=rows,integration=integr,timing=timing),indent=2))

def bench():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);path=ROOT/'legacy_results.json';out=json.loads(path.read_text());timing=[]
    with torch.no_grad():
        for seed in (11,22):
            m=load_final(seed,compact=True,fused=True);orig,op=baseline(seed,'original');amp,ap=baseline(seed,'amp')
            for T,B in ((96,1),(1024,1),(4096,1),(96,32),(96,128)):
                x,_=make_case(B,770000+seed,T);modes={'original':lambda:orig(x),'amp':lambda:amp(x),'v02_full':lambda:m(x),'v03_last':lambda:forward_last(m,x)};times={n:[] for n in modes}
                for f in modes.values():f()
                for r in range(7):
                    names=list(modes);names=names[r%4:]+names[:r%4]
                    for n in names:
                        t=time.perf_counter_ns();modes[n]();times[n].append((time.perf_counter_ns()-t)/1e6)
                row=dict(seed=seed,T=T,B=B,median={n:statistics.median(v) for n,v in times.items()},raw=times);timing.append(row);print('TIMING',row['seed'],T,B,row['median'],flush=True)
            m.base.block.core.native_plan.close();op.close();ap.close()
        out['timing']=timing;path.write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    import sys
    (bench if 'bench' in sys.argv else run)()
