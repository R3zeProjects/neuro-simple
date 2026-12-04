from fresh_eval import baseline,tests
from operator_train import *
import statistics,time,json
@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];checks=[]
    for seed in (11,22):
        models={};plans={}
        for k in ('original','amp','compact','fused'):
            if k in ('original','amp'):m,p=baseline(seed,k)
            else:
                m=load_final(seed,native=False,compact=True);c=m.base.block.core;c.fused_address=k=='fused';p=AddressPlan(c,5,1,16);c.native_plan=p;c.__class__=NativeAddress
            models[k]=m;plans[k]=p
        # All existing fresh cases, one seed each, use native compact and fused on identical sequences.
        for case,(x,y) in tests(seed,32).items():
            maxerr=0.;dis=0;good=0
            for xx,yy in zip(x.split(8),y.split(8)):
                a,s,_=models['compact'](xx);b,t,_=models['fused'](xx);maxerr=max(maxerr,float((a-b).abs().max()),max(float((v-w).abs().max()) for v,w in zip(s[:4],t[:4])));pa=torch.stack([z.argmax(-1) for z in a[:,-1].split((4,7,5),-1)],-1);pb=torch.stack([z.argmax(-1) for z in b[:,-1].split((4,7,5),-1)],-1);dis+=int((pa!=pb).any(1).sum());good+=int((pb==yy).all(1).sum())
            assert maxerr<1e-4 and dis==0;checks.append(dict(seed=seed,case=case,n=len(y),max_error=maxerr,disagreement=dis,joint=good))
        for T,B,w,g in ((96,1,0,0),(1024,1,0,0),(4096,1,0,0),(1024,1,64,0),(96,128,0,0)):
            x,y=make_case(B,930000+seed,T,w,g);times={k:[] for k in models};cpu={k:[] for k in models}
            for k,m in models.items():m(x)
            for j in range(7):
                order=list(models);order=order[j%len(order):]+order[:j%len(order)]
                for k in order:
                    ts=time.perf_counter();tc=time.process_time();models[k](x);cpu[k].append(1000*(time.process_time()-tc));times[k].append(1000*(time.perf_counter()-ts))
            for k,v in times.items():rows.append(dict(seed=seed,T=T,B=B,writes=w,mode=k,wall_ms=statistics.median(v),cpu_ms=statistics.median(cpu[k]),raw=v,raw_cpu=cpu[k]))
            print(seed,T,B,w,{k:round(statistics.median(v),3) for k,v in times.items()},flush=True)
        for p in plans.values():p.close()
    (ROOT/'fusion_trial.json').write_text(json.dumps(dict(rows=rows,checks=checks,threads=1,repetitions=7),indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
