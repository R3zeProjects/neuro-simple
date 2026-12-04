from fresh_eval import baseline
from operator_train import *
import statistics,time,json
@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];params={}
    for seed in (11,22):
        models={};plans={}
        for k in ('original','amp','merge_trained','full','compact'):
            if k in ('original','amp','merge_trained'):m,p=baseline(seed,k)
            else:m=load_final(seed,compact=k=='compact');p=m.base.block.core.native_plan
            models[k]=m;plans[k]=p;params[k]=sum(v.numel() for v in m.parameters())
        for T,B,w,g in ((96,1,0,0),(1024,1,0,0),(4096,1,0,0),(1024,1,64,0),(96,32,0,0),(96,128,0,0)):
            x,y=make_case(B,930000+seed,T,w,g);times={k:[] for k in models};cpu={k:[] for k in models}
            for k,m in models.items():m(x)
            for j in range(7):
                order=list(models);order=order[j%len(order):]+order[:j%len(order)]
                for k in order:
                    ts=time.perf_counter();tc=time.process_time();models[k](x);cpu[k].append(1000*(time.process_time()-tc));times[k].append(1000*(time.perf_counter()-ts))
            for k,v in times.items():rows.append(dict(seed=seed,T=T,B=B,writes=w,mode=k,wall_ms=statistics.median(v),cpu_ms=statistics.median(cpu[k]),raw=v,raw_cpu=cpu[k]))
            print(seed,T,B,w,{k:round(statistics.median(v),3) for k,v in times.items()},flush=True)
        for p in plans.values():p.close()
    (ROOT/'timing_v02.json').write_text(json.dumps(dict(rows=rows,params=params,threads=1,repetitions=7),indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
