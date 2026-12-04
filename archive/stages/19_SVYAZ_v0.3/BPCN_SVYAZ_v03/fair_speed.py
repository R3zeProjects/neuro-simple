import json,time,statistics,torch
from pathlib import Path
from final_path import load_final,forward_last,baseline_last
from fresh_eval import baseline
from experiment import make_case
ROOT=Path(__file__).parent
@torch.no_grad()
def run():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[];ver=[]
    for seed in (11,22):
        orig,op=baseline(seed,'original');amp,ap=baseline(seed,'amp');m=load_final(seed,compact=True,fused=True)
        for T,B in ((96,1),(1024,1),(4096,1),(96,32),(96,128)):
            x,_=make_case(B,770000+seed,T);modes={'original_last':lambda:baseline_last(orig,x),'amp_last':lambda:baseline_last(amp,x),'v03_last':lambda:forward_last(m,x),'v02_full':lambda:m(x)};times={n:[] for n in modes}
            for name,b in (('original',orig),('amp',amp)):
                p,s,a=b(x);q,t,c=baseline_last(b,x);assert torch.isfinite(q).all();err=float((p[:,-1:]-q).abs().max());se=max(float((v-w).abs().max()) for v,w in zip(s[:3],t[:3]));ver.append(dict(seed=seed,T=T,B=B,mode=name,maxlogit=err,maxstate=se,aux=float((a-c).abs()),classes_different=int((torch.cat([i.argmax(-1,keepdim=True) for i in p[:,-1:].split((4,7,5),-1)],-1)!=torch.cat([i.argmax(-1,keepdim=True) for i in q.split((4,7,5),-1)],-1)).any(-1).sum())))
            for f in modes.values():f()
            for r in range(7):
                names=list(modes);names=names[r%4:]+names[:r%4]
                for n in names:
                    t=time.perf_counter_ns();modes[n]();times[n].append((time.perf_counter_ns()-t)/1e6)
            row=dict(seed=seed,T=T,B=B,median={n:statistics.median(v) for n,v in times.items()},raw=times);rows.append(row);print('FAIR',row['seed'],T,B,row['median'],flush=True)
        m.base.block.core.native_plan.close();op.close();ap.close()
        (ROOT/'fair_speed.json').write_text(json.dumps(dict(rows=rows,verification=ver),indent=2))
if __name__=='__main__':run()
