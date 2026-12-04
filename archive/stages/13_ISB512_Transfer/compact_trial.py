"""Additional low-cost host pilot; compare to the large host controls, not matched budgets."""
import os, json, concurrent.futures as cf, statistics, time
from pathlib import Path
import transfer_lab as tl
from transfer_lab import torch, NativePlan,NativeISB,set_mode

def init():
    tl.D=64;tl.L=2;tl.init()
def run(spec):
    r=tl.train(spec);return r
@torch.no_grad()
def measure(r):
    tl.D=64;tl.L=2;m=tl.TransferModel(r['host'],r['mode'],r['seed']);m.load_state_dict(torch.load(r['checkpoint'],weights_only=True));m.eval();c=m.block.core;p=NativePlan(c,5,1,16);tt=tl.tests();out={}
    for key,(x,y) in tt.items():
        set_mode(c,'BE_train');a=torch.cat([m(z)[0][:,-1] for z in x.split(32)]);c.__class__=NativeISB;c.native_plan=p;b=torch.cat([m(z)[0][:,-1] for z in x.split(32)]);out[key]={'max_logit':float((a-b).abs().max()),'disagree':float(torch.stack([a0.argmax(-1)!=b0.argmax(-1) for a0,b0 in zip(a.split((4,7,5),-1),b.split((4,7,5),-1))],1).float().mean())}
    r['verification']=out;r['timing']={}
    for t,b in ((24,1),(24,128),(96,1),(96,32),(96,128)):
        x=tt[str(t)][0][:b].contiguous();m(x);a=[]
        for i in range(5):q=time.process_time();m(x);a.append((time.process_time()-q)*1000)
        r['timing'][f'{t}_{b}']=statistics.median(a)
    p.close();return r
if __name__=='__main__':
    os.chdir(Path(__file__).parent/'compact');rows=[]
    with cf.ProcessPoolExecutor(max_workers=2,initializer=init) as ex:
        for f in cf.as_completed([ex.submit(run,(h,'warm',s,4)) for h in ('conv','mlp') for s in (11,22)]):
            r=f.result();rows.append(r);Path('compact_results.json').write_text(json.dumps(rows,indent=2));print('COMPACT',r['host'],r['seed'],r['metrics'],flush=True)
    init();rows=[measure(r) for r in rows];Path('compact_results.json').write_text(json.dumps(rows,indent=2))
