import sys,os,time,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent;SRC=ROOT.parent/'BPCN_512_Transfer_Lab';sys.path.append(str(SRC))
import torch
import transfer_lab as tl
from brain import get_data
from optimize import stress_data
from native512_backend import NativeISB,NativePlan
from training import set_mode
torch.set_num_threads(1);torch.set_num_interop_threads(1);tl.D=64;tl.L=2
MODES={'original':(.995,0),'slow_999':(.999,0),'slow_9999':(.9999,0),'no_decay':(1.,0),'write_mask':(.995,1),'adaptive':(.995,2)}
LENGTHS=[24,96,256,512,1024,2048,4096]
rows=[];checks=[];times=[]
def save(): (ROOT/'structured.json').write_text(json.dumps({'modes':MODES,'rows':rows,'checks':checks,'times':times,'n_per_seed':64},indent=2))
def metric(p,y):
 ok=torch.stack([a.argmax(-1) for a in p.split((4,7,5),-1)],-1)==y
 return dict(zip(('memory','sum','rules','joint'),[int(v) for v in (*ok.sum(0),ok.all(-1).sum())]))
@torch.no_grad()
def main():
 for seed in (11,22):
  torch.manual_seed(seed);m=tl.TransferModel('mlp','cold',seed);m.load_state_dict(torch.load(SRC/'compact'/f'mlp_warm_{seed}.pt',weights_only=True));m.eval();c=m.block.core
  x,y=get_data('triple',64,88000+seed,24);g=torch.Generator().manual_seed(99000+seed);n=64;t=4096-24;z=torch.zeros(n,t,24);idx=torch.arange(t)[None,:].expand(n,-1);rr=torch.arange(n)[:,None].expand(-1,t)
  z[rr,idx,torch.randint(4,(n,t),generator=g)]=1;z[rr,idx,4+torch.randint(4,(n,t),generator=g)]=1;z[:,:,10]=torch.randint(2,(n,t),generator=g).float()*2-1;z[rr,idx,18+torch.randint(3,(n,t),generator=g)]=1
  cases={str(t):(torch.cat((x[:,:23],z[:,:t-24],x[:,23:]),1),y) for t in LENGTHS};cases['normal96']=get_data('triple',64,51096+seed,96);cases['normal96_16']=stress_data(64,95096+seed,96,16)
  plans={}
  for name,(dec,pol) in MODES.items():
   c.fast_decay=dec;c.memory_policy=pol;set_mode(c,'BE_train');p0,s0,_=m(x[:2]);p=NativePlan(c,5,1,16);plans[name]=p;c.native_plan=p;c.__class__=NativeISB;p1,s1,_=m(x[:2]);err=float((p0-p1).abs().max());assert err<.005 and all(torch.isfinite(q).all() for q in s1[:3]);checks.append({'seed':seed,'mode':name,'native_logit_max':err,'state_max':max(float((a-b).abs().max()) for a,b in zip(s0[:3],s1[:3]))})
   for case,(xx,yy) in cases.items():
    start=time.perf_counter();out=[];maxa=0
    for b in xx.split(8):
     q,s,_=m(b);out.append(q[:,-1]);maxa=max(maxa,float(s.A.abs().max()));assert torch.isfinite(q).all()
    r={'seed':seed,'mode':name,'case':case,'n':len(yy),**metric(torch.cat(out),yy),'max_A':maxa,'wall_s':time.perf_counter()-start};rows.append(r);save();print(r,flush=True)
  for t in (96,1024,4096):
   b=cases[str(t)][0][:1];tt={k:[] for k in plans}
   for k,p in plans.items(): c.native_plan=p;m(b)
   for i in range(5):
    keys=list(plans);keys=keys[i:]+keys[:i]
    for k in keys:
     c.native_plan=plans[k];st=time.process_time();m(b);tt[k].append(1000*(time.process_time()-st))
   for k,v in tt.items():times.append({'seed':seed,'length':t,'mode':k,'median_ms':statistics.median(v),'raw_ms':v})
  save()
  for p in plans.values():p.close()
 print('DONE',flush=True)
if __name__=='__main__':main()
