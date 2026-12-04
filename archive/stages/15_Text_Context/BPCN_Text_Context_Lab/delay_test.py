"""Frozen structured-data stress test; NOT text/LLM tokens. Identical early facts and final query at each delay."""
import os,sys,json,time,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent;SRC=Path(os.environ.get('BPCN_SOURCE',str(ROOT.parent/'BPCN_512_Transfer_Lab')));sys.path.insert(0,str(SRC))
import torch
import transfer_lab as tl
from brain import get_data
from native512_backend import NativeISB,NativePlan
threads=2;torch.set_num_threads(threads);torch.set_num_interop_threads(1);tl.D=64;tl.L=2
lengths=[24,96,256,512,1024,2048,4096];n=64
r={'method':'compact MLP + BPCN512 warm; 23 early steps from original task, then distractors without event markers, original final query; no training; same examples within each seed; structured steps not text tokens','n_per_seed':n,'rows':[]}
def save(): (ROOT/'delay_results.json').write_text(json.dumps(r,indent=2))
@torch.no_grad()
def main():
 for seed in (11,22):
  torch.manual_seed(seed);m=tl.TransferModel('mlp','cold',seed);m.load_state_dict(torch.load(SRC/'compact'/f'mlp_warm_{seed}.pt',weights_only=True));m.eval();m.block.core.native_plan=NativePlan(m.block.core,5,1,16);m.block.core.__class__=NativeISB
  x,y=get_data('triple',n,88000+seed,24);g=torch.Generator().manual_seed(99000+seed);maxfill=4096-24;z=torch.zeros(n,maxfill,24);idx=torch.arange(maxfill)[None,:].expand(n,-1);rows=torch.arange(n)[:,None].expand(-1,maxfill)
  z[rows,idx,torch.randint(4,(n,maxfill),generator=g)]=1;z[rows,idx,4+torch.randint(4,(n,maxfill),generator=g)]=1;z[:,:,10]=torch.randint(2,(n,maxfill),generator=g).float()*2-1;z[rows,idx,18+torch.randint(3,(n,maxfill),generator=g)]=1
  for t in lengths:
   xx=torch.cat((x[:,:23],z[:,:t-24],x[:,23:]),1);pred=[];reset=[];st=time.perf_counter()
   for b in xx.split(16):
    p,_,_=m(b);pred.append(p[:,-1]);q,_,_=m(b[:,-8:],None,t-8);reset.append(q[:,-1])
   def met(p):
    p=torch.cat(p);ok=torch.stack([a.argmax(-1) for a in p.split((4,7,5),-1)],-1)==y
    return {'memory':int(ok[:,0].sum()),'sum':int(ok[:,1].sum()),'rules':int(ok[:,2].sum()),'joint':int(ok.all(-1).sum())}
   # Direct and streaming should be numerically close (same absolute position and nonoverlapping 8-step windows).
   b=xx[:1];p,ss,_=m(b);s=None
   for start in range(0,t,128):q,s,_=m(b[:,start:start+128],s,start)
   row={'seed':seed,'length':t,'extra_distractors':t-24,'carry':met(pred),'reset_last8':met(reset),'stream_final_logit_max':float((p[:,-1]-q[:,-1]).abs().max()),'wall_s':time.perf_counter()-st};r['rows'].append(row);save();print(row,flush=True)
  m.block.core.native_plan.close()
 r['complete']=True;save()
if __name__=='__main__':main()
