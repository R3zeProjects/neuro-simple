import json,math,statistics,time,os
from text_models import *
from native512_backend import NativeISB,NativePlan
from isb import State
torch.set_num_threads(1);torch.set_num_interop_threads(1)
OLD=ROOT.parent/'BPCN_Text_Context_Lab';host=Host();host.load_state_dict(torch.load(OLD/'text_host.pt',weights_only=True));host.eval();base=Mem();base.load_state_dict(torch.load(OLD/'bpcn.pt',weights_only=True));base.eval()
@torch.no_grad()
def main():
 r={};T=4096;inputs=[]
 for j in range((len(test)-1)//T):
  a=test[j*T:j*T+T+1][None];inputs.append((host.features(a[:,:-1],WINDOW),a[:,1:]))
 c=base.core
 for name,dec,pol in [('original',.995,0),('slow',.9999,0),('write_mask',.995,1),('adaptive',.995,2),('no_decay',1.,0)]:
  c.fast_decay=dec;c.memory_policy=pol;p=NativePlan(c,5,1,16);c.native_plan=p;c.__class__=NativeISB
  tot=0.;hit=0;n=0
  for h,y in inputs:
   q,s=base(h);z=host.head(q);tot+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));hit+=int((z.argmax(-1)==y).sum());n+=y.numel()
  r[name]={'ppl':math.exp(tot/n),'accuracy':hit/n,'n':n};print(name,r[name],flush=True);p.close()
 # Isolate continued state components in the original checkpoint at same reset period as training chunks.
 c.fast_decay=.995;c.memory_policy=0;p=NativePlan(c,5,1,16);c.native_plan=p
 for mode in ('reset64','reset_A64','reset_hm64'):
  tot=0.;hit=0;n=0
  for h,y in inputs:
   s=None;outs=[]
   for h0 in h.split(64,1):
    if s is not None:
     if mode=='reset64':s=None
     elif mode=='reset_A64':s=State(s.h,s.m,torch.zeros_like(s.A),s.started)
     else:s=State(torch.zeros_like(s.h),torch.zeros_like(s.m),s.A,s.started)
    q,s=base(h0,s);outs.append(q)
   z=host.head(torch.cat(outs,1));tot+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));hit+=int((z.argmax(-1)==y).sum());n+=y.numel()
  r[mode]={'ppl':math.exp(tot/n),'accuracy':hit/n,'n':n};print(mode,r[mode],flush=True)
 p.close();(ROOT/'text_ablation.json').write_text(json.dumps(r,indent=2))
main()
