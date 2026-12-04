import json,time,statistics
from text_models import *
from native512_backend import NativeISB,NativePlan
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(11)
OLD=ROOT.parent/'BPCN_Text_Context_Lab';host=Host();host.load_state_dict(torch.load(OLD/'text_host.pt',weights_only=True));host.eval()
class ReadGate(Mem):
 def __init__(self):
  super().__init__();self.readgate=nn.Linear(D,1)
 def forward(self,h,s=None,reset=False):
  q,s=super().forward(h,s,reset);return h+2*self.readgate(h).sigmoid()*(q-h),s
@torch.no_grad()
def main():
 base=Mem();base.load_state_dict(torch.load(OLD/'bpcn.pt',weights_only=True));base.eval();rg=ReadGate();rg.load_state_dict(torch.load(ROOT/'gated_read_carry.pt',weights_only=True));rg.eval();rg.core.memory_policy=2
 mlp=MLP(round((nparam(base)-D)/(2*D+1)));mlp.load_state_dict(torch.load(ROOT/'mlp_long.pt',weights_only=True));mlp.eval()
 r={'times':{},'plan_bytes':{},'threads':2,'repeat':7}
 for k,m in [('original',base),('gated',rg)]:
  c=m.core;p=NativePlan(c,5,1,16);c.native_plan=p;c.__class__=NativeISB;r['plan_bytes'][k]=p.plan_bytes
 for t in (64,256,1024,4096):
  x=test[:t][None];fn={'full':lambda:host(x,0),'local':lambda:host(x,WINDOW),'mlp_long':lambda:host.head(mlp(host.features(x,WINDOW))),'original':lambda:host.head(base(host.features(x,WINDOW))[0]),'gated':lambda:host.head(rg(host.features(x,WINDOW))[0])};ts={k:[] for k in fn}
  for f in fn.values():f();f()
  for j in range(7):
   keys=list(fn);i=j%len(keys);keys=keys[i:]+keys[:i]
   for k in keys:
    st=time.perf_counter();fn[k]();ts[k].append((time.perf_counter()-st)*1000)
  r['times'][str(t)]={k:{'median_ms':statistics.median(v),'raw_ms':v} for k,v in ts.items()};print(t,{k:round(v['median_ms'],3) for k,v in r['times'][str(t)].items()},flush=True)
 (ROOT/'final_text_speed.json').write_text(json.dumps(r,indent=2))
main()
