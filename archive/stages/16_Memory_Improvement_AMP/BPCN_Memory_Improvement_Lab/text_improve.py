import sys,time,math,json,statistics,copy,os
from text_models import *
from native512_backend import NativeISB,NativePlan
from training import set_mode
torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.manual_seed(11)
OLD=ROOT.parent/'BPCN_Text_Context_Lab';STEPS=int(os.getenv('STEPS','24'));BS=6;LEN=256;CHUNK=64
r={'steps':STEPS,'batch':BS,'length':LEN,'chunk':CHUNK,'seed':11,'train':{},'eval':{},'times':{},'checks':{},'params':{},'cpu':open('/proc/cpuinfo').read().split('model name\t: ')[1].split('\n')[0]}
def save(): (ROOT/'text.json').write_text(json.dumps(r,indent=2))
def get_mem():
 m=Mem();m.load_state_dict(torch.load(OLD/'bpcn.pt',weights_only=True));return m
host=Host();host.load_state_dict(torch.load(OLD/'text_host.pt',weights_only=True));host.eval().requires_grad_(False)
base=get_mem();target=nparam(base);mlp=MLP(round((target-D)/(2*D+1)));mlp.load_state_dict(torch.load(OLD/'mlp.pt',weights_only=True));mlp.eval()
g=torch.Generator().manual_seed(78123);batches=[]
with torch.no_grad():
 for _ in range(STEPS):
  x,y=batch(g,BS,LEN);batches.append((host.features(x,WINDOW),y))
mods={'original':base.eval(),'mlp_original':mlp,'mlp_long':copy.deepcopy(mlp),'short_reset':get_mem(),'long_carry':get_mem(),'adaptive_carry':get_mem()}
mods['adaptive_carry'].core.memory_policy=2
class ReadGate(Mem):
 def __init__(self):
  super().__init__();self.readgate=nn.Linear(D,1);nn.init.zeros_(self.readgate.weight);nn.init.zeros_(self.readgate.bias)
 def forward(self,h,s=None,reset=False):
  q,s=super().forward(h,s,reset);return h+2*self.readgate(h).sigmoid()*(q-h),s
rg=ReadGate();rg.load_state_dict(torch.load(OLD/'bpcn.pt',weights_only=True),strict=False);rg.core.memory_policy=2;mods['gated_read_carry']=rg
for k,m in mods.items():r['params'][k]=nparam(m)
for name,m in mods.items():
 if name in ('original','mlp_original'):continue
 m.train();opt=torch.optim.AdamW(m.parameters(),lr=.0008);st=time.perf_counter();hist=[]
 for j,(h,y) in enumerate(batches):
  opt.zero_grad(set_to_none=True);s=None;total=0.
  for z,t in zip(h.split(CHUNK,1),y.split(CHUNK,1)):
   if name=='mlp_long':q=m(z)
   else:
    q,s=m(z,None if name=='short_reset' else s);s=s.detach()
   l=ce(host.head(q),t)/(LEN//CHUNK);l.backward();total+=float(l.detach())
  torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
  if name!='mlp_long':m.core.project()
  hist.append(total)
  if (j+1)%8==0:print('train',name,j+1,statistics.mean(hist[-8:]),'s',time.perf_counter()-st,flush=True)
 r['train'][name]={'seconds':time.perf_counter()-st,'tokens':STEPS*BS*LEN,'last8_loss':statistics.mean(hist[-8:]),'losses':hist};m.eval();torch.save(m.state_dict(),ROOT/(name+'.pt'));save();del opt
@torch.no_grad()
def evaluate():
 plans=[]
 for k,m in mods.items():
  if k.startswith('mlp'):continue
  h=host.features(test[:64][None],WINDOW);ref,s0=m(h);p=NativePlan(m.core,5,1,16);m.core.native_plan=p;m.core.__class__=NativeISB;out,s1=m(h);err=float((host.head(ref)-host.head(out)).abs().max());r['checks'][k]={'native_logit_max':err,'state_max':max(float((a-b).abs().max()) for a,b in zip(s0[:3],s1[:3]))};assert err<.01;plans.append(p)
 for t in (64,256,1024,4096):
  n=min(16,(len(test)-1)//t);score={k:[0.,0,0.] for k in ('full','local',*mods,'original_reset','long_carry_reset','adaptive_carry_reset','gated_read_reset')}
  for j in range(n):
   a=test[j*t:j*t+t+1][None];x,y=a[:,:-1],a[:,1:];loc=host.features(x,WINDOW);full=host.features(x,0);outs={'full':full,'local':loc}
   for k,m in mods.items():outs[k]=m(loc) if k.startswith('mlp') else m(loc)[0]
   for key,k in [('original_reset','original'),('long_carry_reset','long_carry'),('adaptive_carry_reset','adaptive_carry'),('gated_read_reset','gated_read_carry')]:outs[key]=mods[k](loc,reset=True)[0]
   for k,h in outs.items():
    p=host.head(h);assert torch.isfinite(p).all();score[k][0]+=float(F.cross_entropy(p.flatten(0,1),y.flatten(),reduction='sum'));score[k][1]+=int((p.argmax(-1)==y).sum());score[k][2]+=y.numel()
  r['eval'][str(t)]={k:{'ppl':math.exp(v[0]/v[2]),'accuracy':v[1]/v[2],'tokens':v[2]} for k,v in score.items()};save();print('eval',t,{k:round(v['ppl'],3) for k,v in r['eval'][str(t)].items()},flush=True)
 for t in (64,256,1024,4096):
  x=test[:t][None];fn={'full':lambda:host(x,0),'local':lambda:host(x,WINDOW)}
  for k,m in mods.items():fn[k]=(lambda m=m:host.head(m(host.features(x,WINDOW)))) if k.startswith('mlp') else (lambda m=m:host.head(m(host.features(x,WINDOW))[0]))
  ts={k:[] for k in fn}
  for f in fn.values():f()
  for j in range(5):
   keys=list(fn);keys=keys[j:]+keys[:j]
   for k in keys:
    st=time.perf_counter();fn[k]();ts[k].append((time.perf_counter()-st)*1000)
  r['times'][str(t)]={k:{'median_ms':statistics.median(v),'raw_ms':v} for k,v in ts.items()};save();print('time',t,{k:round(v['median_ms'],3) for k,v in r['times'][str(t)].items()},flush=True)
 x=test[:4096][None];h=host.features(x,WINDOW)
 for k in ('original','long_carry','adaptive_carry','gated_read_carry'):
  m=mods[k];full,s0=m(h);s=None;arr=[]
  for c in h.split(128,1):v,s=m(c,s);arr.append(v)
  r['checks'][k]['chunk_max']=float((full-torch.cat(arr,1)).abs().max());r['checks'][k]['max_A']=float(s.A.abs().max())
 save();r['complete']=True;save();print('DONE',flush=True)
evaluate()
