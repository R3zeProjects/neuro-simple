import time,math,json,statistics
from text_models import *
from native512_backend import NativeISB,NativePlan
from isb import State
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(11)
OLD=ROOT.parent/'BPCN_Text_Context_Lab';host=Host();host.load_state_dict(torch.load(OLD/'text_host.pt',weights_only=True));host.eval().requires_grad_(False);m=Mem();m.load_state_dict(torch.load(OLD/'bpcn.pt',weights_only=True));m.core.memory_policy=2
STEPS=24;BS=6;LEN=256;CHUNK=64
g=torch.Generator().manual_seed(78123);batches=[]
with torch.no_grad():
 for _ in range(STEPS):
  x,y=batch(g,BS,LEN);batches.append((host.features(x,WINDOW),y))
def state(s,mode):
 if s is None or mode=='carry':return s
 if mode=='reset':return None
 if mode=='A_only':return State(torch.zeros_like(s.h),torch.zeros_like(s.m),s.A,s.started)
 raise ValueError(mode)
opt=torch.optim.AdamW(m.parameters(),lr=.0008);st=time.perf_counter();hist=[]
for j,(h,y) in enumerate(batches):
 opt.zero_grad(set_to_none=True);s=None;total=0.
 for z,t in zip(h.split(CHUNK,1),y.split(CHUNK,1)):
  q,s=m(z,state(s,'A_only'));s=s.detach();l=ce(host.head(q),t)/4;l.backward();total+=float(l.detach())
 torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step();m.core.project();hist.append(total)
 if (j+1)%8==0:print('train',j+1,statistics.mean(hist[-8:]),time.perf_counter()-st,flush=True)
r={'train':{'seconds':time.perf_counter()-st,'tokens':STEPS*BS*LEN,'losses':hist},'eval':{},'time':{}};m.eval();torch.save(m.state_dict(),ROOT/'two_contour.pt')
@torch.no_grad()
def run():
 h=host.features(test[:64][None],WINDOW);ref,s0=m(h);p=NativePlan(m.core,5,1,16);m.core.native_plan=p;m.core.__class__=NativeISB;out,s1=m(h);r['native_logit_max']=float((host.head(ref)-host.head(out)).abs().max());assert r['native_logit_max']<.01
 def forward(h,mode):
  if mode=='carry':return m(h)[0]
  ss=None;out=[]
  for z in h.split(CHUNK,1):q,ss=m(z,state(ss,mode));out.append(q)
  return torch.cat(out,1)
 for t in (64,256,1024,4096):
  n=min(16,(len(test)-1)//t);score={k:[0.,0,0] for k in ('carry','reset','A_only')}
  for j in range(n):
   a=test[j*t:j*t+t+1][None];h=host.features(a[:,:-1],WINDOW);y=a[:,1:]
   for k,v in score.items():
    z=host.head(forward(h,k));v[0]+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));v[1]+=int((z.argmax(-1)==y).sum());v[2]+=y.numel()
  r['eval'][str(t)]={k:{'ppl':math.exp(v[0]/v[2]),'accuracy':v[1]/v[2],'tokens':v[2]} for k,v in score.items()};print('eval',t,r['eval'][str(t)],flush=True)
  x=test[:t][None];times=[]
  for j in range(6):
   st=time.process_time();host.head(forward(host.features(x,WINDOW),'A_only'));ms=1000*(time.process_time()-st)
   if j:times.append(ms)
  r['time'][str(t)]={'median_cpu_ms':statistics.median(times),'raw_ms':times};(ROOT/'two_contour.json').write_text(json.dumps(r,indent=2))
 p.close();r['complete']=True;(ROOT/'two_contour.json').write_text(json.dumps(r,indent=2));print('DONE',flush=True)
run()
