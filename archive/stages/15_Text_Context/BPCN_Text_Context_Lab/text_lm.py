import os,sys,time,json,math,random,statistics,resource,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SRC=Path(os.environ.get('BPCN_SOURCE',str(ROOT.parent/'BPCN_512_Transfer_Lab')))
sys.path.insert(0,str(SRC))
import torch
from torch import nn
from torch.nn import functional as F
from isb import HostLayer,FullISB
from training import set_mode
from native512_backend import NativeISB,NativePlan
THREADS=int(os.getenv('THREADS','2')); torch.set_num_threads(THREADS);torch.set_num_interop_threads(1)
SEED=11;torch.manual_seed(SEED)
D=96;LAYERS=4;WINDOW=16;T=64;B=12
DATA=Path(os.environ.get('CORPUS_DIR','/opt/pyvenv/lib/python3.13/site-packages/gensim/test/test_data'))
def read(name):return torch.tensor(list((DATA/name).read_bytes()),dtype=torch.long)
train=read('lee_background.cor');test=read('lee.cor')
res={'env':{'torch':torch.__version__,'threads':THREADS,'cuda':torch.cuda.is_available(),'cpu':open('/proc/cpuinfo').read().split('model name\t: ')[1].split('\n')[0]},'seed':SEED,'train_bytes':len(train),'test_bytes':len(test),'d':D,'layers':LAYERS,'window':WINDOW,'T':T,'batch':B,'training':{},'eval':{},'times':{}}
def save(): (ROOT/'lm_results.json').write_text(json.dumps(res,indent=2))
def log(*a):print(*a,flush=True)
class Host(nn.Module):
 def __init__(self):
  super().__init__();self.embed=nn.Embedding(256,D);self.layers=nn.ModuleList(HostLayer(D,4) for _ in range(LAYERS));self.norm=nn.LayerNorm(D);self.head=nn.Linear(D,256,bias=False);self.head.weight=self.embed.weight
 def features(self,x,win,offset=0):
  pos=torch.arange(offset,offset+x.shape[1],dtype=torch.float32)[:,None];freq=torch.exp(-torch.arange(0,D,2,dtype=torch.float32)*(9.21034/D));pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2);h=self.embed(x)+.1*pe
  for layer in self.layers:h=layer(h,win)
  return self.norm(h)
 def forward(self,x,win):return self.head(self.features(x,win))
class Mem(nn.Module):
 def __init__(self):
  super().__init__();self.core=FullISB(512,311);self.enc=nn.Linear(D,24);self.dec=nn.Linear(528,D);nn.init.normal_(self.dec.weight,std=.003);nn.init.zeros_(self.dec.bias)
  sd=torch.load(SRC/'transformer_warm_11.pt',weights_only=True);self.core.load_state_dict({k.removeprefix('block.core.'):v for k,v in sd.items() if k.startswith('block.core.')});set_mode(self.core,'BE_train')
  # All features learned from causal hidden representation. No task labels or hand-coded write events.
  with torch.no_grad():self.enc.bias[22]=-2
 def encode(self,h):
  a=self.enc(h);p=a[:,:,22:23].sigmoid();hard=(p>.5).float();gate=hard+(p-p.detach());return torch.cat((a[:,:,:8].tanh(),a[:,:,8:10].sigmoid(),a[:,:,10:11].tanh(),a[:,:,11:13].sigmoid(),a[:,:,13:18].tanh(),a[:,:,18:21].softmax(-1),a[:,:,21:22].sigmoid(),gate,a[:,:,23:24].sigmoid()),-1)
 def forward(self,h,s=None,reset=False):
  a=self.encode(h)
  if reset:
   hs=[];ps=[]
   for z in a.split(WINDOW,1):
    zz,p,s,_=self.core(z,None);hs.append(zz);ps.append(p)
   z,p=torch.cat(hs,1),torch.cat(ps,1)
  else:z,p,s,_=self.core(a,s)
  return h+self.dec(torch.cat((z,p),-1)),s
class MLP(nn.Module):
 def __init__(self,width):super().__init__();self.net=nn.Sequential(nn.Linear(D,width),nn.GELU(),nn.Linear(width,D));nn.init.normal_(self.net[-1].weight,std=.003);nn.init.zeros_(self.net[-1].bias)
 def forward(self,h):return h+self.net(h)
def nparam(m):return sum(p.numel() for p in m.parameters())
def ce(z,y):return F.cross_entropy(z.reshape(-1,256),y.reshape(-1))
def batch(g,bs=B,t=T):
 idx=torch.randint(0,len(train)-t-1,(bs,),generator=g)[:,None]+torch.arange(t+1)[None,:];z=train[idx];return z[:,:-1],z[:,1:]
if os.getenv('RESUME')=='1':
 res=json.loads((ROOT/'lm_results.json').read_text());host=Host();host.load_state_dict(torch.load(ROOT/'text_host.pt',weights_only=True));host.eval().requires_grad_(False);mem=Mem();mem.load_state_dict(torch.load(ROOT/'bpcn.pt',weights_only=True));mem.eval();mlp=MLP(round((nparam(mem)-D)/(2*D+1)));mlp.load_state_dict(torch.load(ROOT/'mlp.pt',weights_only=True));mlp.eval()
else:
 host=Host();res['host_params']=nparam(host);g=torch.Generator().manual_seed(41001);opt=torch.optim.AdamW(host.parameters(),lr=.002);steps=int(os.getenv('HOST_STEPS','240'));st=time.perf_counter();hist=[]
 for j in range(steps):
  x,y=batch(g);opt.zero_grad(set_to_none=True);l=ce(host(x,WINDOW if j%2 else 0),y);l.backward();torch.nn.utils.clip_grad_norm_(host.parameters(),1);opt.step();hist.append(float(l.detach()))
  if (j+1)%40==0:log('host',j+1,statistics.mean(hist[-40:]),'s',round(time.perf_counter()-st,2))
 res['training']['host']={'steps':steps,'tokens':steps*B*T,'wall_s':time.perf_counter()-st,'last40_loss':statistics.mean(hist[-40:])};save();torch.save(host.state_dict(),ROOT/'text_host.pt');host.requires_grad_(False).eval();del opt
 mem=Mem();target=nparam(mem);mlp=MLP(round((target-D)/(2*D+1)));res['adapter_params']={'bpcn':target,'mlp':nparam(mlp)};save();g=torch.Generator().manual_seed(41002);ast=int(os.getenv('ADAPTER_STEPS','100'));feats=[]
 with torch.no_grad():
  for j in range(ast):
   x,y=batch(g);feats.append((host.features(x,WINDOW),y))
 for name,mod in [('mlp',mlp),('bpcn',mem)]:
  opt=torch.optim.AdamW(mod.parameters(),lr=.001 if name=='mlp' else .0008);st=time.perf_counter();hist=[]
  for j,(h,y) in enumerate(feats):
   opt.zero_grad(set_to_none=True);z=mod(h)[0] if name=='bpcn' else mod(h);l=ce(host.head(z),y);l.backward();torch.nn.utils.clip_grad_norm_(mod.parameters(),1);opt.step();
   if name=='bpcn':mod.core.project()
   hist.append(float(l.detach()))
   if (j+1)%20==0:log(name,j+1,statistics.mean(hist[-20:]),'s',round(time.perf_counter()-st,2))
  res['training'][name]={'steps':ast,'tokens':ast*B*T,'wall_s':time.perf_counter()-st,'last20_loss':statistics.mean(hist[-20:])};save();torch.save(mod.state_dict(),ROOT/(name+'.pt'));del opt
 mlp.eval();mem.eval();del feats
@torch.no_grad()
def eval_all():
 # Same held-out bytes, no target passed into any forward. Disjoint blocks within corpus.
 cases=[int(t) for t in os.getenv('EVAL_LENGTHS','64,256,1024,4096').split(',')];keys=['full','local','local_mlp','local_bpcn','local_bpcn_reset'];plan=None
 for t in cases:
  # Score nonoverlapping blocks from one independent corpus; leave last byte for target.
  n=min(16,max(1,(len(test)-1)//t));sums={k:0. for k in keys};hits={k:0 for k in keys};count=0
  for j in range(n):
   z=test[j*t:j*t+t+1][None];x,y=z[:,:-1],z[:,1:];full=host.features(x,0);loc=host.features(x,WINDOW)
   if plan is None:
    ref,_=mem(loc[:,:64]);plan=NativePlan(mem.core,5,1,16);mem.core.__class__=NativeISB;mem.core.native_plan=plan;nat,_=mem(loc[:,:64]);res['native_check']={'max_hidden_error':float((ref-nat).abs().max()),'max_logit_error':float((host.head(ref)-host.head(nat)).abs().max()),'class_disagreements':int((host.head(ref).argmax(-1)!=host.head(nat).argmax(-1)).sum()),'tokens':min(t,64)};save()
   outputs={'full':full,'local':loc,'local_mlp':mlp(loc),'local_bpcn':mem(loc)[0],'local_bpcn_reset':mem(loc,reset=True)[0]}
   for k,h in outputs.items():
    p=host.head(h);sums[k]+=float(F.cross_entropy(p.flatten(0,1),y.flatten(),reduction='sum'));hits[k]+=int((p.argmax(-1)==y).sum())
   count+=t
  res['eval'][str(t)]={k:{'tokens':count,'nll':sums[k]/count,'perplexity':math.exp(sums[k]/count),'accuracy':hits[k]/count,'bpc':sums[k]/count/math.log(2)} for k in keys};log('eval',t,res['eval'][str(t)]);save()
  x=test[:t][None];fn={'full':lambda:host(x,0),'local':lambda:host(x,WINDOW),'local_mlp':lambda:host.head(mlp(host.features(x,WINDOW))),'local_bpcn':lambda:host.head(mem(host.features(x,WINDOW))[0])};ts={k:[] for k in fn}
  for f in fn.values():f()
  for j in range(3):
   for k in list(fn)[j:]+list(fn)[:j]:
    st=time.perf_counter();fn[k]();ts[k].append((time.perf_counter()-st)*1000)
  res['times'][str(t)]={k:{'median_ms':statistics.median(v),'raw_ms':v} for k,v in ts.items()};log('time',t,res['times'][str(t)]);save()
res['state_bytes']=6144;eval_all();res['process_peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;res['complete']=True;save();log('DONE')
