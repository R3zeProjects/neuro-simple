import sys,os,time,json,statistics,resource,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parent; SRC=Path(os.environ.get('BPCN_SOURCE',ROOT.parent/'BPCN_512_Transfer_Lab'));sys.path.insert(0,str(SRC));os.chdir(SRC)
import torch
from torch import nn
from torch.nn import functional as F
from isb import HostLayer,Adapter
from training import set_mode
from brain import get_data,loss
from compute import intermediate,counts
from optimize import stress_data
from native512_backend import NativeISB,NativePlan
D=1024;L=12;WIN=8;SEED=11
threads=int(os.environ.get('THREADS','4'));torch.set_num_threads(threads);torch.set_num_interop_threads(1);torch.manual_seed(SEED)
class Backbone(nn.Module):
 def __init__(self):
  super().__init__();self.embed=nn.Linear(24,D);self.layers=nn.ModuleList(HostLayer(D,heads=16) for _ in range(L));self.norm=nn.LayerNorm(D)
 def forward(self,x,win):
  t=x.shape[1];pos=torch.arange(t,dtype=x.dtype)[:,None];freq=torch.exp(-torch.arange(0,D,2,dtype=x.dtype)*(9.21034/D));pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2);h=self.embed(x)+.1*pe
  for layer in self.layers:h=layer(h,win)
  return self.norm(h)
def nparam(m):return sum(p.numel() for p in m.parameters())
def taskloss(p,x,y,s,r):
 sm=x[:,:,11]>0;rm=(x[:,:,21]+x[:,:,22])>0
 return loss(p[:,-1],y,'triple')+.25*(F.cross_entropy(p[:,:,4:11][sm],s[sm])+F.cross_entropy(p[:,:,11:][rm],r[rm]))
def metrics(p,y):
 q=torch.stack([a.argmax(-1) for a in p[:,-1].split((4,7,5),-1)],1);ok=q==y
 return dict(n=len(y),memory=int(ok[:,0].sum()),sum=int(ok[:,1].sum()),rules=int(ok[:,2].sum()),joint=int(ok.all(1).sum()))
def log(*a):print(*a,flush=True)
res={'env':{'torch':torch.__version__,'threads':threads,'cpu':open('/proc/cpuinfo').read().split('model name\t: ')[1].split('\n')[0],'cuda':torch.cuda.is_available()},'seed':SEED,'d':D,'layers':L,'window':WIN,'pretrain':[],'heads':{},'metrics':{},'times':{}}
def save(): (ROOT/'results.json').write_text(json.dumps(res,indent=2))
host=Backbone();head=nn.Linear(D,16);res['host_params']=nparam(host)+nparam(head);log('parameters',res['host_params']);save()
x,y=get_data('triple',64,81001,24);s,r=intermediate(x,y);opt=torch.optim.SGD(list(host.parameters())+list(head.parameters()),lr=.015)
for i in range(8):
 idx=slice(i*8,(i+1)*8);st=time.perf_counter();opt.zero_grad(set_to_none=True);p=head(host(x[idx],0));l=taskloss(p,x[idx],y[idx],s[idx],r[idx]);l.backward();torch.nn.utils.clip_grad_norm_(list(host.parameters())+list(head.parameters()),1.);opt.step();res['pretrain'].append({'step':i+1,'loss':float(l.detach()),'wall_s':time.perf_counter()-st});log('pretrain',res['pretrain'][-1]);save()
opt.zero_grad(set_to_none=True);del opt,p,l
host.eval().requires_grad_(False);head0=copy.deepcopy(head)
xt,yt=get_data('triple',128,81002,24);ss,rr=intermediate(xt,yt)
@torch.no_grad()
def features(x,win,batch=8):return torch.cat([host(z,win) for z in x.split(batch)])
st=time.perf_counter();hf=features(xt,0);hl=features(xt,WIN);res['feature_wall_s']=time.perf_counter()-st;log('cached features',res['feature_wall_s']);save()
base=copy.deepcopy(head0);bphead=copy.deepcopy(head0);coldhead=copy.deepcopy(head0)
torch.manual_seed(121);bp=Adapter(D,512,311);cold=copy.deepcopy(bp)
sd=torch.load(SRC/'transformer_warm_11.pt',weights_only=True);bp.core.load_state_dict({k.removeprefix('block.core.'):v for k,v in sd.items() if k.startswith('block.core.')});del sd
for b in (bp,cold):set_mode(b.core,'BE_train')
res['block_params']=nparam(bp);res['total_bp_params']=res['host_params']+nparam(bp);res['block_active_est']=nparam(bp)+counts(bp.core)[1]-counts(bp.core)[0];res['state_bytes']=6144;save()
for name,h,b in [('baseline',base,None),('warm',bphead,bp),('cold',coldhead,cold)]:
 params=list(h.parameters())+(list(b.parameters()) if b else []);o=torch.optim.Adam(params,lr=.002);hist=[];st=time.perf_counter();rng=torch.Generator().manual_seed(410)
 for ep in range(4):
  tot=0.
  for idx in torch.randperm(len(xt),generator=rng).split(16):
   o.zero_grad(set_to_none=True);xx=xt[idx];yy=yt[idx]
   if b is None:l=.5*(taskloss(h(hf[idx]),xx,yy,ss[idx],rr[idx])+taskloss(h(hl[idx]),xx,yy,ss[idx],rr[idx]))
   else:
    z,_,aux=b(hl[idx],xx,None);l=taskloss(h(z),xx,yy,ss[idx],rr[idx])+.05*aux/(xx.shape[1]-1)
   l.backward();torch.nn.utils.clip_grad_norm_(params,1.);o.step()
   if b is not None:b.core.project()
   tot+=float(l.detach())*len(idx)
  hist.append(tot/len(xt));log('adapt',name,ep+1,hist[-1])
 res['heads'][name]={'steps':32,'wall_s':time.perf_counter()-st,'loss':hist,'trainable_params':sum(p.numel() for p in params)};o.zero_grad(set_to_none=True);del o,l;save()
del hf,hl
base.eval();bphead.eval();coldhead.eval();bp.eval();cold.eval()
torch.save({'baseline':base.state_dict(),'warm_head':bphead.state_dict(),'warm':bp.state_dict(),'cold_head':coldhead.state_dict(),'cold':cold.state_dict()},ROOT/'heads.pt')
plans={}
with torch.no_grad():
 for name,b in [('warm',bp),('cold',cold)]:
  p=NativePlan(b.core,5,1,16);plans[name]=p;b.core.__class__=NativeISB;b.core.native_plan=p
 res['native_plan_bytes']=plans['warm'].plan_bytes;res['torch_plan_bytes']=sum(z.numel()*4 for z in (plans['warm'].input_weight,plans['warm'].gh));save()
@torch.no_grad()
def test(case,x,y):
 st=time.perf_counter();agg={k:{'n':0,'memory':0,'sum':0,'rules':0,'joint':0} for k in ('full','local','warm','cold')};err=0.;dis=0;total=0
 for xx,yy in zip(x.split(4),y.split(4)):
  hf=host(xx,0);hl=host(xx,WIN);out={'full':base(hf),'local':base(hl)}
  for name,b,h in [('warm',bp,bphead),('cold',cold,coldhead)]:
   z,_,_=b(hl,xx,None);out[name]=h(z)
  if case=='96' and total==0:
   set_mode(bp.core,'BE_train');z,_,_=bp(hl,xx,None);ref=bphead(z);bp.core.__class__=NativeISB;bp.core.native_plan=plans['warm'];err=float((ref-out['warm']).abs().max());dis=int((torch.stack([a.argmax(-1) for a in ref[:,-1].split((4,7,5),-1)],-1)!=torch.stack([a.argmax(-1) for a in out['warm'][:,-1].split((4,7,5),-1)],-1)).sum())
  total+=len(xx)
  for k,p in out.items():
   for field,v in metrics(p,yy).items():agg[k][field]+=v
 res['metrics'][case]=agg;res.setdefault('verification',{})[case]={'sample_logit_error':err,'sample_class_disagreements':dis,'verification_examples':4 if case=='96' else 0};log('test',case,agg,'s',time.perf_counter()-st);save()
for case,xx,yy in [('24',*get_data('triple',32,91024,24)),('96',*get_data('triple',32,91096,96)),('96_16',*stress_data(32,91996,96,16)),('384_64',*stress_data(8,91384,384,64))]:test(case,xx,yy)
@torch.no_grad()
def run(k,x):
 h=host(x,0 if k=='full' else WIN)
 if k=='warm':h,_,_=bp(h,x,None);return bphead(h)
 return base(h)
for t,batch in [(24,1),(96,1),(384,1),(96,8),(384,4),(1024,1)]:
 if t==1024:xx=stress_data(batch,921024,t,64)[0]
 elif t==384:xx=stress_data(batch,92384,t,64)[0]
 else:xx=get_data('triple',batch,92000+t,t)[0]
 keys=['full','local','warm'];times={k:[] for k in keys}
 for k in keys:run(k,xx)
 for j in range(3):
  for k in keys[j:]+keys[:j]:
   st=time.perf_counter();run(k,xx);times[k].append((time.perf_counter()-st)*1000)
 res['times'][f'{t}_{batch}']={k:{'median_ms':statistics.median(v),'raw_ms':v} for k,v in times.items()};log('time',t,batch,res['times'][f'{t}_{batch}']);save()
res['rss_peak_mib_process']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024;res['complete']=True;save();log('DONE')
