# Additional frozen-backbone control and causal state ablation. Recreate same shared backbone.
from pathlib import Path
p=Path(__file__).with_name('benchmark100.py');exec(p.read_text().split("res={'env'")[0])
root=ROOT;host=Backbone();head=nn.Linear(D,16)
x,y=get_data('triple',64,81001,24);s,r=intermediate(x,y);opt=torch.optim.SGD(list(host.parameters())+list(head.parameters()),lr=.015)
for i in range(8):
 idx=slice(i*8,(i+1)*8);opt.zero_grad(set_to_none=True);l=taskloss(head(host(x[idx],0)),x[idx],y[idx],s[idx],r[idx]);l.backward();torch.nn.utils.clip_grad_norm_(list(host.parameters())+list(head.parameters()),1.);opt.step()
opt.zero_grad(set_to_none=True);del opt,l;host.eval().requires_grad_(False)
sd=torch.load(root/'heads.pt',weights_only=True);base=copy.deepcopy(head);base.load_state_dict(sd['baseline']);base.eval();warmhead=copy.deepcopy(head);warmhead.load_state_dict(sd['warm_head']);warmhead.eval();bp=Adapter(D,512,311);bp.load_state_dict(sd['warm']);bp.eval();del sd
with torch.no_grad():
 plan=NativePlan(bp.core,5,1,16);bp.core.__class__=NativeISB;bp.core.native_plan=plan
# MLP adapter with nearly same count as the BPCN adapter (890341 vs 890345), raw protocol as additional input.
class MLPAdapter(nn.Module):
 def __init__(self):super().__init__();self.a=nn.Linear(D+24,429);self.b=nn.Linear(429,D)
 def forward(self,h,x):return h+self.b(F.gelu(self.a(torch.cat((h,x),-1))))
torch.manual_seed(121);mlp=MLPAdapter();mh=copy.deepcopy(head);params=list(mlp.parameters())+list(mh.parameters());o=torch.optim.Adam(params,lr=.002)
xt,yt=get_data('triple',128,81002,24);ss,rr=intermediate(xt,yt)
@torch.no_grad()
def features(x,win):return torch.cat([host(z,win) for z in x.split(8)])
hf=features(xt,0);hl=features(xt,WIN);rng=torch.Generator().manual_seed(410);history=[];st=time.perf_counter()
for ep in range(4):
 total=0.
 for idx in torch.randperm(len(xt),generator=rng).split(16):
  o.zero_grad(set_to_none=True);xx=xt[idx];l=.5*(taskloss(mh(mlp(hf[idx],xx)),xx,yt[idx],ss[idx],rr[idx])+taskloss(mh(mlp(hl[idx],xx)),xx,yt[idx],ss[idx],rr[idx]));l.backward();torch.nn.utils.clip_grad_norm_(params,1.);o.step();total+=float(l.detach())*len(idx)
 history.append(total/len(xt));log('matched adapter',ep+1,history[-1])
res={'matched_adapter_params':nparam(mlp),'trainable_params':nparam(mlp)+nparam(mh),'training_wall_s':time.perf_counter()-st,'history':history,'cases':{}};del hf,hl,o;mlp.eval();mh.eval()
@torch.no_grad()
def test(case,x,y):
 agg={k:{'n':0,'memory':0,'sum':0,'rules':0,'joint':0} for k in ('full_base','local_base','mlp_full','mlp_local','bp_full_state','bp_chunk_carry','bp_chunk_reset')};err=0.
 for xx,yy in zip(x.split(4),y.split(4)):
  hf=host(xx,0);hl=host(xx,WIN);z,_,_=bp(hl,xx,None);ref=warmhead(z);carry=[];reset=[];st=None
  for j in range(0,xx.shape[1],WIN):
   z,st,_=bp(hl[:,j:j+WIN],xx[:,j:j+WIN],st);carry.append(warmhead(z));z,_,_=bp(hl[:,j:j+WIN],xx[:,j:j+WIN],None);reset.append(warmhead(z))
  carry=torch.cat(carry,1);reset=torch.cat(reset,1);err=max(err,float((ref-carry).abs().max()));preds={'full_base':base(hf),'local_base':base(hl),'mlp_full':mh(mlp(hf,xx)),'mlp_local':mh(mlp(hl,xx)),'bp_full_state':ref,'bp_chunk_carry':carry,'bp_chunk_reset':reset}
  for k,p in preds.items():
   for field,v in metrics(p,yy).items():agg[k][field]+=v
 res['cases'][case]={'counts':agg,'carry_max_logit_error':err};(root/'controls.json').write_text(json.dumps(res,indent=2));log('control',case,agg,'carry error',err)
for case,xx,yy in [('96',*get_data('triple',32,91096,96)),('96_16',*stress_data(32,91996,96,16))]:test(case,xx,yy)
res['complete']=True;(root/'controls.json').write_text(json.dumps(res,indent=2));torch.save({'mlp':mlp.state_dict(),'head':mh.state_dict()},root/'matched_mlp.pt');plan.close();log('DONE')
