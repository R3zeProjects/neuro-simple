import json, torch
from isb import FullISB
from native512_backend import NativeISB,NativePlan
from brain import get_data
from transfer_lab import transplant
from pathlib import Path
torch.set_num_threads(1);torch.manual_seed(19);res=[]
for seed in (11,22):
 c=FullISB(512,seed+300).eval();info=transplant(c,seed);plans={k:NativePlan(c,5,1,a) for k,a in [('exact',0),('poly',16)]}
 for typ in ('binary','fractional'):
  x,_=get_data('triple',3,90,24)
  if typ=='fractional':
   x=torch.randn(3,24,24)*.3;x[:,:,11]=torch.rand(3,24);x[:,:,21:23]=torch.rand(3,24,2);x[:,::3,11]=0;x[:,::4,21:23]=0;x[:,:,18:21]=torch.rand(3,24,3)
  c.__class__=FullISB
  with torch.no_grad():
   p=c(x)
   for k,v in plans.items():
    c.__class__=NativeISB;c.native_plan=v;q=c(x);assert all(torch.isfinite(z).all() for z in (q[0],q[1],q[2].h,q[2].m,q[2].A,q[3]));err=[float((a-b).abs().max()) for a,b in zip((p[0],p[1],*p[2][:3],p[3]),(q[0],q[1],*q[2][:3],q[3]))];res.append(dict(seed=seed,inputs=typ,mode=k,hidden=err[0],logit=err[1],h=err[2],m=err[3],A=err[4],aux=err[5],topology=info));assert err[1]<.002
 for v in plans.values():v.close()
 # Plan must not silently use stale weights.
 c.__class__=FullISB;p=NativePlan(c,5,1,16)
 with torch.no_grad():c.input.bias.add_(1e-5)
 try:p.check(c);raise AssertionError('stale plan accepted')
 except RuntimeError as e:assert 'stale plan' in str(e)
 p.close()
Path('port_verification.json').write_text(json.dumps(res,indent=2));print('PASS',len(res),'max logit',max(x['logit'] for x in res))
