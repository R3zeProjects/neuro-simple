import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent;SRC=ROOT.parent/'BPCN_512_Transfer_Lab';sys.path.append(str(SRC))
import torch
import transfer_lab as tl
from brain import get_data
from native512_backend import NativeISB,NativePlan
torch.set_num_threads(1);torch.set_num_interop_threads(1);tl.D=64;tl.L=2
@torch.no_grad()
def main():
 rows=[]
 for seed in (11,22):
  torch.manual_seed(seed);m=tl.TransferModel('mlp','cold',seed);m.load_state_dict(torch.load(SRC/'compact'/f'mlp_warm_{seed}.pt',weights_only=True));m.eval();c=m.block.core
  n=64;t=1024;x,y=get_data('triple',n,128000+seed,24);g=torch.Generator().manual_seed(134000+seed);z=torch.zeros(n,t-24,24);ii=torch.arange(t-24)[None].expand(n,-1);rr=torch.arange(n)[:,None].expand(-1,t-24);z[rr,ii,torch.randint(4,(n,t-24),generator=g)]=1;z[rr,ii,4+torch.randint(4,(n,t-24),generator=g)]=1;z[:,:,10]=torch.randint(2,(n,t-24),generator=g).float()*2-1;z[rr,ii,18+torch.randint(3,(n,t-24),generator=g)]=1
  cases={};q=x[:,-1,:4].argmax(1);new=(y[:,0]+torch.randint(1,4,(n,),generator=g))%4
  for writes in (1,4,16,64):
   zz=z.clone();lab=y.clone();lab[:,0]=new
   # Repeated marked writes to all four keys, last write always changes queried key.
   pos=torch.linspace(0,t-25,writes).long();keys=torch.randint(4,(n,writes),generator=g);vals=torch.randint(4,(n,writes),generator=g);keys[:,-1]=q;vals[:,-1]=new
   for j,pp in enumerate(pos):
    zz[:,pp,:10]=0;zz[torch.arange(n),pp,keys[:,j]]=1;zz[torch.arange(n),pp,4+vals[:,j]]=1;zz[:,pp,8]=1
   cases[writes]=(torch.cat((x[:,:23],zz,x[:,23:]),1),lab)
  for mode,dec,pol in [('original',.995,0),('no_decay',1.,0),('adaptive',.995,2)]:
   c.fast_decay=dec;c.memory_policy=pol;p=NativePlan(c,5,1,16);c.native_plan=p;c.__class__=NativeISB
   for writes,(xx,yy) in cases.items():
    o=torch.cat([m(b)[0][:,-1] for b in xx.split(8)]);pred=o[:,:4].argmax(1);row={'seed':seed,'writes':writes,'mode':mode,'new_correct':int((pred==yy[:,0]).sum()),'old_retained':int((pred==y[:,0]).sum()),'n':n};rows.append(row);print(row,flush=True)
   p.close()
 (ROOT/'rewrite.json').write_text(json.dumps(rows,indent=2))
main()
