import os,sys,time,json,math,random,statistics,resource,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'BPCN_512_Transfer_Lab'
sys.path.append(str(SRC))
import torch
from torch import nn
from torch.nn import functional as F
from isb import HostLayer,FullISB
from training import set_mode
D=96;LAYERS=4;WINDOW=16;T=64;B=12
DATA=Path(os.environ.get('CORPUS_DIR','/opt/pyvenv/lib/python3.13/site-packages/gensim/test/test_data'))
def read(name):return torch.tensor(list((DATA/name).read_bytes()),dtype=torch.long)
train=read('lee_background.cor');test=read('lee.cor')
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
