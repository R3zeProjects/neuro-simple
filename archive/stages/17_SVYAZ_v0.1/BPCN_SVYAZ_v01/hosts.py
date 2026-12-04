"""Frozen checkpoint integration checks for CNN and Transformer, plus text carry/reset."""
from svyaz import *
from smoke import load
from experiment import native,assess,make_case
from native_merge import MergePlan,NativeMerge
from native512_backend import NativePlan,NativeISB
import math,time,json
from isb import HostLayer,FullISB
from training import set_mode
import os

def count(m):return sum(p.numel() for p in m.parameters())
@torch.no_grad()
def structured():
    out={}
    for host in ('conv','transformer'):
        m=load(11,host);c=m.block.core
        x,y=make_case(32,400221,256);p=native(m,'amp');a=assess(m,x,y);p.close()
        merge_from(c,True);p=native(m,'merge_init');b=assess(m,x,y);p.close()
        out[host]={'amp':a,'merge_init':b,'params':count(m)};print(host,out[host],flush=True)
    return out
D=96;WINDOW=16
class TextHost(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Embedding(256,D);self.layers=nn.ModuleList(HostLayer(D,4) for _ in range(4));self.norm=nn.LayerNorm(D);self.head=nn.Linear(D,256,bias=False);self.head.weight=self.embed.weight
    def features(self,x,win=16):
        pos=torch.arange(x.shape[1],dtype=torch.float32)[:,None];freq=torch.exp(-torch.arange(0,D,2,dtype=torch.float32)*(9.21034/D));pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2);h=self.embed(x)+.1*pe
        for layer in self.layers:h=layer(h,win)
        return self.norm(h)
class TextMem(nn.Module):
    def __init__(self):
        super().__init__();self.core=FullISB(512,311);self.enc=nn.Linear(D,24);self.dec=nn.Linear(528,D);self.readgate=nn.Linear(D,1)
    def encode(self,h):
        a=self.enc(h);p=a[:,:,22:23].sigmoid();gate=(p>.5).float()+(p-p.detach());return torch.cat((a[:,:,:8].tanh(),a[:,:,8:10].sigmoid(),a[:,:,10:11].tanh(),a[:,:,11:13].sigmoid(),a[:,:,13:18].tanh(),a[:,:,18:21].softmax(-1),a[:,:,21:22].sigmoid(),gate,a[:,:,23:24].sigmoid()),-1)
    def forward(self,h,s=None,reset=False):
        a=self.encode(h)
        if reset:
            hs=[];ps=[]
            for z in a.split(WINDOW,1):
                zz,p,s,_=self.core(z,None);hs.append(zz);ps.append(p)
            z,p=torch.cat(hs,1),torch.cat(ps,1)
        else:z,p,s,_=self.core(a,s)
        return h+2*self.readgate(h).sigmoid()*self.dec(torch.cat((z,p),-1)),s
@torch.no_grad()
def text_eval():
    data=Path(os.environ.get('CORPUS_DIR','/opt/pyvenv/lib/python3.13/site-packages/gensim/test/test_data'))
    test=torch.tensor(list((data/'lee.cor').read_bytes()),dtype=torch.long)
    host=TextHost().eval();host.load_state_dict(torch.load(ROOT/'checkpoints/text_host.pt',weights_only=True))
    m=TextMem().eval();m.load_state_dict(torch.load(ROOT/'checkpoints/gated_read_carry.pt',weights_only=True));c=m.core;c.memory_policy=2
    c.fast_decay=.995;out={};plans=[]
    for mode in ('amp','merge_init'):
        if mode=='amp':p=NativePlan(c,5,1,16);c.__class__=NativeISB
        else:merge_from(c,True);p=MergePlan(c,5,1,16);c.__class__=NativeMerge
        c.native_plan=p
        for T in (256,4096):
            n=min(16,(len(test)-1)//T);tot={k:[0.,0,0] for k in ('carry','reset')}
            for j in range(n):
                z=test[j*T:j*T+T+1][None];h=host.features(z[:,:-1]);y=z[:,1:]
                for name in tot:
                    r,_=m(h,reset=name=='reset');q=host.head(r);tot[name][0]+=float(F.cross_entropy(q.flatten(0,1),y.flatten(),reduction='sum'));tot[name][1]+=int((q.argmax(-1)==y).sum());tot[name][2]+=y.numel()
            out[f'{mode}_{T}']={k:{'ppl':math.exp(v[0]/v[2]),'top1':v[1]/v[2],'bytes':v[2]} for k,v in tot.items()};print(mode,T,out[f'{mode}_{T}'],flush=True)
        p.close()
    return out
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);r={'structured':structured()};(ROOT/'hosts.json').write_text(json.dumps(r,indent=2));r['text']=text_eval();(ROOT/'hosts.json').write_text(json.dumps(r,indent=2))
