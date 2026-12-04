"""Task-facing associative retrieval head: neural readout, explicit query interface.
No stored expected labels, and no use of target values from the query itself.
"""
from address_core import *
from native_address import *
from smoke import load
import transfer_lab as tl
class SelectiveModel(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base;self.assoc_head=nn.Linear(32,4);self.read_mix=nn.Parameter(torch.tensor(-2.2));self.last_reads=None
    def features(self,x,state=None,offset=0):
        b=self.base;d=b.embed.out_features;pos=torch.arange(offset,offset+x.shape[1],device=x.device,dtype=x.dtype)[:,None];freq=torch.exp(-torch.arange(0,d,2,device=x.device,dtype=x.dtype)*(9.21034/d));pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2)
        h=b.embed(x)+.1*pe
        for layer in b.layers:h=layer(h,tl.WIN)
        block=b.block;inp=x+.25*block.encode(h).tanh()*block.data_mask
        z,p,s,a,r=block.core.forward_with_reads(inp,state)
        out=b.head(h+block.decode(torch.cat((z,p),-1)))
        return out,s,a/max(1,x.shape[1]-1),r
    def combine(self,out,read,query):
        p=self.read_mix.sigmoid();r=self.assoc_head(read);mem=out[:,:,:4]+query*(1-p)*(r-out[:,:,:4]);return torch.cat((mem,out[:,:,4:]),-1)
    def forward(self,x,state=None,offset=0):
        out,s,a,r=self.features(x,state,offset);return self.combine(out,r,x[:,:,9:10]),s,a

def new_model(seed,mode='query',host='mlp',use_trained=True,native=True):
    b=load(seed,host);c=b.block.core;merge_from(c,True)
    if use_trained and host=='mlp':b.load_state_dict(torch.load(ROOT/'checkpoints'/f'svyaz_{seed}.pt',weights_only=True))
    address_from(c,mode)
    if native:
        plan=AddressPlan(c,5,1,16);c.native_plan=plan;c.__class__=NativeAddress
    torch.manual_seed(seed+50001);return SelectiveModel(b).eval()
