"""SVYAZ selective address + dedicated FPN task readout. Inherited cells untouched."""
from selective_model import *
class GroupModel(SelectiveModel):
    def __init__(self,base):
        super().__init__(base);self.sum_head=nn.Linear(48,7);self.rule_head=nn.Linear(48,5);self.fpn_mix=nn.Parameter(torch.full((2,),-1.0))
    def group_features(self,x,state=None,offset=0):
        b=self.base;d=b.embed.out_features;pos=torch.arange(offset,offset+x.shape[1],device=x.device,dtype=x.dtype)[:,None];freq=torch.exp(-torch.arange(0,d,2,device=x.device,dtype=x.dtype)*(9.21034/d));pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2)
        h=b.embed(x)+.1*pe
        for layer in b.layers:h=layer(h,tl.WIN)
        block=b.block;inp=x+.25*block.encode(h).tanh()*block.data_mask
        z,p,s,a,r=block.core.forward_with_reads(inp,state)
        out=b.head(h+block.decode(torch.cat((z,p),-1)))
        return out,s,a/max(1,x.shape[1]-1),r,z[:,:,96:144],z[:,:,144:192]
    def group_combine(self,out,r,su,ru,x):
        out=self.combine(out,r,x[:,:,9:10]);p=self.fpn_mix.sigmoid();a=out[:,:,4:11];b=out[:,:,11:16];a=a+x[:,:,12:13]*(1-p[0])*(self.sum_head(su)-a);b=b+x[:,:,23:24]*(1-p[1])*(self.rule_head(ru)-b);return torch.cat((out[:,:,:4],a,b),-1)
    def forward(self,x,state=None,offset=0):
        out,s,a,r,su,ru=self.group_features(x,state,offset);return self.group_combine(out,r,su,ru,x),s,a

def load_group(seed,native=True,trained=True):
    m=new_model(seed,native=native);g=GroupModel(m.base).eval();s=torch.load(ROOT/'checkpoints'/f'selective_{seed}.pt',weights_only=True);g.assoc_head.load_state_dict(s['head']);g.read_mix.data.copy_(s['mix'])
    if trained:
        s=torch.load(ROOT/'checkpoints'/f'group_{seed}.pt',weights_only=True);g.sum_head.load_state_dict(s['sum']);g.rule_head.load_state_dict(s['rules']);g.fpn_mix.data.copy_(s['mix'])
    return g
