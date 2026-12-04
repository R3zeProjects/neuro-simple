"""Final-only readout for event classification, not a token-generation path."""
import torch
from operator_train import load_final
from group_model import tl
@torch.no_grad()
def forward_last(model,x,state=None,offset=0):
    b=model.base; d=b.embed.out_features
    pos=torch.arange(offset,offset+x.shape[1],device=x.device,dtype=x.dtype)[:,None]
    freq=torch.exp(-torch.arange(0,d,2,device=x.device,dtype=x.dtype)*(9.21034/d))
    pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2)
    h=b.embed(x)+.1*pe
    for layer in b.layers:h=layer(h,tl.WIN)
    block=b.block; inp=x+.25*block.encode(h).tanh()*block.data_mask
    z,p,s,a,r=block.core.forward_with_reads(inp,state,last_only=True)
    out=b.head(h[:,-1:]+block.decode(torch.cat((z,p),-1)))
    return model.group_combine(out,r,z[:,:,96:144],z[:,:,144:192],x[:,-1:]),s,a/max(1,x.shape[1]-1)

@torch.no_grad()
def baseline_last(b,x,state=None,offset=0):
    d=b.embed.out_features;pos=torch.arange(offset,offset+x.shape[1],device=x.device,dtype=x.dtype)[:,None];freq=torch.exp(-torch.arange(0,d,2,device=x.device,dtype=x.dtype)*(9.21034/d));pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2)
    h=b.embed(x)+.1*pe
    for layer in b.layers:h=layer(h,tl.WIN)
    block=b.block;inp=x+.25*block.encode(h).tanh()*block.data_mask
    z,p,s,a=block.core(inp,state,last_only=True)
    return b.head(h[:,-1:]+block.decode(torch.cat((z,p),-1))),s,a/max(1,x.shape[1]-1)
