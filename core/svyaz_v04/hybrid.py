"""SVYAZ v0.3 composition: legacy neural core plus a bounded independent fact bank.
Explicit events are observable inputs; no target values or parser heuristics in queries.
The sidecar exposes payloads to the caller, not an end-to-end text generator.
"""
from dataclasses import dataclass
from typing import Optional
import torch
from fact_memory import FactStore,KeyEncoder
from final_path import load_final,forward_last
@dataclass(frozen=True)
class FactEvent:
    step:int
    op:str
    key:Optional[bytes|str]=None
    value:Optional[bytes|str]=None
    view:Optional[object]=None
class HybridSVYAZ:
    def __init__(self,seed=11,capacity=64,encoder_path=None,threshold=.7,margin=.05,semantic=True):
        self.core=load_final(seed,compact=True,fused=True);self.store=FactStore(capacity,semantic=semantic);self.state=None;self.offset=0;self.encoder=None;self.threshold=threshold;self.margin=margin
        if encoder_path:
            self.encoder=KeyEncoder();self.encoder.load_state_dict(torch.load(encoder_path,weights_only=True));self.encoder.eval()
    def _encode(self,v):
        if v is None:return None
        if self.encoder is None:raise ValueError('no trained encoder configured')
        return self.encoder.encode(v)
    @torch.no_grad()
    def forward(self,x,events=(),last_only=True):
        if x.ndim!=3 or x.shape[0]!=1 or x.shape[1]<1 or x.shape[2]!=24:raise ValueError('one stream B=1,T>=1,24')
        events=list(events)
        if any(not isinstance(e.step,int) or not 0<=e.step<x.shape[1] or e.op not in ('write','read','semantic') for e in events) or any(a.step>b.step for a,b in zip(events,events[1:])):raise ValueError('ordered in-chunk events required')
        # Validate and encode external events before changing either state.
        prepared=[]
        for e in events:
            if e.op=='write':prepared.append((e,FactStore._bytes(e.key),FactStore._bytes(e.value),self._encode(e.view)))
            elif e.op=='read':prepared.append((e,FactStore._bytes(e.key),None,None))
            else:prepared.append((e,None,None,self._encode(e.view)))
        results=[]
        fn=forward_last if last_only else lambda m,x,s,o:m(x,s,o)
        p,new_state,aux=fn(self.core,x,self.state,self.offset)
        for e,k,v,f in prepared:
            if e.op=='write':res=self.store.put(k,v,f)
            elif e.op=='read':res=self.store.get(k)
            else:res=self.store.semantic(f,self.threshold,self.margin)
            results.append((self.offset+e.step,e.op,res))
        self.state=new_state;self.offset+=x.shape[1];return p,results,aux
    def text_session(self,checkpoint):
        from text_router_v2 import TextFactSession
        return TextFactSession(checkpoint,store=self.store)
    def reset(self):self.state=None;self.offset=0;self.store.clear()
    def close(self):self.store.close();self.core.base.block.core.native_plan.close()
