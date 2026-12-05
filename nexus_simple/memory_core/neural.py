"""Small multi-head span and intent network. All surface fields are copied
from observed text. Labels enter only training. No vocabulary of object identities.
"""
from __future__ import annotations
import hashlib, re
from pathlib import Path
from functools import lru_cache
try:
    import torch
    from torch import nn
    from torch.nn import functional as F
    _BASE=nn.Module
except ImportError:
    torch=nn=F=None
    _BASE=object
from nexus_simple.memory_core.language import TOKEN, ALIASES, Proposal, relation_id, unsafe_write
MAX_T=48
K=10
VOCAB=4096
RELATIONS=tuple(ALIASES)
INTENTS=('reject','write','read')
ROLE={'E':1,'R':2,'V':3}
DEFAULT=Path(__file__).resolve().parents[1]/'bpcn'/'weights'/'router_11.pt'

@lru_cache(maxsize=20000)
def hash_feature(s):return 1+int.from_bytes(hashlib.blake2s(s.encode('utf-8'),digest_size=4).digest(),'little')%(VOCAB-1)

@lru_cache(maxsize=20000)
def features(token):
    s=token.casefold();p='^'+s+'$';g=['w:'+s, 'p:'+s[:2], 's:'+s[-2:], 'p3:'+s[:3], 's3:'+s[-3:], 'shape:'+('D' if s.isdigit() else 'A' if s.isalpha() else 'M'), 'case:'+str(token[:1].isupper())]
    grams=[p[i:i+3] for i in range(max(1,len(p)-2))]
    if grams:g+=['g:'+grams[i] for i in sorted(set((0,len(grams)//2,len(grams)-1)))]
    return tuple([hash_feature(a) for a in g][:K]+[0]*max(0,K-len(g)))

def encode(text):
    matches=list(TOKEN.finditer(text))
    if not matches or len(matches)>MAX_T:return None,matches
    return [features(m.group()) for m in matches],matches

def batch_encode(texts):
    x=torch.zeros((len(texts),MAX_T,K),dtype=torch.long);valid=[];spans=[]
    for i,t in enumerate(texts):
        fs,ms=encode(t);valid.append(fs is not None);spans.append(ms)
        if fs is not None:x[i,:len(fs)]=torch.tensor(fs,dtype=torch.long)
    return x,valid,spans

class Router(_BASE):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(VOCAB,32,padding_idx=0);self.proj=nn.Linear(32,64)
        self.sequence=nn.GRU(64,48,batch_first=True,bidirectional=True)
        self.tags=nn.Linear(96,4);self.attention=nn.Linear(96,1)
        self.intent=nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Linear(64,3))
        self.relation=nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Linear(64,len(RELATIONS)))
    def forward(self,x):
        mask=x[:,:,0]!=0
        z=self.emb(x).sum(-2)/(x.ne(0).sum(-1,keepdim=True).clamp_min(1))**.5
        h,_=self.sequence(self.proj(z).tanh())
        a=self.attention(h).squeeze(-1).masked_fill(~mask,-1e4).softmax(-1)
        pooled=(a[:,:,None]*h).sum(1)
        return self.intent(pooled),self.relation(pooled),self.tags(h)

class NeuralRouter:
    def __init__(self,checkpoint=DEFAULT):
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if ck['relations']!=list(RELATIONS) or ck['version']!=1:raise ValueError('incompatible router checkpoint')
        self.model=Router();self.model.load_state_dict(ck['state']);self.model.eval();self.threshold=float(ck['threshold'])
    @(torch.inference_mode() if torch is not None else (lambda f: f))
    def predict_many(self,texts):
        x,valid,spans=batch_encode(texts);ip,rp,tp=self.model(x)
        ips=ip.softmax(-1);rps=rp.softmax(-1);tps=tp.softmax(-1);out=[]
        for i,(text,ok,ms) in enumerate(zip(texts,valid,spans)):
            if not ok:out.append(Proposal('reject',reason='length'));continue
            op=int(ips[i].argmax());rel=int(rps[i].argmax());labels=tps[i,:len(ms)].argmax(-1).tolist()
            if op==0:out.append(Proposal('reject',confidence=float(ips[i,op]),route='neural',reason='intent'));continue
            if op==1 and unsafe_write(text):out.append(Proposal('reject',reason='uncertain/unsafe write'));continue
            fields={};scores=[float(ips[i,op]),float(rps[i,rel])]
            for k,id_ in ROLE.items():
                ids=[j for j,t in enumerate(labels) if t==id_]
                if ids and ids==list(range(ids[0],ids[-1]+1)):
                    fields[k]=text[ms[ids[0]].start():ms[ids[-1]].end()]
                    if k!='R':scores.append(float(tps[i,ids,id_].mean()))
            if not fields.get('E') or (op==1 and not fields.get('V')):
                out.append(Proposal('reject',reason='noncontiguous/missing span'));continue
            rel_id=RELATIONS[rel]
            # Surface relation can resolve an alias; arbitrary unknown relation needs explicit syntax.
            if 'R' in fields:
                rr=relation_id(fields['R'])
                if rr in ALIASES:
                    if rr!=rel_id:scores.append(float(rps[i,RELATIONS.index(rr)]))
                    rel_id=rr
            score=min(scores)
            if score<self.threshold:out.append(Proposal('reject',confidence=score,reason='low confidence'));continue
            out.append(Proposal(INTENTS[op],fields['E'],rel_id,fields.get('V','') if op==1 else '',score,'neural'))
        return out
    def predict(self,text):return self.predict_many([text])[0]
