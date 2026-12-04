"""Experimental text-to-fact router. Token tagging, not a general natural-language parser.
Unknown words share an input embedding; copied spans preserve unseen entities/values.
"""
import re, json, time, struct
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from fact_memory import FactStore,OK,MISS,FULL
ROOT=Path(__file__).parent
# (operation, tokenized surface pattern). E=entity, R=relation, V=value, no labels in input.
TRAIN=[(1,'the {R} of {E} is {V} .'),(1,'for {E} , the {R} is {V} .'),(1,'record {R} for {E} as {V} .'),(1,'set the {R} of {E} to {V} .'),(1,'{E} has {R} equal to {V} .'),(1,'{V} is the {R} of {E} .'),(2,'what is the {R} of {E} ?'),(2,'for {E} , what is the {R} ?'),(2,'find {R} for {E} .'),(2,'give the {R} of {E} .'),(2,'which {R} does {E} have ?'),(2,'tell me the {R} of {E} .'),(0,'we saw {E} yesterday .'),(0,'the report mentions {R} and {E} .'),(0,'do not record {R} for {E} as {V} .'),(0,'the {R} of {E} may be {V} .'),(0,'no update for {E} .'),(0,'the {R} of {E} is unknown .')]
OOD=[(1,'for {E} , set {R} to {V} .'),(1,'the {R} for {E} equals {V} .'),(1,'remember that {E} has {R} of {V} .'),(2,'for {E} , give the {R} .'),(2,'what {R} is recorded for {E} ?'),(2,'can you tell me {R} for {E} ?'),(0,'do not set the {R} of {E} to {V} .'),(0,'maybe the {R} for {E} is {V} .'),(0,'ignore {E} and {R} .')]
VOCAB={v:i+2 for i,v in enumerate(sorted(set(w for _,t in TRAIN for w in t.split() if not w.startswith('{'))))};MAX=32
ROLE={'{E}':1,'{R}':2,'{V}':3}
TOKEN=re.compile(r'\w+|[^\w\s]',re.UNICODE)
def tokenize(text):return [m.group() for m in TOKEN.finditer(text)]
def key(e,r):
    a,b=e.encode('utf-8'),r.encode('utf-8');return struct.pack('>H',len(a))+a+b
class Router(nn.Module):
    def __init__(self,vocab=None):
        super().__init__();self.vocab=dict(VOCAB if vocab is None else vocab);self.embedding=nn.Embedding(len(self.vocab)+2,32,padding_idx=0);self.conv=nn.ModuleList([nn.Conv1d(32,64,5,padding=2),nn.Conv1d(64,64,5,padding=4,dilation=2),nn.Conv1d(64,64,3,padding=4,dilation=4)]);self.tag=nn.Linear(64,4);self.op=nn.Linear(64,3)
    def forward(self,x):
        z=self.embedding(x).transpose(1,2)
        for c in self.conv:z=F.gelu(c(z))
        z=z.transpose(1,2);mask=x.ne(0);pool=(z*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp(min=1);return self.tag(z),self.op(pool)

def random_phrase(rng,n):
    alphabet='abcdefghjkmnpqrstuvwxyz23456789';return ' '.join(''.join(rng.choice(list(alphabet),size=int(rng.integers(3,8)))) for _ in range(n))
def sample_slots(rng):return {'{E}':random_phrase(rng,int(rng.integers(1,4))),'{R}':random_phrase(rng,int(rng.integers(1,3))),'{V}':random_phrase(rng,int(rng.integers(1,4)))}
def render(spec,slots):
    op,p=spec;words=[];tags=[]
    for w in p.split():
        if w in slots:
            vals=tokenize(slots[w]);words.extend(vals);tags.extend([ROLE[w] if op else 0]*len(vals))
        else:words.append(w);tags.append(0)
    return ' '.join(words),words,tags,op,slots

def data(rng,n,templates):return [render(templates[int(rng.integers(len(templates)))],sample_slots(rng)) for _ in range(n)]
def tensors(rows,vocab=None):
    vocab=VOCAB if vocab is None else vocab
    x=torch.zeros((len(rows),MAX),dtype=torch.long);y=torch.full((len(rows),MAX),-100,dtype=torch.long);o=[]
    for i,(_,words,tags,op,_) in enumerate(rows):
        if len(words)>MAX:raise ValueError('input too long')
        x[i,:len(words)]=torch.tensor([vocab.get(w.casefold(),1) for w in words]);y[i,:len(words)]=torch.tensor(tags);o.append(op)
    return x,y,torch.tensor(o)

@torch.no_grad()
def infer(m,texts,threshold):
    out=[]
    for start in range(0,len(texts),128):
        raw=texts[start:start+128];rows=[];valid=[]
        for i,s in enumerate(raw):
            tokens=tokenize(s)
            if not tokens or len(tokens)>MAX:continue
            rows.append((s,tokens,[0]*len(tokens),0,{}));valid.append(i)
        chunk=[(0,None,None,None,0.)]*len(raw)
        if rows:
            x,_,_=tensors(rows,m.vocab);tag,op=m(x);tp=tag.softmax(-1);oc=op.softmax(-1);pred=tp.argmax(-1);ops=oc.argmax(-1)
            for i,(_,tokens,_,_,_) in enumerate(rows):
                k=int(ops[i]);conf=float(oc[i,k]);vals=[];good=True
                if k==0:chunk[valid[i]]=(0,None,None,None,conf);continue
                for role in (1,2,3):
                    ids=torch.where(pred[i,:len(tokens)]==role)[0].tolist()
                    required=role!=3 or k==1
                    if (required and (not ids or ids!=list(range(ids[0],ids[-1]+1)))) or (not required and ids):good=False;break
                    vals.append(' '.join(tokens[j] for j in ids) if ids else None)
                    if ids:conf=min(conf,float(tp[i,ids,role].min()))
                if good and conf>=threshold:chunk[valid[i]]=(k,*vals,conf)
        out.extend(chunk)
    return out

def expected(row):
    _,_,_,op,s=row
    return (op,s['{E}'],s['{R}'],s['{V}'] if op==1 else None) if op else (0,None,None,None)
def metrics(pred,rows):
    target=[expected(r) for r in rows];n=len(rows);known=sum(t[0]!=0 for t in target);neg=n-known;writes=sum(t[0]==1 for t in target)
    return dict(n=n,known=known,negative=neg,writes=writes,exact=sum(p[:4]==t for p,t in zip(pred,target)),known_exact=sum(t[0]!=0 and p[:4]==t for p,t in zip(pred,target)),negative_reject=sum(t[0]==0 and p[0]==0 for p,t in zip(pred,target)),false_write=sum(p[0]==1 and p[:4]!=t for p,t in zip(pred,target)),negative_false_write=sum(t[0]==0 and p[0]==1 for p,t in zip(pred,target)),rejected_known=sum(t[0]!=0 and p[0]==0 for p,t in zip(pred,target)))
def train(seed):
    rng=np.random.default_rng(1400000+seed);torch.manual_seed(seed);m=Router();opt=torch.optim.AdamW(m.parameters(),lr=.002);losses=[];t=time.perf_counter()
    for i in range(240):
        x,y,o=tensors(data(rng,64,TRAIN));tag,op=m(x);loss=F.cross_entropy(tag.flatten(0,1),y.flatten(),ignore_index=-100)+F.cross_entropy(op,o);opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
    log=dict(seed=seed,params=sum(p.numel() for p in m.parameters()),steps=240,samples=15360,seconds=time.perf_counter()-t,loss_first=losses[0],loss_last=losses[-1]);m.eval();val=data(np.random.default_rng(1500000+seed),1024,TRAIN)
    best=None
    for th in (.5,.65,.8,.9,.95,.98,.99,.995):
        me=metrics(infer(m,[r[0] for r in val],th),val);score=(me['exact']-2*me['false_write'])/me['n']
        if best is None or score>best[0]:best=(score,th,me)
    log['calibration']=best;torch.save(dict(state=m.state_dict(),threshold=best[1],vocab=VOCAB),ROOT/f'text_router_{seed}.pt');return m,best[1],log

def episodes(m,th,seed,ood):
    rng=np.random.default_rng(1900000+seed+ood*100000);tpl=OOD if ood else TRAIN;counts=dict(episodes=32,known_queries=0,correct=0,missing_queries=0,correct_missing=0,false_write=0,writes=0,write_correct=0,distractors=0,distractor_false_write=0)
    for i in range(counts['episodes']):
        slots=[sample_slots(rng) for _ in range(16)];ref={key(s['{E}'],s['{R}']):s['{V}'].encode() for s in slots};rows=[]
        write=[t for t in tpl if t[0]==1];query=[t for t in tpl if t[0]==2];none=[t for t in tpl if t[0]==0]
        for s in slots:rows.append(render(write[int(rng.integers(len(write)))],s))
        for j in range(8):
            index=int(rng.integers(16));s=slots[index].copy();s['{V}']=random_phrase(rng,int(rng.integers(1,4)));slots[index]=s;ref[key(s['{E}'],s['{R}'])]=s['{V}'].encode();rows.append(render(write[int(rng.integers(len(write)))],s));rows.append(render(none[int(rng.integers(len(none)))],s))
        for s in slots:rows.append(render(query[int(rng.integers(len(query)))],s))
        for j in range(4):rows.append(render(query[int(rng.integers(len(query)))],sample_slots(rng)))
        preds=infer(m,[r[0] for r in rows],th)
        with FactStore(64) as st:
            for p,r in zip(preds,rows):
                target=expected(r);counts['writes']+=target[0]==1;counts['distractors']+=target[0]==0
                if p[0]==1:
                    status=st.put(key(p[1],p[2]),p[3]);counts['write_correct']+=int(p[:4]==target and status==OK);counts['false_write']+=int(p[:4]!=target);counts['distractor_false_write']+=int(target[0]==0)
                if target[0]==2:
                    val=ref.get(key(target[1],target[2]));got=st.get(key(p[1],p[2])) if p[0]==2 else (None,None)
                    if val is None:counts['missing_queries']+=1;counts['correct_missing']+=int(got==(MISS,None))
                    else:counts['known_queries']+=1;counts['correct']+=int(got==(OK,val))
    return counts
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);res=[]
    for seed in (11,22):
        m,th,log=train(seed);print('TRAIN',log,flush=True);row={'train':log}
        for label,templates,ood in [('in_distribution',TRAIN,False),('unseen_templates',OOD,True)]:
            rows=data(np.random.default_rng(1700000+seed+ood*100000),2048,templates);me=metrics(infer(m,[r[0] for r in rows],th),rows);ep=episodes(m,th,seed,ood);row[label]={'parsing':me,'episodes':ep};print(label,me,ep,flush=True)
        res.append(row);(ROOT/'text_router_results.json').write_text(json.dumps(res,indent=2))
    print('DONE',flush=True)
