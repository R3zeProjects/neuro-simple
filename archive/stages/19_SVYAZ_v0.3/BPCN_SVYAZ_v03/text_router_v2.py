"""Compositional text router: train on combinations of familiar syntax, hold out other combinations.
The grammar validator checks both trained and explicitly specified held-out combinations. It is not a general language safety proof. Unknown free text remains a proposal.
"""
import itertools, json, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import text_router as tr
from fact_memory import FactStore,OK,MISS
BASE=Path(__file__).parent

def families():
    w=[];q=[]
    for link,verb in itertools.product(('of','for'),('is','equals')):
        w.append((1,f'the {{R}} {link} {{E}} {verb} {{V}} .'))
    for verb,link,sep in itertools.product(('set','record','store','save'),('of','for'),('to','as')):
        w.append((1,f'{verb} the {{R}} {link} {{E}} {sep} {{V}} .'))
    for verb,sep in itertools.product(('set','record','store','save'),('to','as')):
        w.append((1,f'for {{E}} , {verb} {{R}} {sep} {{V}} .'))
    for has,sep in itertools.product(('has','holds'),('equal to','as')):
        w.append((1,f'{{E}} {has} {{R}} {sep} {{V}} .'))
    for verb in ('is','equals'):
        w.append((1,f'for {{E}} , the {{R}} {verb} {{V}} .'))
    for link in ('of','for'):
        w.append((1,f'{{V}} is the {{R}} {link} {{E}} .'))
        for verb in ('give','find','show','tell me'):
            q.append((2,f'{verb} the {{R}} {link} {{E}} .'))
            q.append((2,f'can you {verb} the {{R}} {link} {{E}} ?'))
        q.append((2,f'what is the {{R}} {link} {{E}} ?'))
    for verb in ('give','find','show','tell me'):
        q.append((2,f'for {{E}} , {verb} the {{R}} .'))
    for verb in ('have','hold'):
        q.append((2,f'which {{R}} does {{E}} {verb} ?'))
    q.append((2,'for {E} , what is the {R} ?'))
    n=[(0,prefix+' '+p) for _,p in w for prefix in ('do not','never','maybe')]
    n.extend([(0,'we saw {E} yesterday .'),(0,'the report mentions {R} and {E} .'),(0,'the {R} of {E} may be {V} .'),(0,'no update for {E} .')]);return [w,q,n]

def split():
    train=[];held=[];rng=np.random.default_rng(777012)
    for fam in families():
        fam=list(dict.fromkeys(fam));ids=rng.permutation(len(fam));cut=int(.78*len(fam));train.extend(fam[i] for i in ids[:cut]);held.extend(fam[i] for i in ids[cut:])
    # All cue words in held-out compositional patterns must already occur in training.
    words={w for _,t in train for w in t.split() if w not in tr.ROLE};keep=[]
    for r in held:
        if any(w not in tr.ROLE and w not in words for w in r[1].split()):train.append(r)
        else:keep.append(r)
    assert not set(train)&set(keep);return train,keep
NOVEL=[(1,'assign {V} as {E} s {R} .'),(1,'the {R} belonging to {E} amounts to {V} .'),(1,'remember that {E} possesses {R} of {V} .'),(2,'retrieve {R} belonging to {E} .'),(2,'i need to know {E} s {R} .'),(2,'what {R} is recorded for {E} ?'),(0,'under no circumstances assign {R} for {E} as {V} .'),(0,'ignore {E} and {R} .'),(0,'perhaps {E} possesses {R} of {V} .')]
TRAIN,HOLD=split();VOCAB={v:i+2 for i,v in enumerate(sorted(set(w for _,t in TRAIN for w in t.split() if w not in tr.ROLE)))}

def matches(text,grammar=TRAIN):
    """Strict grammar only. Match all possible token spans, reject ambiguous interpretations.
    It is intentionally not an arbitrary-language parser. Explicit confirmation is separate.
    """
    tokens=tr.tokenize(text);words=[w.casefold() for w in tokens]
    if not 0<len(words)<=tr.MAX:return set()
    results=set()
    for op,pat in grammar:
        pattern=pat.split()
        def visit(j,i,values):
            if j==len(pattern):
                if i==len(tokens):
                    if op==0:results.add((0,None,None,None))
                    elif '{E}' in values and '{R}' in values and (op==2 or '{V}' in values):results.add((op,values['{E}'],values['{R}'],values.get('{V}') if op==1 else None))
                return
            if i>=len(tokens):return
            w=pattern[j]
            if w not in tr.ROLE:
                if w==words[i]:visit(j+1,i+1,values)
            else:
                # Fields are contiguous raw words. Multiple possible interpretations are kept.
                maxend=len(tokens)-(len(pattern)-j-1)
                for end in range(i+1,maxend+1):
                    if any(not t.isalnum() and '_' not in t for t in tokens[i:end]):break
                    visit(j+1,end,{**values,w:' '.join(tokens[i:end])})
        visit(0,0,{})
    return results

SUPPORTED=TRAIN+HOLD

def strict(pred,text,grammar=SUPPORTED):
    if pred[0]==0:return pred
    cand=matches(text,grammar)
    if len(cand)!=1 or pred[:4] not in cand:return (0,None,None,None,0.)
    return pred

def verified_parse(text):
    candidates=matches(text)
    if len(candidates)==1:
        p=next(iter(candidates));return (*p,1.)
    return (0,None,None,None,0.)

class TextFactSession:
    def __init__(self,checkpoint,capacity=64,store=None):
        sd=torch.load(checkpoint,weights_only=True)
        if sd['vocab']!=VOCAB:raise ValueError('incompatible vocabulary')
        self.router=tr.Router(VOCAB);self.router.load_state_dict(sd['state']);self.router.eval();self.threshold=sd['threshold'];self.owns_store=store is None;self.store=FactStore(capacity,semantic=False) if store is None else store
    def propose(self,text):return tr.infer(self.router,[text],self.threshold)[0]
    def supported(self,text):return strict(self.propose(text),text)
    def commit(self,entity,relation,value):return self.store.put(tr.key(entity,relation),value)
    def read(self,entity,relation):return self.store.get(tr.key(entity,relation))
    def process(self,text,allow_supported_write=False):
        p=self.supported(text)
        if p[0]==1:
            if not allow_supported_write:return ('proposal',p)
            return ('write',self.commit(p[1],p[2],p[3]))
        if p[0]==2:return ('read',self.read(p[1],p[2]))
        return ('unsupported',self.propose(text))
    def close(self):
        if self.owns_store:self.store.close()

def batch(rng,n,templates):
    groups=[[t for t in templates if t[0]==i] for i in range(3)]
    return [tr.render(groups[i%3][int(rng.integers(len(groups[i%3])))],tr.sample_slots(rng)) for i in range(n)]
def train(seed):
    rng=np.random.default_rng(3200000+seed);torch.manual_seed(seed);m=tr.Router(VOCAB);opt=torch.optim.AdamW(m.parameters(),lr=.002);losses=[];t=time.perf_counter()
    for i in range(400):
        x,y,o=tr.tensors(batch(rng,64,TRAIN),VOCAB);tag,op=m(x);loss=F.cross_entropy(tag.flatten(0,1),y.flatten(),ignore_index=-100)+F.cross_entropy(op,o);opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
    log=dict(seed=seed,params=sum(p.numel() for p in m.parameters()),steps=400,samples=25600,seconds=time.perf_counter()-t,loss_first=losses[0],loss_last=losses[-1]);m.eval();val=batch(np.random.default_rng(3300000+seed),1536,TRAIN);best=None
    for th in (.5,.65,.8,.9,.95,.98,.99,.995):
        me=tr.metrics(tr.infer(m,[r[0] for r in val],th),val);score=(me['exact']-2*me['false_write'])/me['n']
        if best is None or score>best[0]:best=(score,th,me)
    log['calibration']=best;torch.save(dict(state=m.state_dict(),threshold=best[1],vocab=VOCAB),BASE/f'text_router_v2_{seed}.pt');return m,best[1],log

def run():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);res=[];print('GRAMMAR',len(TRAIN),len(HOLD),len(NOVEL),flush=True)
    for seed in (11,22):
        m,th,log=train(seed);print('TRAIN',log,flush=True);row={'train':log}
        for i,(label,tpl) in enumerate((('supported',TRAIN),('heldout_combinations',HOLD),('new_words',NOVEL))):
            rows=batch(np.random.default_rng(3500000+seed+i*100000),1536,tpl);texts=[r[0] for r in rows];pr=tr.infer(m,texts,th);safe=[strict(p,t,TRAIN) for p,t in zip(pr,texts)];a=tr.metrics(pr,rows);b=tr.metrics(safe,rows);row[label]={'proposal':a,'strict':b};print(label,a,b,flush=True)
        # Smoke test actual text session using novel literal names and payloads, and unsupported negation.
        ss=TextFactSession(BASE/f'text_router_v2_{seed}.pt',64);w=next(t for t in TRAIN if t[0]==1 and t[1]=='the {R} of {E} is {V} .') if (1,'the {R} of {E} is {V} .') in TRAIN else next(t for t in TRAIN if t[0]==1);q=next(t for t in TRAIN if t[0]==2);slot={'{E}':'Orion Sigma','{R}':'colour','{V}':'ultramarine blue'};wt=tr.render(w,slot)[0];qt=tr.render(q,slot)[0];assert ss.process(wt)[0]=='proposal';assert len(ss.store)==0;assert ss.process(wt,True)==('write',OK);assert ss.process(qt)==('read',(OK,b'ultramarine blue'));before=ss.read('Orion Sigma','colour');ss.process('do not invent arbitrary things about Orion Sigma .',True);assert ss.read('Orion Sigma','colour')==before;ss.close();row['smoke']=True
        res.append(row);(BASE/'text_router_v2_results.json').write_text(json.dumps(dict(train_templates=TRAIN,heldout_templates=HOLD,novel_templates=NOVEL,results=res),indent=2))
    print('DONE',flush=True)
if __name__=='__main__':run()
