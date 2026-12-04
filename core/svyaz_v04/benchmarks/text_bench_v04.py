"""Text development regressions + held-out synthetic syntax + source retrieval.
Legacy fixtures were available during development; not independent evidence of generalization.
Lee corpus used only for evaluation, never fed to training. Corpus is not redistributed.
"""
from __future__ import annotations
import os,sys,json,time,statistics,importlib.util,hashlib,random,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('SVYAZ_ROOT',str(ROOT))
spec=importlib.util.find_spec('gensim')
if not os.environ.get('LEE_CORPUS') and spec:os.environ['LEE_CORPUS']=str(Path(spec.origin).parent/'test'/'test_data'/'lee.cor')
from benchmarks.legacy_text.test_text import ITEMS,RU,REAL,articles,raw,episode,cw,cq,NEG,split
from svyaz4.store import FactStore
from svyaz4.session import Session
from svyaz4.language import relation_id,normalize,entity_terms
from svyaz4.neural import NeuralRouter
from svyaz4.training_data import dataset
from svyaz4.evidence import EvidenceIndex
from svyaz4.system import SVYAZ
import torch

def samefact(f,e,r,v):return f is not None and normalize(f.entity)==normalize(e) and f.relation==relation_id(r) and f.value==v

def run_episode(seed,style,it,words,negative,mode='neural'):
    ev,n=episode(style,it,words,negative);counts=dict(n=len(ev),writes=0,exact_writes=0,wrong_writes=0,rejected_writes=0,known=0,correct=0,wrong=0,abstain=0,unknown=0,unknown_wrong=0)
    with FactStore(capacity=512,audit_limit=0) as st:
        s=Session(st,checkpoint=ROOT/'weights_v04'/f'router_{seed}.pt')
        start=time.perf_counter()
        for t,(op,e,r,v) in ev:
            # Dispatch uses observed text only. Ground truth operation is used for scoring below.
            out=s.process(t,mode=mode,trusted=True,allow_update=True,source='benchmark-legacy')
            if op in (2,3):
                if op==2:
                    counts['known']+=1
                    if samefact(out.fact,e,r,v):counts['correct']+=1
                    elif out.fact:counts['wrong']+=1
                    else:counts['abstain']+=1
                else:
                    counts['unknown']+=1;counts['unknown_wrong']+=out.fact is not None
            else:
                counts['writes']+=op==1
                if out.status=='written':
                    if op==1 and samefact(out.fact,e,r,v):counts['exact_writes']+=1
                    else:counts['wrong_writes']+=1
                elif op==1:counts['rejected_writes']+=1
        counts['wall_ms']=(time.perf_counter()-start)*1000;counts['stored']=st.stats()['count']
    return dict(seed=seed,style=style,requested_words=words,distractor_words=n,negatives=negative,mode=mode,**counts)

def isolate(seed):
    out=[]
    for kind,it in [('fiction_english',[(e,r,v2,q) for e,r,v,v2,w,q,u in ITEMS]),('fiction_russian',[(e,r,v2,q) for e,r,v,v2,w,q,u in RU]),('news',[x for v in REAL.values() for x in v])]:
        with FactStore() as st:
            s=Session(st,checkpoint=ROOT/'weights_v04'/f'router_{seed}.pt')
            for e,r,v,q in it:s.commit(e,r,v)
            for fmt in ('canonical','free'):
                for e,r,v,q in it:
                    t=cq(e,r) if fmt=='canonical' else q;z=s.ask(t);out.append(dict(seed=seed,kind=kind,format=fmt,text=t,expected=v,correct=samefact(z.fact,e,r,v),wrong=z.fact is not None and not samefact(z.fact,e,r,v),status=z.status,answer=z.fact.value if z.fact else None))
    return out

def proposals(seed):
    # Separate extraction/intent from storage. This uses held-out generated template families.
    rows=dataset(1024,seed+300000,'ood');out=[]
    for version in ('initial','expanded'):
        pth=ROOT/'weights_v04'/f'router_{"initial_" if version=="initial" else ""}{seed}.pt';rt=NeuralRouter(pth);pr=[]
        for i in range(0,len(rows),128):pr+=rt.predict_many([r[0] for r in rows[i:i+128]])
        correct=0;bad=0;accepted=0;good=0
        for r,p in zip(rows,pr):
            exact=p.intent==('reject','write','read')[r[1]] and (r[1]==0 or (p.entity==r[4] and p.relation==r[5] and (r[1]!=1 or p.value==r[6])))
            correct+=exact
            if p.intent!='reject':accepted+=1;good+=exact;bad+=not exact
        out.append(dict(seed=seed,version=version,n=len(rows),exact=correct,accepted=accepted,good_accepted=good,bad_accepted=bad,threshold=rt.threshold))
    return out

# Source sentences manually mapped from the legacy corpus annotations. No annotation is passed to the index.
GOLD={1:[0,0,1,2],14:[1],19:[0,2],21:[1,1],48:[0,0,3,3]}
def evidence_test():
    globalidx=EvidenceIndex();allids={}
    for i,art in enumerate(articles):globalidx.add(f'lee:{i}',art)
    out=[]
    for i,items in REAL.items():
        idx=EvidenceIndex();idx.add(f'lee:{i}',articles[i]);goldsent=split(articles[i])
        for (e,r,v,q),g in zip(items,GOLD[i]):
            gold=goldsent[g]
            for scope,index in [('article',idx),('all_corpus',globalidx)]:
                got=index.search(q,3);rank=next((k+1 for k,x in enumerate(got) if x.source==f'lee:{i}' and x.text==gold),None)
                out.append(dict(article=i,question=q,scope=scope,rank=rank,top3=rank is not None,top1=rank==1))
    return out

def real_extract(seed):
    out=[]
    for i,it in REAL.items():
        with FactStore() as st:
            s=Session(st,checkpoint=ROOT/'weights_v04'/f'router_{seed}.pt')
            # Untrusted default policy: even high confidence is a proposal, not a confirmed fact.
            pp=[s.process(t) for t in split(articles[i])]
            assert st.stats()['count']==0
            for e,r,v,q in it:
                p=[z.proposal for z in pp if z.proposal is not None and z.proposal.intent=='write']
                exact=any(normalize(a.entity)==normalize(e) and a.relation==relation_id(r) and a.value==v for a in p)
                out.append(dict(seed=seed,article=i,expected=v,exact_proposal=exact,proposals=len(p),stored=0))
    return out

def end_to_end(seed):
    rng=random.Random(seed+850010);ok=0;abstain=0;wrong=0;total=64
    with SVYAZ(capacity=128,checkpoint=ROOT/'weights_v04'/f'router_{seed}.pt') as s:
        s.load_answer_model(seed)
        facts=[]
        for i in range(total):
            e=f'Object-{rng.randrange(10**8):08d}-{i}';v=''.join(rng.choices('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',k=4));facts.append((e,v))
            # Raw user-authorized text; new values, not from training.
            p=s.process(f'The access code of {e} is {v}.',mode='explicit',trusted=True,source='e2e')
            assert p.status=='written'
        for e,v in facts:
            q=rng.choice([f'What is the code of {e}?',f'Какой код у {e}?',f'lookup {e} | access code'])
            r=s.answer_code(q)
            if r.status=='read' and r.value==v:ok+=1
            elif r.value is not None:wrong+=1
            else:abstain+=1
        miss=s.answer_code('lookup Unknown-Entity | access code').status
    return dict(seed=seed,total=total,correct=ok,wrong=wrong,abstain=abstain,unknown=miss)

def main():
    out=dict(corpus_sha256=hashlib.sha256(raw).hexdigest(),episodes=[],isolated=[],proposals=[],evidence=[],real_extract=[],e2e=[])
    for seed in (11,22):
        for style,it in [('controlled',ITEMS),('free_english',ITEMS),('russian',RU)]:
            for words,neg in [(0,False),(0,True),(1024,True),(16384,True)]:
                # Compare explicit and domain grammar on old fixtures; neural-only is a separate ablation.
                for mode in (('explicit',) if style=='controlled' else ('controlled','neural')):
                    r=run_episode(seed,style,it,words,neg,mode=mode);out['episodes'].append(r);print('episode',r,flush=True)
        out['isolated']+=isolate(seed);out['proposals']+=proposals(seed);out['real_extract']+=real_extract(seed);out['e2e'].append(end_to_end(seed));print('e2e',out['e2e'][-1],flush=True)
        Path('benchmarks/text_v04.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
    out['evidence']=evidence_test();Path('benchmarks/text_v04.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
