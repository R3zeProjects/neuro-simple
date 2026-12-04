"""Bounded document evidence index, lexical BM25 with source offsets.
Returns source sentences, never generated answers. Separate from trusted fact writes.
"""
from __future__ import annotations
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
import math,re
from heapq import nsmallest
from functools import partial
from .language import terms
from .store import CapacityError

try:
    import numpy as _np
except ImportError:
    _np = None

STOP=set('a an the is are was were be been to for of in on at as by and or with it its what which who when where how do does did have had has would could can from that this их его её это на в с и или для от по из у как что кто где когда какой какая какие был была будет ли'.split())

def tokens(text):return [t for t in terms(text) if t not in STOP and len(t)>1]
@dataclass(frozen=True,slots=True)
class Evidence:
    source:str
    start:int
    end:int
    text:str
    score:float=0.

class EvidenceIndex:
    def __init__(self,*,max_bytes=32*1024*1024,max_sentences=100000):
        if max_bytes<1 or max_sentences<1:raise ValueError('limits')
        self.max_bytes=max_bytes;self.max_sentences=max_sentences;self.used=0;self.docs=[];self._lens=[];self._total_len=0;self._posting_type='I' if max(max_bytes,max_sentences) < 2**32 and array('I').itemsize==4 else 'Q'
        self._postings=defaultdict(partial(array,self._posting_type));self._sources=set();self._np_lens=None
    def add(self,source,text):
        if not isinstance(source,str) or not source or not isinstance(text,str):raise ValueError('source/text')
        if source in self._sources:raise ValueError('duplicate source; use new revision id')
        # Offsets are Unicode codepoint offsets, not bytes.
        spans=[];start=0
        for m in re.finditer(r'(?<=[.!?])\s+|\n+',text):
            if text[start:m.start()].strip():spans.append((start,m.start()))
            start=m.end()
        if text[start:].strip():spans.append((start,len(text)))
        size=len(text.encode('utf-8'))+len(source.encode('utf-8'))
        if self.used+size>self.max_bytes or len(self.docs)+len(spans)>self.max_sentences:raise CapacityError('evidence budget')
        # Do not keep a Counter for every sentence at once. Capacity checks above
        # precede mutation; roll back the added suffix if tokenization fails.
        base=len(self.docs);old_total=self._total_len
        try:
            for a,b in spans:
                ev=Evidence(source,a,b,text[a:b]);c=Counter(tokens(ev.text))
                i=len(self.docs);self.docs.append(ev);length=sum(c.values());self._lens.append(length);self._total_len+=length
                for k,v in c.items():self._postings[k].extend((i,v))
        except Exception:
            del self.docs[base:];del self._lens[base:];self._total_len=old_total
            for term in list(self._postings):
                rows=self._postings[term]
                if len(rows)%2:rows.pop()
                while rows and rows[-2]>=base:del rows[-2:]
                if not rows:del self._postings[term]
            raise
        self._np_lens=None
        self.used+=size;self._sources.add(source);return len(spans)
    def search(self,question,top_k=3):
        if not 1<=top_k<=100:raise ValueError('top_k')
        N=len(self.docs)
        if not N:return []
        avg=max(1.,self._total_len/N)
        postings=[self._postings[t] for t in set(tokens(question)) if t in self._postings]
        # Dense, vectorized scoring only when useful; sparse/stdlib queries stay cheap.
        if _np is not None and N <= 1_000_000 and sum(len(r) for r in postings) >= max(4096, N//4):
            if self._np_lens is None:
                self._np_lens=_np.asarray(self._lens,dtype=_np.float64)
            scores=_np.zeros(N,dtype=_np.float64)
            for rows in postings:
                df=len(rows)//2
                idf=math.log(1+(N-df+.5)/(df+.5))
                pairs=_np.frombuffer(rows,dtype=_np.uint32 if self._posting_type=='I' else _np.uint64).reshape(-1,2)
                ids=pairs[:,0].astype(_np.intp,copy=False)
                tf=pairs[:,1].astype(_np.float64)
                # Preserve operation order and float64 arithmetic of the reference.
                scores[ids]+=idf*tf*2.2/(tf+1.2*(.25+.75*self._np_lens[ids]/avg))
            hits=_np.flatnonzero(scores>0)
            if len(hits)>top_k:
                vals=scores[hits]
                cut=_np.partition(vals,-top_k)[-top_k]
                high=hits[vals>cut]
                tied=hits[vals==cut][:top_k-len(high)]
                hits=_np.concatenate((high,tied))
            ranked=hits[_np.lexsort((hits,-scores[hits]))]
            best=((int(i),float(scores[i])) for i in ranked)
        else:
            scores=defaultdict(float)
            for rows in postings:
                df=len(rows)//2
                idf=math.log(1+(N-df+.5)/(df+.5))
                it=iter(rows)
                for i,tf in zip(it,it):scores[i]+=idf*tf*2.2/(tf+1.2*(.25+.75*self._lens[i]/avg))
            best=nsmallest(top_k,scores.items(),key=lambda z:(-z[1],z[0]))
        out=[]
        for i,s in best:
            ev=self.docs[i];out.append(Evidence(ev.source,ev.start,ev.end,ev.text,s))
        return out
