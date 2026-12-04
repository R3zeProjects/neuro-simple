"""Bounded document evidence index, lexical BM25 with source offsets.
Returns source sentences, never generated answers. Separate from trusted fact writes.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass
import math,re
from heapq import nsmallest
from .language import terms
from .store import CapacityError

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
        self.max_bytes=max_bytes;self.max_sentences=max_sentences;self.used=0;self.docs=[];self._lens=[];self._total_len=0;self._postings=defaultdict(list);self._sources=set()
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
        prepared=[(Evidence(source,a,b,text[a:b]),Counter(tokens(text[a:b]))) for a,b in spans]
        for ev,c in prepared:
            i=len(self.docs);self.docs.append(ev);length=sum(c.values());self._lens.append(length);self._total_len+=length
            for k,v in c.items():self._postings[k].append((i,v))
        self.used+=size;self._sources.add(source);return len(prepared)
    def search(self,question,top_k=3):
        if not 1<=top_k<=100:raise ValueError('top_k')
        N=len(self.docs)
        if not N:return []
        avg=max(1.,self._total_len/N);scores=defaultdict(float)
        for term in set(tokens(question)):
            rows=self._postings.get(term,());df=len(rows)
            if not df:continue
            idf=math.log(1+(N-df+.5)/(df+.5))
            for i,tf in rows:scores[i]+=idf*tf*2.2/(tf+1.2*(.25+.75*self._lens[i]/avg))
        out=[]
        for i,s in nsmallest(top_k,scores.items(),key=lambda z:(-z[1],z[0])):
            ev=self.docs[i];out.append(Evidence(ev.source,ev.start,ev.end,ev.text,s))
        return out
