import json,numpy as np
from fact_memory import *
from pathlib import Path
rows=[]
for seed in (11,22):
 rng=np.random.default_rng(5500100+seed)
 for cap in (4,16,64,256,1024):
  for bits in (64,0) if cap<=256 else (64,):
   with FactStore(cap,bits,False) as a,FactStore(cap,bits,True) as b:
    keys=[rng.bytes(int(rng.integers(16,65))) for _ in range(cap)];ref={}
    for key in keys:
     v=rng.bytes(int(rng.integers(0,129)));assert a.put(key,v)==b.put(key,v)==OK;ref[key]=v
    for _ in range(4096):
     key=keys[int(rng.integers(cap))];v=rng.bytes(int(rng.integers(0,129)));assert a.put(key,v)==b.put(key,v)==OK;ref[key]=v
    for key in keys:assert a.get(key)==b.get(key)==(OK,ref[key])
    for _ in range(128):
     key=rng.bytes(32);assert a.get(key)==b.get(key)==(MISS,None);assert a.put(key,b'x')==b.put(key,b'x')==FULL
    assert a.put(keys[0],b'x',np.ones(32,np.float32))==INVALID and a.get(keys[0])==(OK,ref[keys[0]]);assert a.semantic(np.ones(32,np.float32),.6,.01)[0]==INVALID
    rows.append(dict(seed=seed,capacity=cap,bits=bits,compact_bytes=a.bytes,semantic_bytes=b.bytes,records_verified=cap,rewrites=4096,unknown=128))
Path('compact_facts.json').write_text(json.dumps(rows,indent=2));print('COMPACT PASS',len(rows))
