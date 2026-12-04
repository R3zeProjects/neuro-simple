"""Bounded heterogeneous fact bank. Exact byte identity and optional learned content key.
Native state belongs to one independent stream. Not thread-safe per instance.
"""
import ctypes as C
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
lib=C.CDLL(str(Path(__file__).with_name('libfacts.so')))
P=C.c_void_p; S=C.c_size_t; I=C.c_int; Q=C.c_float
for name,args,ret in [('create',[S,C.c_uint],P),('create_ex',[S,C.c_uint,I],P),('destroy',[P],None),('count',[P],S),('bytes',[P],S),('clear',[P],None),('put',[P,P,S,P,S,P],I),('get',[P,P,S,P,S,C.POINTER(S)],I),('semantic',[P,P,Q,Q,P,S,C.POINTER(S),C.POINTER(Q)],I)]:
    fn=getattr(lib,'fact_'+name);fn.argtypes=args;fn.restype=ret
OK,MISS,FULL,INVALID,AMBIGUOUS=1,0,-1,-2,-3
class FactStore:
    def __init__(self,capacity=64,hash_bits=64,semantic=True):
        if not 1<=capacity<=65536 or not 0<=hash_bits<=64:raise ValueError('capacity/hash bits')
        self.handle=lib.fact_create_ex(capacity,hash_bits,int(semantic))
        if not self.handle:raise MemoryError('fact store')
        self.capacity=capacity
    def _h(self):
        if not self.handle:raise RuntimeError('closed fact store')
        return self.handle
    def close(self):
        if getattr(self,'handle',None):lib.fact_destroy(self.handle);self.handle=None
    def __del__(self):self.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def __len__(self):return lib.fact_count(self._h())
    @property
    def bytes(self):return lib.fact_bytes(self._h())
    def clear(self):lib.fact_clear(self._h())
    @staticmethod
    def _bytes(x):
        if isinstance(x,str):return x.encode('utf-8')
        if isinstance(x,bytes):return x
        raise TypeError('key/value must be str or bytes')
    @staticmethod
    def _feature(f):
        if f is None:return None
        a=np.ascontiguousarray(f,dtype=np.float32)
        if a.shape!=(32,):raise ValueError('feature shape must be (32,)')
        return a
    def put(self,key,value,feature=None):
        k,v=self._bytes(key),self._bytes(value);f=self._feature(feature)
        return lib.fact_put(self._h(),k,len(k),v,len(v),None if f is None else f.ctypes.data)
    def get(self,key):
        k=self._bytes(key);o=C.create_string_buffer(128);n=S()
        st=lib.fact_get(self._h(),k,len(k),o,128,C.byref(n))
        return st,bytes(o.raw[:n.value]) if st==OK else None
    def semantic(self,f,threshold,margin):
        a=self._feature(f);o=C.create_string_buffer(128);n=S();sc=Q()
        st=lib.fact_semantic(self._h(),None if a is None else a.ctypes.data,threshold,margin,o,128,C.byref(n),C.byref(sc))
        return st,bytes(o.raw[:n.value]) if st==OK else None,sc.value
class KeyEncoder(nn.Module):
    """Neural key projection; weights shared by write and query, independent of stored facts."""
    def __init__(self):super().__init__();self.proj=nn.Linear(64,32,bias=False)
    def forward(self,x):return F.normalize(self.proj(x),dim=-1,eps=1e-8)
    @torch.no_grad()
    def encode(self,x):return self(torch.as_tensor(x,dtype=torch.float32)).cpu().numpy()
