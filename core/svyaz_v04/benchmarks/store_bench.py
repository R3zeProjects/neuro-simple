"""Durability, capacity and speed. No model quality inferred from dictionary correctness."""
import tempfile,random,time,statistics,json,os,resource
from pathlib import Path
from svyaz4.store import FactStore,CapacityError
from fact_memory import FactStore as Legacy,OK

def stress(n,seed=8511):
    rng=random.Random(seed);rows=[(f'объект-{i:08x}-{rng.randrange(2**32):08x}','произвольное-свойство-'+str(i%37),f'λ:{rng.getrandbits(256):064x} 世界') for i in range(n)]
    budget=64*1024*1024;kw=dict(capacity=n,payload_budget=budget,audit_limit=1024)
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'facts.sqlite';t=time.perf_counter()
        with FactStore(p,**kw) as st:
            st.put_many(rows);put_s=time.perf_counter()-t;before=st.stats()
            try:st.put_many([('new','relation','extra')]);raise AssertionError('full accepted')
            except CapacityError:pass
            assert st.stats()==before
            keys=[(e,r) for e,r,_ in rows];t=time.perf_counter();read=st.get_many(keys);read_s=time.perf_counter()-t;assert all(a.value==v for a,(_,_,v) in zip(read,rows));del read
            for j in range(2):
                updated=[(e,r,v+f':revision{j}') for e,r,v in rows];t=time.perf_counter();st.put_many(updated,replace=True);put_s2=time.perf_counter()-t;assert st.stats()['count']==n
            stats=st.stats()
        t=time.perf_counter()
        with FactStore(p,**kw) as st:
            read=st.get_many(keys);assert all(a.value==v+':revision1' for a,(_,_,v) in zip(read,rows));assert st.get('unknown','r') is None;assert st.stats()==stats
        reopen_s=time.perf_counter()-t
        return dict(n=n,verified_initial=n,verified_reopen=n,rewrites=2*n,put_s=put_s,last_rewrite_s=put_s2,read_s=read_s,reopen_read_s=reopen_s,logical_bytes=stats['bytes'],db_bytes=p.stat().st_size,full_rejected=True,miss_ok=True)

def timing(n=4096):
    rows=[(f'K{i:08x}','r',f'V{i:08x}') for i in range(n)];keys=[(e,r) for e,r,v in rows];queries=keys*4;raw=[e+'|'+r for e,r in queries]
    result={}
    with FactStore(capacity=n,audit_limit=0) as st, Legacy(n,semantic=False) as old:
        st.put_many(rows);d={e+'|'+r:v for e,r,v in rows}
        for e,r,v in rows:assert old.put(e+'|'+r,v)==OK
        fs={'sqlite_single':lambda:[st.get(e,r) for e,r in queries], 'sqlite_batch':lambda:st.get_many(queries), 'native_v03':lambda:[old.get(k) for k in raw], 'python_dict':lambda:[d.get(k) for k in raw]}
        # Same logical workload; SQLite returns metadata, old core only payload. Not iso-feature.
        for name,fn in fs.items():fn();result[name]=[]
        for i in range(7):
            for name in list(fs)[i%4:]+list(fs)[:i%4]:t=time.perf_counter();fs[name]();result[name].append((time.perf_counter()-t)*1e6/len(queries))
    with tempfile.TemporaryDirectory() as td:
        ds=[];bs=[];small=rows[:256]
        for j in range(3):
            with FactStore(Path(td)/f'single{j}.db',capacity=n,audit_limit=0) as a:
                t=time.perf_counter();[a.put(e,r,v) for e,r,v in small];ds.append((time.perf_counter()-t)*1000)
            with FactStore(Path(td)/f'batch{j}.db',capacity=n,audit_limit=0) as a:
                t=time.perf_counter();a.put_many(small);bs.append((time.perf_counter()-t)*1000)
    return dict(n=n,read_us={k:statistics.median(v) for k,v in result.items()},raw_read_us=result,write256_disk_single_ms=statistics.median(ds),write256_disk_batch_ms=statistics.median(bs),raw_write_single_ms=ds,raw_write_batch_ms=bs)
if __name__=='__main__':
    out=dict(stress=[])
    for n in (4096,65536):r=stress(n);out['stress'].append(r);print(r,flush=True)
    out['timing']=timing();out['process_peak_rss_kib_linux']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('benchmarks/store_v04.json').write_text(json.dumps(out,indent=2));print('DONE',out['timing'],flush=True)
