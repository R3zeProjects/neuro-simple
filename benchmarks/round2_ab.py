"""Three-way Linux A/B/C benchmark of exact BM25, sparse SQLite compression and offline hashing."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, random, resource, statistics, subprocess, sys, tempfile, time
from pathlib import Path


def digest(x): return hashlib.sha256(repr(x).encode()).hexdigest()

def measured(fn):
    start=time.perf_counter();cpu=time.process_time();result=fn()
    return result, (time.perf_counter()-start)*1000, (time.process_time()-cpu)*1000


def worker(root, case, n, seed, packed):
    sys.path.insert(0,str(root))
    from nexus_simple import EvidenceIndex, EmbedderConfig, VectorDBConfig, VectorMemoryIndex
    from nexus_simple.vector_store import HashOfflineEmbedder
    import numpy as np
    rng=random.Random(seed)
    if case=='bm25':
        idx=EvidenceIndex()
        text='\n'.join(f'Reactor {i} status {rng.choice(("green","red","blue"))} sensor {i%101} ' + ' '.join(f'feature{rng.randrange(100)}' for _ in range(12))+'.' for i in range(n))
        _, ingest_wall, ingest_cpu=measured(lambda:idx.add('source',text))
        qs=[f'reactor status green sensor {i} feature{i%100}' for i in range(25)]+['missing','','reactor status']
        idx.search(qs[0],5)
        results,times,cpus=[],[],[]
        for q in qs:
            out,w,c=measured(lambda:idx.search(q,5));results.append(out);times.append(w);cpus.append(c)
        row=dict(digest=digest(results),query_cpu_ms=sum(cpus),query_p95_ms=float(np.percentile(times,95)),ingest_cpu_ms=ingest_cpu)
    elif case=='hash':
        texts=[f'Reactor alpha status green sensor temperature {i%101} firmware version {i%13} active stable' for i in range(n)]
        emb=HashOfflineEmbedder(384);emb.embed(texts[:100]);outputs=[]
        def batch():
            for i in range(0,n,128): outputs.append(digest(emb.embed(texts[i:i+128])))
        _,wall,cpu=measured(batch)
        row=dict(digest=digest(outputs),cpu_ms=cpu,wall_ms=wall)
    elif case=='sqlite':
        # Controlled sparse vectors: 16 nonzero values out of 384, first component zero
        # to keep the original legacy JSON/BLOB decoder comparable. No quantization.
        def embed(texts):
            out=[]
            for text in texts:
                key=int(text.split()[-1]); gen=np.random.default_rng(seed+key)
                v=np.zeros(384,dtype=np.float64);v[gen.choice(np.arange(1,384),16,replace=False)]=gen.standard_normal(16)
                out.append(v.tolist())
            return out
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'vectors.db'; kwargs={'db_path':str(path)}
            if packed:kwargs['sqlite_compression']=True
            cfg=VectorDBConfig(**kwargs); ec=EmbedderConfig(provider='callable',custom_fn=embed)
            idx=VectorMemoryIndex(cfg,ec);items=[(i,f'turn_{i}',f'key {i}') for i in range(n)]
            _,iw,ic=measured(lambda:idx.add_many(items,128));idx.close();del idx
            disk=sum(p.stat().st_size for p in Path(folder).iterdir() if p.is_file())
            idx,ow,oc=measured(lambda:VectorMemoryIndex(cfg,ec))
            _,cold,_=measured(lambda:idx.search('query 0',5))
            results=[];cpu=[];wall=[]
            for i in range(30):
                out,w,c=measured(lambda:idx.search(f'query {i}',5));results.append(out);cpu.append(c);wall.append(w)
            idx.close()
            row=dict(digest=digest(results),disk_bytes=disk,ingest_cpu_ms=ic,reopen_cpu_ms=oc,cold_ms=cold,query_cpu_ms=sum(cpu),query_p95_ms=float(np.percentile(wall,95)))
    else: raise ValueError(case)
    row.update(case=case,n=n,seed=seed,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,python=platform.python_version(),numpy=np.__version__)
    print(json.dumps(row))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--original',type=Path);p.add_argument('--previous',type=Path);p.add_argument('--candidate',type=Path,default=Path.cwd());p.add_argument('--out',type=Path,default=Path('artifacts/round2_ab.json'));p.add_argument('--repeats',type=int,default=3);p.add_argument('--bm25-n',type=int,default=50000);p.add_argument('--sqlite-n',type=int,default=12000);p.add_argument('--hash-n',type=int,default=20000);p.add_argument('--worker',nargs=5);a=p.parse_args()
    if not sys.platform.startswith('linux'):p.error('RSS units defined for Linux only')
    if a.worker:
        root,case,n,seed,packed=a.worker;worker(Path(root),case,int(n),int(seed),packed=='1');return
    if not a.original or not a.previous or min(a.repeats,a.bm25_n,a.sqlite_n,a.hash_n)<1:p.error('provide roots and positive workload sizes')
    roots={'original':a.original.resolve(),'previous':a.previous.resolve(),'candidate':a.candidate.resolve()}
    env=dict(os.environ,PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    rows=[];fails=[]
    for case,n in [('bm25',a.bm25_n),('hash',a.hash_n),('sqlite',a.sqlite_n)]:
        for rep in range(a.repeats):
            profiles=list(roots);random.Random(rep+43).shuffle(profiles);pair=[]
            for name in profiles:
                cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',str(roots[name]),case,str(n),str(42+rep),str(int(name=='candidate' and case=='sqlite'))]
                row=json.loads(subprocess.check_output(cmd,text=True,env=env,timeout=180));row['profile']=name;rows.append(row);pair.append(row);print(json.dumps(row),flush=True)
            if len({r['digest'] for r in pair})!=1:fails.append(f'{case} seed={42+rep} hash mismatch')
            by_name={r['profile']:r for r in pair}
            if case=='sqlite' and by_name['candidate']['disk_bytes']*5>by_name['previous']['disk_bytes']:
                fails.append(f'{case} seed={42+rep}: sparse fixture disk ratio below 5x')
    summary={}
    for case in ('bm25','hash','sqlite'):
        summary[case]={}
        for name in roots:
            group=[r for r in rows if r['case']==case and r['profile']==name]
            summary[case][name]={k:statistics.median(r[k] for r in group) for k,v in group[0].items() if isinstance(v,(int,float)) and k not in ('seed','n')}
    for case in ('bm25','sqlite'):
        if summary[case]['candidate']['peak_rss_mib']>1.15*summary[case]['previous']['peak_rss_mib']:
            fails.append(f'{case}: peak RSS regression exceeds 15%')
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'system':platform.platform(),'rows':rows,'summary':summary,'failures':fails},indent=2),encoding='utf-8')
    if fails:raise SystemExit('\n'.join(fails))

if __name__=='__main__':main()
