"""CPU benchmark with actual bundled checkpoint: resident tensor payload, timing, state and gates."""
from __future__ import annotations
import argparse,json,os,platform,random,statistics,subprocess,sys,tempfile,time
from pathlib import Path


def worker(profile,seed,n,path):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import torch
    import numpy as np
    from nexus_simple.bpcn.bridge import BPCNEngine
    torch.set_num_threads(1)
    t0=time.process_time();e=BPCNEngine(11,compact_recurrence=profile=='packed');load_ms=(time.process_time()-t0)*1000
    tensors=list(e.core.parameters())+list(e.core.buffers())
    payload=sum(sum(x.numel()*x.element_size() for x in (t.values(),t.crow_indices(),t.col_indices())) if t.layout==torch.sparse_csr else t.numel()*t.element_size() for t in tensors)
    if profile=='packed':nnz=e.core._packed_w.values().numel()
    else:nnz=int((e.core.w*e.core.mask).count_nonzero())
    rng=random.Random(seed);texts=[f'Reactor {rng.randrange(30)} is {rng.choice(("green","red","blue"))} sensor {i}' for i in range(n)]
    for i,t in enumerate(texts[:30]):e.step(t,write=i%3==0)
    e.reset();state=[];gate=[];ratios=[];cpu=0;walls=[]
    for i,t in enumerate(texts):
        st=time.process_time();wt=time.perf_counter();e.step(t,write=i%3==0)
        cpu+=(time.process_time()-st)*1000;walls.append((time.perf_counter()-wt)*1000)
        state.append(np.concatenate([v.detach().cpu().numpy().ravel() for v in e.state[:4]]))
        if i%5==0:
            v=e.recommend_budget(t);gate.append(v['bpcn_gate']);ratios.append(v['drive_ratio'])
    np.savez(path,state=np.asarray(state),gates=np.asarray(gate),ratios=np.asarray(ratios))
    row=dict(profile=profile,seed=seed,steps=n,load_cpu_ms=load_ms,step_cpu_ms=cpu,step_p95_ms=float(np.percentile(walls,95)),tensor_payload_bytes=payload,recurrent_nonzero=nnz,torch=torch.__version__,python=platform.python_version())
    if sys.platform.startswith('linux'):
        import resource
        row['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print(json.dumps(row))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--steps',type=int,default=500);p.add_argument('--repeats',type=int,default=3);p.add_argument('--out',type=Path,default=Path('artifacts/bpcn_ab.json'));p.add_argument('--worker',nargs=4);a=p.parse_args()
    if a.worker:
        profile,seed,n,path=a.worker;worker(profile,int(seed),int(n),path);return
    if min(a.steps,a.repeats)<1:p.error('steps and repeats must be positive')
    import numpy as np
    env=dict(os.environ,PYTHONHASHSEED='0',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    rows=[];checks=[];fail=[]
    with tempfile.TemporaryDirectory() as d:
        for rep in range(a.repeats):
            seed=42+rep;profiles=['dense','packed'];random.Random(seed).shuffle(profiles)
            pair={}
            for profile in profiles:
                path=Path(d)/f'{profile}.npz'
                row=json.loads(subprocess.check_output([sys.executable,str(Path(__file__).resolve()),'--worker',profile,str(seed),str(a.steps),str(path)],text=True,env=env,timeout=180))
                rows.append(row);pair[profile]=row;print(json.dumps(row),flush=True)
            with np.load(Path(d)/'dense.npz',allow_pickle=False) as x,np.load(Path(d)/'packed.npz',allow_pickle=False) as y:
                diff=np.abs(x['state']-y['state']);same=np.allclose(x['state'],y['state'],atol=2e-6,rtol=1e-5)
                gates=int(np.count_nonzero(x['gates']!=y['gates']));ratio=float(np.max(np.abs(x['ratios']-y['ratios'])))
                check=dict(seed=seed,max_state_abs_error=float(np.max(diff)),state_allclose=bool(same),gate_mismatches=gates,probes=len(x['gates']),max_rounded_drive_ratio_error=ratio)
                checks.append(check)
                if not same or gates or ratio>0.00011 or pair['dense']['tensor_payload_bytes']<5*pair['packed']['tensor_payload_bytes']:fail.append(f'BPCN mismatch or payload gate: {seed}')
    summary={p:{k:statistics.median(r[k] for r in rows if r['profile']==p) for k,v in rows[0].items() if isinstance(v,(int,float)) and k not in ('seed','steps')} for p in ('dense','packed')}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(dict(system=platform.platform(),rows=rows,checks=checks,summary=summary,failures=fail),indent=2),encoding='utf-8')
    if fail:raise SystemExit('\n'.join(fail))

if __name__=='__main__':main()
