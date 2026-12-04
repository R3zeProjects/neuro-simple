"""Reproducible CPU inference tests on original ISB256 trained weights."""
import json, time, platform, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from benchmark import init
from isb import Model, FullISB
from lazy import LazyISB, Recurrence, full_sparse, update_sparse, attach, detach
from brain import get_data
from optimize import stress_data

CONFIG=[('dense',None),('sparse',None)]+[(f'eps_{v:g}',v) for v in [0.,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2,.05]]

def switch(core, rec):
    if rec is None:
        if isinstance(core,LazyISB):del core.recurrence;core.__class__=FullISB
    else:core.__class__=LazyISB;core.recurrence=rec

def measure(f):
    cpu=time.process_time_ns();wall=time.perf_counter_ns();f()
    return [(time.process_time_ns()-cpu)/1e6,(time.perf_counter_ns()-wall)/1e6]

def preds(p):return torch.stack([v.argmax(-1) for v in p.split((4,7,5),-1)],-1)

def metrics(p,y):
    z=preds(p[:,-1])==y;return dict(zip(('memory','sum','rules','joint'),[float(x) for x in [*z.float().mean(0),z.all(1).float().mean()]]))

@torch.inference_mode()
def verify_kernel():
    rng=np.random.default_rng(99);n=8;w=rng.normal(size=(n,n)).astype(np.float32);w[rng.random((n,n))<.7]=0
    src,dst=np.nonzero(w.T);ptr=np.r_[0,np.cumsum(np.bincount(src,minlength=n))].astype(np.int32);dst=dst.astype(np.int32);val=w[dst,src].copy()
    h=rng.normal(size=(3,n)).astype(np.float32);ref=np.empty_like(h);out=np.empty_like(h)
    full_sparse(h,ptr,dst,val,out,ref);np.testing.assert_allclose(out,h@w.T,rtol=1e-5,atol=1e-6)
    # Small successive increments must accumulate relative to cached h, not last tick.
    eps=np.full(n,.001,np.float32);old=h.copy();changed=[]
    for step in range(1,8):
        h=old.copy();h[:,0]+=.0002*step;c,e=update_sparse(h,ptr,dst,val,out,ref,eps);changed.append(c)
        np.testing.assert_allclose(out,ref@w.T,rtol=1e-5,atol=2e-6)
        assert np.max(np.abs(h-ref))<=.001001
    assert changed[:4]==[0]*4 and any(changed[4:]),changed
    # No changes: zero processed edges; periodic full recomputation resets roundoff.
    c,e=update_sparse(ref.copy(),ptr,dst,val,out,ref,eps);assert c==e==0
    full_sparse(h,ptr,dst,val,out,ref);np.testing.assert_allclose(out,h@w.T,rtol=1e-5,atol=1e-6)
    return {'cumulative_changes':changed,'zero_delta_edges':e,'kernel_pass':True}

@torch.inference_mode()
def main():
    init();checks=verify_kernel();print('kernel verification',checks,flush=True)
    tests={'24':get_data('triple',384,51024,24),'96':get_data('triple',384,51096,96),'96_16':stress_data(384,95096,96,16)}
    result=dict(environment=dict(torch=torch.__version__,python=platform.python_version(),numpy=np.__version__,threads=torch.get_num_threads(),cpu=platform.processor(),device='CPU FP32'),config=dict(refresh=32,protected='both FPN subgroups: 48 neurons',repeats=5,test_samples=384,weights='original architecture trained 20 epochs, 1024 samples, seeds 11/22'),checks=checks,results=[])
    for seed in (11,22):
        torch.manual_seed(seed);model=Model('A256',seed);model.load_state_dict(torch.load(f'weights_{seed}.pt',map_location='cpu',weights_only=True));model.eval();core=model.blocks['3'].core
        recs={k:(None if k=='dense' else Recurrence(core,'sparse' if k=='sparse' else 'lazy',eps or 0.,32)) for k,eps in CONFIG}
        baseline={};trace={};cur={k:{'seed':seed,'mode':k,'eps':eps,'quality':{},'timing':{},'recurrent_only':{}} for k,eps in CONFIG}
        for case,(x,y) in tests.items():
            switch(core,None);cap=[]
            def hook(_m,_inp,ret):cap.append(ret[0].clone())
            handle=core.register_forward_hook(hook)
            p=torch.cat([model(z)[0] for z in x.split(128)]);handle.remove();baseline[case]=p;trace[case]=cap[0]
            for k,_ in CONFIG:
                rec=recs[k];switch(core,rec)
                if rec:rec.reset_stats()
                q=torch.cat([model(z)[0] for z in x.split(128)])
                assert torch.isfinite(q).all()
                v=metrics(q,y);v.update(max_logit_error=float((q-p).abs().max()),mean_logit_error=float((q-p).abs().mean()),final_head_disagreement=float((preds(q[:,-1])!=preds(p[:,-1])).float().mean()))
                if rec:v.update(rec.stats())
                if k in ('sparse','eps_0'):assert torch.allclose(q,p,atol=2e-4,rtol=2e-4),(seed,k,case,v)
                cur[k]['quality'][case]=v
            print('quality',seed,case,[(k,round(100*cur[k]['quality'][case]['joint'],2),round(100*cur[k]['quality'][case].get('edge_skipped',0),2)) for k,_ in CONFIG],flush=True)
        # Correct streaming behavior for exact and approximate cache reset at chunks.
        x=tests['24'][0][:4];switch(core,None);p,st,_=model(x)
        for k in ('sparse','eps_0','eps_0.0001'):
            rec=recs[k];switch(core,rec);out=[];states=None
            for t in range(0,24,8):q,states,_=model(x[:,t:t+8],states,t);out.append(q)
            e=float((torch.cat(out,1)-p).abs().max());cur[k]['chunk_max_error']=e
            if k in ('sparse','eps_0'):assert e<2e-4
        # Rotate order of conditions each round; no training or profiler concurrently.
        for case in ('24','96','96_16'):
            x=tests[case][0]
            for b in (1,128):
                xb=x[:b].contiguous();hseq=trace[case][:b];prev=[torch.zeros_like(hseq[:,0])]+[hseq[:,j].contiguous() for j in range(hseq.shape[1]-1)]
                w=core.w*core.mask
                def core_only(rec):
                    if rec is None:
                        for h in prev:F.linear(h,w)
                    else:
                        rec.begin(prev[0])
                        for j,h in enumerate(prev):rec.step(h,j)
                all_times={k:[] for k,_ in CONFIG};op_times={k:[] for k,_ in CONFIG}
                for k,_ in CONFIG:
                    switch(core,recs[k]);model(xb);core_only(recs[k])
                for r in range(5):
                    order=CONFIG[r:]+CONFIG[:r]
                    for k,_ in order:
                        rec=recs[k];switch(core,rec);all_times[k].append(measure(lambda:model(xb)));op_times[k].append(measure(lambda:core_only(rec)))
                for k,_ in CONFIG:
                    key=f'{case}_b{b}';cur[k]['timing'][key]=dict(cpu_ms=float(np.median(np.array(all_times[k])[:,0])),wall_ms=float(np.median(np.array(all_times[k])[:,1])),raw=all_times[k]);cur[k]['recurrent_only'][key]=dict(cpu_ms=float(np.median(np.array(op_times[k])[:,0])),wall_ms=float(np.median(np.array(op_times[k])[:,1])),raw=op_times[k])
                print('timing',seed,case,b,[(k,round(cur[k]['timing'][f'{case}_b{b}']['cpu_ms'],2)) for k,_ in CONFIG],flush=True)
        result['results'].extend(cur.values());Path('results_lsu.json').write_text(json.dumps(result,indent=2))
    print('DONE',len(result['results']),flush=True)

if __name__=='__main__':main()
