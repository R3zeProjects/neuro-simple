"""Compare additional dead-work elimination against BE and the candidate, including chunking and memory."""
import json,statistics,gzip,itertools,os,time
from pathlib import Path
import torch,numpy as np
from benchmark import init
from brain import get_data
from optimize import stress_data
from isb import Model,State
from lab import Plan,switch,quality,measure
from native_backend import NativePlan,NativeISB
MODES={'BE':None,'csr_avx2':(1,1,0,0,True),'csr_poly16':(1,1,16,0,True),'skip_exact':(5,1,0,0,True),'skip_poly16':(5,1,16,0,True),'lsu_poly16':(2,1,16,0,True)}

def memory(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True,record_shapes=True,with_stack=True) as pr:fn()
    path='memory_tmp.raw.json.gz';pr.export_memory_timeline(path,device='cpu');events=json.load(gzip.open(path,'rt'));os.unlink(path)
    pre=sum(e[2] for e in events if e[1]==1);live=pre;peak=pre;creates=0
    for ts,group in itertools.groupby([e for e in events if e[1]!=1],key=lambda e:e[0]):
        a=list(group);live+=sum(e[2] for e in a);peak=max(peak,live);creates+=sum(e[2] for e in a if e[1]==2)
    return dict(peak_tracked_bytes=peak,peak_increment_bytes=peak-pre,cumulative_create_bytes=creates,preexisting_bytes=pre)

@torch.no_grad()
def main():
    init();torch.set_num_interop_threads(1);rows=[];mem=[];tests={'24':get_data('triple',384,51024,24),'96':get_data('triple',384,51096,96),'96_16':stress_data(384,95096,96,16),'384_64':stress_data(128,95384,384,64)}
    # Separate random input test, preserving arbitrary event values and non-onehot operator mixtures.
    for seed in (11,22):
        torch.manual_seed(seed);m=Model('A256',seed);m.load_state_dict(torch.load(f'weights_{seed}.pt',weights_only=True));m.eval();c=m.blocks['3'].core;be=Plan(c,'BE');plans={k:NativePlan(c,*v) for k,v in MODES.items() if v}
        def run(k,x,s=None,offset=0):
            if k=='BE':switch(c,be)
            else:c.__class__=NativeISB;c.native_plan=plans[k]
            return m(x,s,offset)
        cur={k:dict(seed=seed,mode=k,quality={},timing={},state={},plan_bytes=0 if k=='BE' else plans[k].plan_bytes,torch_plan_bytes=0 if k=='BE' else plans[k].input_weight.numel()*4+plans[k].gh.numel()*4) for k in MODES}
        for case,(x,y) in tests.items():
            p=torch.cat([run('BE',z)[0] for z in x.split(128)])
            for k in MODES:
                q=torch.cat([run(k,z)[0] for z in x.split(128)]);cur[k]['quality'][case]=quality(q,p,y)
            print('quality',seed,case,[(k,round(cur[k]['quality'][case]['disagree']*100,5),round(cur[k]['quality'][case]['max_error'],6)) for k in MODES],flush=True)
        x=tests['96'][0][:8];p,ps,pa=run('BE',x)
        for k in MODES:
            q,qs,qa=run(k,x);s=None;parts=[]
            for j in range(0,96,8):v,s,_=run(k,x[:,j:j+8],s,j);parts.append(v)
            cur[k]['state']=dict(chunk=float((torch.cat(parts,1)-q).abs().max()),h=float((qs['3'].h-ps['3'].h).abs().max()),m=float((qs['3'].m-ps['3'].m).abs().max()),A=float((qs['3'].A-ps['3'].A).abs().max()),aux=float((qa-pa).abs()))
        # Direct core check on finite fractional event markers; full state and aux.
        xx=torch.randn(3,24,24)*.3;xx[:,:,11]=torch.rand(3,24);xx[:,:,21:23]=torch.rand(3,24,2);xx[:,::3,11]=0;xx[:,::4,21:23]=0;xx[:,:,18:21]=torch.rand(3,24,3)
        switch(c,be);p=c(xx)
        for k in MODES:
            if k=='BE':continue
            c.__class__=NativeISB;c.native_plan=plans[k];q=c(xx);cur[k]['fractional_max']=float((p[1]-q[1]).abs().max());assert torch.isfinite(q[1]).all()
        for case in ('24','96'):
            for b in (1,128):
                x=tests[case][0][:b].contiguous();times={k:[] for k in MODES}
                for k in MODES:run(k,x)
                for i in range(7):
                    keys=list(MODES);keys=keys[i%len(keys):]+keys[:i%len(keys)]
                    for k in keys:times[k].append(measure(lambda:run(k,x)))
                for k in MODES:
                    t=np.array(times[k]);cur[k]['timing'][f'{case}_b{b}']=dict(cpu_ms=float(np.median(t[:,1])),wall_ms=float(np.median(t[:,0])),raw=times[k]);run(k,x);cur[k]['timing'][f'{case}_b{b}']['edges']=None if k=='BE' else c.last_edge_ops
                print('timing',seed,case,b,[(k,round(cur[k]['timing'][f'{case}_b{b}']['cpu_ms'],3)) for k in MODES],flush=True)
        rows.extend(cur.values());Path('final_results.json').write_text(json.dumps(rows,indent=2))
        if seed==11:
            for case in ('24','96'):
                x=tests[case][0][:128]
                for k in ('BE','csr_avx2','csr_poly16','skip_exact','skip_poly16','lsu_poly16'):
                    run(k,x);z=memory(lambda:run(k,x));z.update(mode=k,length=int(case),batch=128,native_plan_bytes=cur[k]['plan_bytes'],torch_plan_bytes=cur[k]['torch_plan_bytes']);mem.append(z);print('memory',z,flush=True)
                    Path('memory_results.json').write_text(json.dumps(mem,indent=2))
        for p in plans.values():p.close()
if __name__=='__main__':main()
