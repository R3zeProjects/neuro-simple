import json,statistics,time,os,hashlib
from pathlib import Path
import numpy as np,torch
from benchmark import init
from brain import get_data
from optimize import stress_data
from isb import Model,FullISB
from lab import Plan,switch,quality,measure
from native_backend import NativePlan,NativeISB,lib,ptr
# native mode: dense 0, CSR 1, CSC delta exact 2, packed INT8 3, INT4 4
MODES={'BE':None,'dense_scalar':(0,0,0,0,True),'dense_avx2':(0,1,0,0,True),'csr_scalar':(1,0,0,0,True),'csr_avx2':(1,1,0,0,True),'csr_rebuild':(1,1,0,0,False),'lsu_exact':(2,1,0,0,True),'csr_poly4':(1,1,4,0,True),'csr_poly8':(1,1,8,0,True),'csr_poly16':(1,1,16,0,True),'lsu_poly16':(2,1,16,0,True),'csr_rank4':(1,1,0,4,True),'csr_rank8':(1,1,0,8,True),'csr_poly16_rank8':(1,1,16,8,True),'csr_int8':(3,1,0,0,True),'csr_int4':(4,1,0,0,True),'csr_int8_poly16':(3,1,16,0,True),'csr_int4_poly16_rank8':(4,1,16,8,True)}
@torch.no_grad()
def main():
    init();torch.set_num_interop_threads(1);rows=[];acts=[]
    tests={'24':get_data('triple',384,51024,24),'96':get_data('triple',384,51096,96),'96_16':stress_data(384,95096,96,16),'384_64':stress_data(128,95384,384,64)}
    for seed in (11,22):
        torch.manual_seed(seed);m=Model('A256',seed);m.load_state_dict(torch.load(f'weights_{seed}.pt',weights_only=True));m.eval();core=m.blocks['3'].core;be=Plan(core,'BE');plans={k:NativePlan(core,*v) for k,v in MODES.items() if v}
        def run(k,x,s=None,offset=0):
            if k=='BE':switch(core,be)
            else:core.__class__=NativeISB;core.native_plan=plans[k]
            return m(x,s,offset)
        cur={k:dict(seed=seed,mode=k,quality={},timing={},plan_bytes=0 if k=='BE' else plans[k].plan_bytes,chunk={}) for k in MODES}
        if seed==11:
            x=torch.linspace(-18,18,1000001);y=torch.empty_like(x);z=torch.empty_like(x)
            for k in ('csr_poly4','csr_poly8','csr_poly16'):
                lib.activation_eval(plans[k].handle,ptr(x),ptr(y),ptr(z),x.numel());acts.append(dict(mode=k,tanh_max=float((y-x.tanh()).abs().max()),sigmoid_max=float((z-x.sigmoid()).abs().max())))
            print('activation',acts,flush=True)
        for case,(x,y) in tests.items():
            p=torch.cat([run('BE',z)[0] for z in x.split(128)])
            for k in MODES:
                q=torch.cat([run(k,z)[0] for z in x.split(128)]);assert torch.isfinite(q).all();cur[k]['quality'][case]=quality(q,p,y)
            print('quality',seed,case,[(k,round(cur[k]['quality'][case]['joint']*100,2),round(cur[k]['quality'][case]['max_error'],5)) for k in MODES],flush=True)
        # chunk and state comparison on known and new sequences
        x=tests['96'][0][:8];base,bs,ba=run('BE',x)
        for k in MODES:
            full,fs,fa=run(k,x);s=None;outs=[]
            for i in range(0,96,8):o,s,_=run(k,x[:,i:i+8],s,i);outs.append(o)
            cur[k]['chunk']=dict(full_vs_chunk=float((torch.cat(outs,1)-full).abs().max()),vs_be=float((full-base).abs().max()),h=float((fs['3'].h-bs['3'].h).abs().max()),m=float((fs['3'].m-bs['3'].m).abs().max()),A=float((fs['3'].A-bs['3'].A).abs().max()),aux=float((fa-ba).abs()))
        for case in ('24','96'):
            for b in (1,128):
                x=tests[case][0][:b].contiguous();modes=list(MODES);times={k:[] for k in modes}
                for k in modes:run(k,x)
                for i in range(5):
                    order=modes[(i*5)%len(modes):]+modes[:(i*5)%len(modes)]
                    for k in order:times[k].append(measure(lambda:run(k,x)))
                for k in modes:
                    t=np.array(times[k]);cur[k]['timing'][f'{case}_b{b}']=dict(cpu_ms=float(np.median(t[:,1])),wall_ms=float(np.median(t[:,0])),raw=times[k])
                print('timing',seed,case,b,[(k,round(cur[k]['timing'][f'{case}_b{b}']['cpu_ms'],3)) for k in modes],flush=True)
        rows.extend(cur.values());Path('results.json').write_text(json.dumps(dict(activation=acts,results=rows,environment={'torch':torch.__version__,'cpu':next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'cuda':torch.cuda.is_available(),'threads':1},checkpoint_hashes={f'weights_{s}.pt':hashlib.sha256(Path(f'weights_{s}.pt').read_bytes()).hexdigest() for s in (11,22)}),indent=2))
        for p in plans.values():p.close()
if __name__=='__main__':main()
