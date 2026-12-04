from experiment import *
from group_model import *
import time,json

def tests(seed,n=64):
    # Separate generation stream from original training and prior heldout sets.
    a={f'delay{T}':make_case(n,970000+seed,T) for T in (24,96,256,1024,4096)}
    for w in (1,4,16,64,256):
        for gap in (0,256):a[f'rewrite{w}_gap{gap}']=make_case(n,980000+seed,1024,w,gap)
    for gap in (0,256):a[f'stable64_gap{gap}']=make_case(n,990000+seed,1024,64,gap,True)
    for T,op in ((96,16),(384,64)):a[f'rules{op}']=stress_data(n,995000+seed,T,op)
    return a

def baseline(seed,mode):
    m=load(seed);c=m.block.core
    if mode=='merge_trained':merge_from(c,True);m.load_state_dict(torch.load(ROOT/'checkpoints'/f'svyaz_{seed}.pt',weights_only=True))
    p=native(m,mode);return m,p

@torch.no_grad()
def run(seed,mode):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if mode in ('original','amp','merge_trained'):m,p=baseline(seed,mode)
    elif mode=='selective':
        m=new_model(seed);s=torch.load(ROOT/'checkpoints'/f'selective_{seed}.pt',weights_only=True);m.assoc_head.load_state_dict(s['head']);m.read_mix.data.copy_(s['mix']);p=m.base.block.core.native_plan
    elif mode=='group':m=load_group(seed);p=m.base.block.core.native_plan
    elif mode in ('final','compact'):
        from operator_train import load_final
        m=load_final(seed,compact=mode=='compact');p=m.base.block.core.native_plan
    else:raise ValueError(mode)
    rows={};ts=time.perf_counter()
    for k,(x,y) in tests(seed).items():
        rows[k]=assess(m,x,y);print(seed,mode,k,rows[k],flush=True)
    p.close();(ROOT/f'fresh_{seed}_{mode}.json').write_text(json.dumps(dict(seed=seed,mode=mode,rows=rows,wall_s=time.perf_counter()-ts),indent=2))
if __name__=='__main__':
    import sys;run(int(sys.argv[1]),sys.argv[2])
