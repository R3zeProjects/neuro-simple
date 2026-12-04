"""Peak tracked PyTorch CPU tensor storage, not RSS/VRAM."""
import json,os,itertools
from pathlib import Path
import torch
from lab import Plan,switch
from isb import Model
from benchmark import init
from brain import get_data
@torch.no_grad()
def main():
    init();torch.set_num_interop_threads(1);seed=11;torch.manual_seed(seed);m=Model('A256',seed);m.load_state_dict(torch.load(f'weights_{seed}.pt',weights_only=True));m.eval();c=m.blocks['3'].core
    x=get_data('triple',128,51024,24)[0];result=[]
    for name in ('original','P','B','E','BE','PBE','bf16'):
        p=None if name in ('original','bf16') else Plan(c,name);switch(c,p)
        def f():
            if name=='bf16':
                with torch.autocast('cpu',dtype=torch.bfloat16):return m(x)
            return m(x)
        f()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True,record_shapes=True,with_stack=True) as pr:f()
        raw='tmp_memory.raw.json.gz';pr.export_memory_timeline(raw,device='cpu')
        import gzip
        events=json.load(gzip.open(raw,'rt'));os.unlink(raw)
        pre=sum(e[2] for e in events if e[1]==1);live=pre;peak=pre;creates=0
        for ts,group in itertools.groupby([e for e in events if e[1]!=1],key=lambda e:e[0]):
            rows=list(group);live+=sum(e[2] for e in rows);peak=max(peak,live);creates+=sum(e[2] for e in rows if e[1]==2)
        r=dict(mode=name,preexisting_tracked_bytes=pre,peak_tracked_bytes=peak,peak_increment_bytes=peak-pre,cumulative_create_bytes=creates,plan_bytes=0 if p is None else p.extra);result.append(r);print(r,flush=True)
        Path('memory_results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
