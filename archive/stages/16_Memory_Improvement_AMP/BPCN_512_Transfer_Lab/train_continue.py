"""Short controlled training continuation with Adam, same initial checkpoint and batches."""
import json,time,statistics,copy
from pathlib import Path
import torch
from torch.nn import functional as F
from training import set_mode
from isb import Model
from brain import get_data,loss
from compute import intermediate
from optimize import stress_data
from run import assess
from benchmark import init
from final_bench import memory

def train_step(m,opt,x,y,s,r):
    opt.zero_grad(set_to_none=True);p,_,aux=m(x);sm=x[:,:,11]>0;rm=(x[:,:,21]+x[:,:,22])>0
    l=loss(p[:,-1],y,'triple')+.25*(F.cross_entropy(p[:,:,4:11][sm],s[sm])+F.cross_entropy(p[:,:,11:][rm],r[rm]))+.05*aux
    l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();m.project();return float(l.detach())

def main():
    init();torch.set_num_interop_threads(1);rows=[];mem=[];modes=['ref','BE_train','BEF_train','BE_cp24','BEPF_cp24']
    tests={'24':get_data('triple',384,51024,24),'96':get_data('triple',384,51096,96),'96_16':stress_data(384,95096,96,16)}
    for seed in (11,22):
        torch.manual_seed(seed);base=Model('A256',seed);base.load_state_dict(torch.load(f'weights_{seed}.pt',weights_only=True));x,y=get_data('triple',1024,42001,24);s,r=intermediate(x,y)
        models={k:copy.deepcopy(base) for k in modes};opts={k:torch.optim.Adam(m.parameters(),lr=.0005) for k,m in models.items()};times={k:[] for k in modes};losses={k:[] for k in modes}
        for k,m in models.items():m.train();set_mode(m.blocks['3'].core,k)
        # Warm up with the same first step, measure remaining seven steps. Interleave order.
        for j,idx in enumerate(torch.arange(len(x)).split(128)):
            for k in (modes if j%2==0 else modes[::-1]):
                t=time.process_time_ns();l=train_step(models[k],opts[k],x[idx],y[idx],s[idx],r[idx]);d=(time.process_time_ns()-t)/1e6
                if j:times[k].append(d)
                losses[k].append(l)
        ref=models['BE_train'];ref_state=ref.state_dict()
        for k,m in models.items():
            dif=max(float((v-ref_state[n]).abs().max()) for n,v in m.state_dict().items() if v.is_floating_point());z=dict(seed=seed,mode=k,ms=statistics.median(times[k]),total_ms=sum(times[k]),losses=losses[k],max_weight_or_float_buffer_error=dif,quality={a:assess(m,*b) for a,b in tests.items()});rows.append(z);print(z,flush=True)
        Path('continue_results.json').write_text(json.dumps(rows,indent=2))
        if seed==11:
            # Track training tensor peak on fresh identical models, B16, T96. Includes Adam state and backward.
            for k in ('ref','BE_train','BEF_train','BE_cp24'):
                m=copy.deepcopy(base);set_mode(m.blocks['3'].core,k);m.train();o=torch.optim.Adam(m.parameters(),lr=.0005);xx,yy=get_data('triple',16,51096,96);ss,rr=intermediate(xx,yy)
                train_step(m,o,xx,yy,ss,rr);z=memory(lambda:train_step(m,o,xx,yy,ss,rr));z.update(mode=k,length=96,batch=16);mem.append(z);print('train_memory',z,flush=True);Path('train_memory.json').write_text(json.dumps(mem,indent=2))
if __name__=='__main__':main()
