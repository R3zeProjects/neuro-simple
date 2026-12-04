import torch,time,sys,json
from torch.nn import functional as F
from isb import Model
from benchmark import init
from brain import get_data,loss
from compute import intermediate
from run import assess
from optimize import stress_data
from pathlib import Path

def train(seed):
    init();torch.manual_seed(seed);m=Model('A256',seed)
    x,y=get_data('triple',1024,41001,24);s,r=intermediate(x,y)
    opt=torch.optim.Adam(m.parameters(),lr=.003);rng=torch.Generator().manual_seed(seed+999);hist=[];start=time.process_time()
    for ep in range(20):
        m.train();total=0.
        for idx in torch.randperm(len(x),generator=rng).split(128):
            opt.zero_grad(set_to_none=True);xx=x[idx];p,_,aux=m(xx);sm=xx[:,:,11]>0;rm=(xx[:,:,21]+xx[:,:,22])>0
            l=loss(p[:,-1],y[idx],'triple')+.25*(F.cross_entropy(p[:,:,4:11][sm],s[idx][sm])+F.cross_entropy(p[:,:,11:][rm],r[idx][rm]))+.05*aux
            assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();m.project();total+=float(l.detach())*len(idx)
        hist.append(total/len(x))
        if (ep+1)%5==0: print(seed,ep+1,hist[-1],flush=True)
    sec=time.process_time()-start
    torch.save(m.state_dict(),f'weights_{seed}.pt')
    tests={'24':get_data('triple',384,51024,24),'96':get_data('triple',384,51096,96),'96_16':stress_data(384,95096,96,16)}
    metrics={k:assess(m,*v) for k,v in tests.items()}
    Path(f'train_{seed}.json').write_text(json.dumps(dict(seed=seed,train_cpu_s=sec,history=hist,metrics=metrics),indent=2))
    print('DONE',seed,sec,metrics,flush=True)
if __name__=='__main__':train(int(sys.argv[1]))
