"""Compare exact event compaction against the uncompressed operator on shared weights."""
import json,time,statistics
import torch
from optimize import FastACC, stress_data
from brain import get_data, loss
from benchmark import init

def main():
    init();torch.manual_seed(19);a=FastACC(256,19,'operator');b=FastACC(256,19,'event');b.load_state_dict(a.state_dict());rows=[]
    for length,ops in [(24,4),(96,4),(96,16)]:
        x,y=(get_data('triple',128,7003,length) if ops==4 else stress_data(128,7003,length,ops));p=a(x,steps=True);q=b(x,steps=True);assert torch.allclose(p,q,atol=3e-6,rtol=1e-5)
        a.zero_grad();b.zero_grad();la=loss(p[:,-1],y,'triple')+.05*a.aux;lb=loss(q[:,-1],y,'triple')+.05*b.aux;la.backward();lb.backward();errs=[]
        for (n,v),(m,w) in zip(a.named_parameters(),b.named_parameters()):
            assert n==m
            if v.grad is None:assert w.grad is None;continue
            assert torch.allclose(v.grad,w.grad,atol=3e-6,rtol=3e-4),n;errs.append(float((v.grad-w.grad).abs().max()))
        row=dict(length=length,ops=ops,logit_error=float((p-q).detach().abs().max()),grad_error=max(errs))
        with torch.no_grad():
            for model in [a,b]:model(x);model(x)
            ts={'operator':[],'event':[]}
            for i in range(12):
                for name,model in ([('operator',a),('event',b)] if i%2==0 else [('event',b),('operator',a)]):
                    st=time.process_time();model(x);ts[name].append((time.process_time()-st)*1000)
            row['ms']={k:statistics.median(v) for k,v in ts.items()}
        rows.append(row);print(row,flush=True)
    open('event_results.json','w').write(json.dumps(rows,indent=2))
if __name__=='__main__':main()
