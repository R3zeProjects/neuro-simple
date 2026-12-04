"""GRU baseline matched to measured training CPU time of joint/develop per seed."""
from brain import *

def run_matched(spec):
    seed,limit,width=spec;torch.manual_seed(seed);n=256
    x,y=get_data('joint',1024,41001,24);tests={l:get_data('joint',768,51000+l,l) for l in (24,48,96)}
    m=GRUBaseline(13,width,11);opt=torch.optim.Adam(m.parameters(),lr=.003);order=torch.Generator().manual_seed(seed+999)
    ep=steps=0;history=[];start=time.process_time()
    while time.process_time()-start<limit:
        m.train();total=count=0
        for idx in torch.randperm(len(y),generator=order).split(128):
            if time.process_time()-start>=limit:break
            opt.zero_grad(set_to_none=True);p=m(x[idx]);l=loss(p,y[idx],'joint');l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();steps+=1;total+=float(l.detach())*len(idx);count+=len(idx)
        if count:history.append(total/count);ep+=1
    sec=time.process_time()-start;metrics={str(k):evaluate(m,*d,'joint') for k,d in tests.items()}
    return dict(seed=seed,width=width,active=sum(p.numel() for p in m.parameters()),cpu_budget=limit,cpu_s=sec,steps=steps,epochs=ep,loss_history=history,metrics=metrics)

if __name__=='__main__':
    init();a=json.loads(Path('results_joint.json').read_text())['results'];spec=[(r['seed'],r['cpu_s'],next(q['width'] for q in a if q['mode']=='gru' and q['seed']==r['seed'])) for r in a if r['mode']=='develop'];rows=[]
    with cf.ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        for f in cf.as_completed([pool.submit(run_matched,s) for s in spec]):
            r=f.result();rows.append(r);print(r['seed'],r['cpu_s'],r['steps'],[round(v['accuracy']*100,2) for v in r['metrics'].values()],flush=True)
            Path('results_matched_cpu.json').write_text(json.dumps({'protocol':'CPU training time cap of paired develop run, same data and width as GRU, more updates allowed, no validation or test tuning','results':rows},indent=2))
