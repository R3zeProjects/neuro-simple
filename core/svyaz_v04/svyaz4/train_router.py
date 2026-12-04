from __future__ import annotations
import argparse,json,time,random
from pathlib import Path
import torch
from torch.nn import functional as F
from .neural import Router,batch_encode,MAX_T,RELATIONS,NeuralRouter
from .training_data import dataset

def tensors(rows):
    x,valid,_=batch_encode([r[0] for r in rows]);assert all(valid)
    y=torch.tensor([r[1] for r in rows]);r=torch.tensor([z[2] for z in rows]);t=torch.full((len(rows),MAX_T),-100,dtype=torch.long)
    for i,z in enumerate(rows):t[i,:len(z[3])]=torch.tensor(z[3])
    return x,y,r,t

def eval_raw(model,rows,data):
    model.eval();cnt=0;good=0;opok=0;relok=0
    with torch.no_grad():
        for start in range(0,len(rows),256):
            x,y,r,t=[z[start:start+256] for z in data];a,b,c=model(x);a=a.argmax(-1);b=b.argmax(-1);c=c.argmax(-1)
            ok=((c==t)|(t==-100)).all(-1);valid=y!=0;cnt+=len(y);opok+=int((a==y).sum());relok+=int(((b==r)&valid).sum());good+=int(((a==y)&((~valid)|((b==r)&ok))).sum())
    return dict(n=cnt,intent=opok/cnt,exact=good/cnt,relation=relok/sum(z[1]!=0 for z in rows))

def train(seed,n,epochs,output,resume=None,expanded=False):
    torch.manual_seed(seed);torch.set_num_threads(2)
    train=dataset(n,seed+(410000 if expanded else 100000),'expanded' if expanded else 'train');val=dataset(768,seed+(510000 if expanded else 200000),'expanded' if expanded else 'train');test=dataset(1024,seed+300000,'ood');tx=tensors(train);vx=tensors(val);testx=tensors(test)
    model=Router();
    if resume:model.load_state_dict(torch.load(resume,weights_only=True)['state'])
    opt=torch.optim.AdamW(model.parameters(),lr=.0015 if resume else .002,weight_decay=.001);g=torch.Generator().manual_seed(seed+50);hist=[];t0=time.perf_counter();best=-1;best_sd=None
    for epoch in range(epochs):
        model.train();total=0
        for idx in torch.randperm(n,generator=g).split(128):
            x,y,r,t=[z[idx] for z in tx];a,b,c=model(x);mask=y!=0
            loss=F.cross_entropy(a,y)+F.cross_entropy(b[mask],r[mask])+1.5*F.cross_entropy(c.reshape(-1,4),t.flatten(),ignore_index=-100)
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();total+=float(loss.detach())*len(idx)
        v=eval_raw(model,val,vx);hist.append(dict(epoch=epoch+1,loss=total/n,validation=v));print(seed,hist[-1],flush=True)
        if v['exact']>best:best=v['exact'];best_sd={k:v.detach().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_sd);raw=eval_raw(model,test,testx);output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    ck=dict(version=1,relations=list(RELATIONS),state=model.state_dict(),threshold=.65)
    torch.save(ck,output)
    # Calibrate on validation only. Select the most permissive threshold with <=2% accepted bad proposals,
    # otherwise retain the safest tested threshold. Calibration does not guarantee OOD reliability.
    rt=NeuralRouter(output);rt.threshold=0.;pred=[]
    for i in range(0,len(val),128):pred+=rt.predict_many([z[0] for z in val[i:i+128]])
    def isgood(p,z):return p.intent==('reject','write','read')[z[1]] and (z[1]==0 or (p.entity==z[4] and p.relation==z[5] and (z[1]!=1 or p.value==z[6])))
    calibration=[]
    for th in (.50,.60,.65,.70,.75,.80,.85,.90,.95,.98):
        accepted=[(p,z) for p,z in zip(pred,val) if p.intent!='reject' and p.confidence>=th];bad=sum(not isgood(p,z) for p,z in accepted);calibration.append(dict(threshold=th,accepted=len(accepted),bad=bad,error=bad/max(1,len(accepted))))
    ok=[x for x in calibration if x['error']<=.02 and x['accepted']>0];chosen=(ok[0] if ok else min(calibration,key=lambda x:(x['error'],-x['accepted'])))['threshold'];ck['threshold']=chosen;torch.save(ck,output)
    result=dict(seed=seed,n=n,epochs=epochs,expanded=expanded,resume=resume,parameters=sum(p.numel() for p in model.parameters()),seconds=time.perf_counter()-t0,history=hist,ood_raw=raw,threshold=chosen,calibration=calibration)
    output.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('DONE',seed,raw,chosen,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=11);p.add_argument('--n',type=int,default=12000);p.add_argument('--epochs',type=int,default=6);p.add_argument('--output',default='weights_v04/router_11.pt');p.add_argument('--resume');p.add_argument('--expanded',action='store_true');a=p.parse_args();train(a.seed,a.n,a.epochs,a.output,a.resume,a.expanded)
