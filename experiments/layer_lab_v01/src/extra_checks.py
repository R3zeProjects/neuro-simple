"""Independent diagnostic of the official v0.4 structured path and text ablation.
Also export exact synthetic tensors and byte-corpus sampling indices.
"""
from layer_trial import ROOT,CKPT_DIR,RES_DIR,MODES,Model,bytes_tensor,CORPUS,corpus_batch,recall_batch
from structured_trial import cases
from svyaz4.legacy import load_structured
from brain import get_data
from compute import intermediate
import torch,numpy as np,json,hashlib,math
from torch.nn import functional as F

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    test=bytes_tensor(CORPUS/'lee.cor');train=bytes_tensor(CORPUS/'lee_background.cor');out={'official_structured':{},'text_no_read':{},'corpus':{}}
    datadir=ROOT/'test_data';datadir.mkdir(exist_ok=True)
    for fname in ('lee_background.cor','lee.cor'):
        raw=(CORPUS/fname).read_bytes();out['corpus'][fname]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    # Generator and indices only for real corpus; do not redistribute Lee text.
    for seed in (11,22):
        data=cases(seed);arr={}
        for k,(x,y) in data.items():arr[k+'_x']=x.numpy();arr[k+'_y']=y.numpy()
        np.savez_compressed(datadir/f'struct_test_{seed}.npz',**arr)
        g=torch.Generator().manual_seed(92001+seed);idx={}
        for t in (64,128,512,1024):
            n=32 if t<=128 else 16;idx[str(t)+'_lm_start']=torch.randint(len(test)-t-1,(n,),generator=g).numpy();nrec=128 if t<=128 else 64;idx[str(t)+'_recall_start']=torch.randint(len(test)-t-1,(nrec,),generator=g).numpy();idx[str(t)+'_recall_label']=torch.randint(8,(nrec,),generator=g).numpy()
        np.savez_compressed(datadir/f'text_test_indices_{seed}.npz',**idx)
        g=torch.Generator().manual_seed(40911+seed);idx={}
        for i in range(200):
            t=64 if i%2==0 else 128;idx[f'{i}_lm_start']=torch.randint(len(train)-t-1,(8,),generator=g).numpy();idx[f'{i}_recall_start']=torch.randint(len(train)-t-1,(8,),generator=g).numpy();idx[f'{i}_recall_label']=torch.randint(8,(8,),generator=g).numpy()
        np.savez_compressed(datadir/f'text_train_indices_{seed}.npz',**idx)
        g=torch.Generator().manual_seed(seed+2000);np.savez_compressed(datadir/f'struct_train_indices_{seed}.npz',indices=torch.randint(2048,(120,16),generator=g).numpy())
        old=load_structured(seed,native=True);rows={}
        with torch.no_grad():
            for k,(x,y) in data.items():
                ps=torch.cat([old(a)[0][:,-1] for a in x.split(8)]);ok=torch.stack([p.argmax(-1) for p in ps.split((4,7,5),-1)],-1)==y
                rows[k]={'n':len(x),'correct':ok.sum(0).tolist(),'joint':int(ok.all(1).sum())}
        old.base.block.core.native_plan.close();out['official_structured'][str(seed)]={'params':sum(p.numel() for p in old.parameters()),'metrics':rows};del old
        # All available contiguous 1024-byte test blocks, same weights with and without state contribution.
        z=test[:(len(test)-1)//1024*1024+1];x=z[:-1].reshape(-1,1024);y=z[1:].reshape(-1,1024);results={}
        for mode in MODES:
            m=Model(mode,seed);m.load_state_dict(torch.load(CKPT_DIR/f'{mode}_{seed}.pt',weights_only=True));m.eval()
            if mode!='local':m.branch.native()
            with torch.no_grad():
                sums={}
                for reset in ((False,True) if mode!='local' else (False,)):
                    total=0.
                    for a,b in zip(x.split(4),y.split(4)):
                        p,_,_=m(a,reset=reset);total+=float(F.cross_entropy(p.reshape(-1,256),b.flatten(),reduction='sum'))
                    sums['disabled' if reset else 'carry']=math.exp(total/y.numel())
                results[mode]=sums
            if mode!='local':m.branch.reference()
        out['text_no_read'][str(seed)]={'bytes':y.numel(),'ppl':results}
    x,y=get_data('triple',2048,442001,24);s,r=intermediate(x,y);np.savez_compressed(datadir/'struct_train.npz',x=x.numpy(),y=y.numpy(),s=s.numpy(),r=r.numpy())
    (RES_DIR/'extra_checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
