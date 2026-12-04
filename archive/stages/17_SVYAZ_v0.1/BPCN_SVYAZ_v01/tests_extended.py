from svyaz import *
from smoke import load
from native_merge import MergePlan,NativeMerge
from experiment import make_case
import json,hashlib

def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);checks=[];budgets=[]
    with torch.no_grad():
        for seed in (11,22):
            base=ROOT/'checkpoints'/f'mlp_warm_{seed}.pt';new=ROOT/'checkpoints'/f'svyaz_{seed}.pt'
            old=torch.load(base,weights_only=True);sd=torch.load(new,weights_only=True)
            assert all(torch.equal(v,sd[k]) for k,v in old.items())
            assert set(sd)-set(old)=={'block.core.router','block.core.rate_logits'}
            m=load(seed);c=merge_from(m.block.core);m.load_state_dict(sd);c.check(.2)
            x,y=make_case(2,82400+seed,96,4,0);x[:,:,8]*=.75;x[:,:,11]*=.75;x[:,:,21]*=.75
            ref,st,_=m(x);result={'seed':seed,'frozen_checkpoint_equal':True,'near':int((c.mask&c.local).sum()),'far':int((c.mask&c.far).sum()),'paths':{},'sha256_original':hashlib.sha256(base.read_bytes()).hexdigest(),'sha256_new':hashlib.sha256(new.read_bytes()).hexdigest()}
            assert result['near']==5734 and result['far']==2458
            for name,mode,approx in [('exact',5,0),('poly16',5,16),('lsu_exact',2,0)]:
                p=MergePlan(c,mode,1,approx);c.native_plan=p;c.__class__=NativeMerge;q,s,_=m(x);err=float((ref-q).abs().max());se=max(float((a-b).abs().max()) for a,b in zip(st[:4],s[:4]));assert err<.005 and se<.005
                result['paths'][name]={'max_logit':err,'max_state':se}
                p.close()
                try:m(x);raise AssertionError('closed plan accepted')
                except RuntimeError as e:assert 'closed' in str(e)
                c.__class__=MergeCore
            p=MergePlan(c,5,1,16);c.native_plan=p;c.__class__=NativeMerge
            bad=x.clone();bad[0,0,0]=float('nan')
            try:m(bad);raise AssertionError('NaN accepted')
            except ValueError as e:assert 'nonfinite' in str(e)
            p.close();c.__class__=MergeCore;result['closed_plan_rejected']=True;result['nonfinite_input_rejected']=True
            x,_=make_case(2,84000+seed,24);_,s,_=m(x);z=x[:,8:16].clone();z[:,:,11]=0;z[:,:,21:23]=0;_,ss,_=m(z,s,24);assert torch.equal(s.h[:,96:192],ss.h[:,96:192]) and torch.equal(s.m[:,96:192],ss.m[:,96:192]);result['ACC_idle_hold_exact']=True;checks.append(result)
            if seed==11:
                for i,(name,n,role) in enumerate(BANKS):
                    # Ownership convention: recurrent/projection rows and readout columns attributed to bank.
                    core=n*(512+3*25+4+4);special=0 if i==1 else 2
                    prefixes={1:('heads.','cells.'),5:('key.','value.','read.','mem_gate.','router'),6:('bg_gate.',),8:('prediction.','correction.')}.get(i,())
                    special+=sum(v.numel() for k,v in c.named_parameters() if any(k.startswith(p) for p in prefixes))
                    budgets.append({'bank':name,'role':role,'neurons':n,'allocated':core+special,'recurrent_mask_edges':int(c.mask[c.group==i].sum()),'specialized':special})
                assert sum(r['allocated'] for r in budgets)+4==sum(p.numel() for p in c.parameters())
    (ROOT/'extended_checks.json').write_text(json.dumps({'checks':checks,'bank_budget':budgets,'shared_output_bias':4},indent=2));print(json.dumps({'checks':checks,'bank_budget':budgets},indent=2))
if __name__=='__main__':main()
