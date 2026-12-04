from svyaz import *
import transfer_lab as tl
from native_merge import MergePlan,NativeMerge
from native512_backend import NativePlan,NativeISB
from brain import get_data
import json
from training import set_mode

def load(seed=11,host='mlp'):
    tl.D,tl.L=(128,8) if host=='transformer' else (64,2)
    torch.manual_seed(seed);m=tl.TransferModel(host,'cold',seed)
    m.load_state_dict(torch.load(ROOT/'checkpoints'/f'{host}_warm_{seed}.pt',weights_only=True));return m.eval()

def check():
    torch.set_num_threads(1);m=load();c=m.block.core;x,y=get_data('triple',3,9041,24)
    rows=[]
    with torch.no_grad():
        c.memory_policy=0;set_mode(c,'BE_train');p0,s0,_=m(x)
        c.memory_policy=2;p2,s2,_=m(x)
        merge_from(c,False,1.);p,s,_=m(x);rows.append({'fast_vs_original':float((p-p0).abs().max()),'fast_state':float((s.fast-s0.A).abs().max())})
        c.fixed_route=0.;p,s,_=m(x);rows.append({'long_vs_amp':float((p-p2).abs().max()),'long_state':float((s.long-s2.A).abs().max())})
        c.fixed_route=-1.;c.heterogeneous=True;p,s,_=m(x)
        plan=MergePlan(c,5,1,16);c.native_plan=plan;c.__class__=NativeMerge;q,ns,_=m(x)
        rows.append({'native_logit_max':float((p-q).abs().max()),'native_state_max':max(float((a-b).abs().max()) for a,b in zip(s[:4],ns[:4])),'state_bytes_per_sample':sum(v[0].numel()*v.element_size() for v in ns[:4]),'plan_bytes':plan.plan_bytes})
        parts=[];state=None
        for off in range(0,24,8):z,state,_=m(x[:,off:off+8],state,off);parts.append(z)
        rows.append({'chunk_logit_max':float((q-torch.cat(parts,1)).abs().max()),'chunk_state_max':max(float((a-b).abs().max()) for a,b in zip(ns[:4],state[:4]))})
        # No write means AMP store is exactly unchanged. h/m and fast still evolve.
        z=x[:,8:16].clone();z[:,:,8]=0;_,after,_=m(z,ns,24);rows.append({'protected_store_unchanged':bool(torch.equal(ns.long,after.long))})
        assert rows[0]['fast_vs_original']<2e-6 and rows[1]['long_vs_amp']<2e-6
        assert rows[2]['native_logit_max']<.005 and rows[2]['native_state_max']<.005 and rows[3]['chunk_logit_max']<1e-5 and rows[4]['protected_store_unchanged']
        c.router.add_(.01)
        try:m(x);raise AssertionError('stale accepted')
        except RuntimeError as e:assert 'stale' in str(e);rows.append({'stale_plan_rejected':True})
        plan.close();c.__class__=MergeCore
    m.train();m.zero_grad(set_to_none=True);p,s,_=m(x);l=F.cross_entropy(p[:,-1,:4],y[:,0]);l.backward();rows.append({'finite_gradients':all(v.grad is None or torch.isfinite(v.grad).all().item() for v in m.parameters()),'router_grad_norm':float(c.router.grad.norm()),'rate_grad_norm':float(c.rate_logits.grad.norm())});assert rows[-1]['finite_gradients'] and rows[-1]['router_grad_norm']>0 and rows[-1]['rate_grad_norm']>0
    # Compare checkpointed vs direct gradients with exact same weights.
    ref={n:v.grad.clone() for n,v in m.named_parameters() if v.grad is not None};m.zero_grad(set_to_none=True);c.cp_chunk=8;p,_,_=m(x);F.cross_entropy(p[:,-1,:4],y[:,0]).backward();ge=max(float((v.grad-ref[n]).abs().max()) for n,v in m.named_parameters() if n in ref);assert ge<1e-5;rows.append({'checkpoint_gradient_max':ge})
    print(json.dumps(rows,indent=2));(ROOT/'verification.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':check()
