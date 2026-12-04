from operator_train import *
import json
@torch.no_grad()
def verify():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);out=[]
    for seed in (11,22):
        x,y=make_case(4,910001+seed,96,16,0,False)
        # independent reference, full matrix and compact projected state.
        full=load_final(seed,native=False);compact=load_final(seed,native=False,compact=True)
        a,s,_=full(x);b,t,_=compact(x);basis=full.base.block.core.address_basis
        projected=torch.einsum('ak,bkv->bav',basis,s.long)
        row=dict(seed=seed,full_compact_ref_logit=float((a-b).abs().max()),projected_state=float((projected-t.long).abs().max()),orthogonality_error=float((basis@basis.T-torch.eye(4)).abs().max()))
        assert row['full_compact_ref_logit']<1e-4 and row['projected_state']<1e-5
        # All full-matrix and compact model output routes compared to reference.
        for name,c,ref,st in [('full',full,a,s),('compact',compact,b,t)]:
            core=c.base.block.core;p=AddressPlan(core,5,1,16);core.native_plan=p;core.__class__=NativeAddress
            q,ns,_=c(x);row[name+'_native_logit']=float((q-ref).abs().max());row[name+'_native_state']=max(float((v-w).abs().max()) for v,w in zip(ns[:4],st[:4]));assert row[name+'_native_logit']<.005 and row[name+'_native_state']<.005
            parts=[];state=None
            for i in range(0,x.shape[1],8):z,state,_=c(x[:,i:i+8],state,i);parts.append(z)
            row[name+'_chunk_logit']=float((q-torch.cat(parts,1)).abs().max());row[name+'_chunk_state']=max(float((v-w).abs().max()) for v,w in zip(ns[:4],state[:4]));assert row[name+'_chunk_logit']<1e-5 and row[name+'_chunk_state']<1e-5
            row[name+'_state_bytes']=sum(v[0].numel()*v.element_size() for v in ns[:4]);row[name+'_plan_bytes']=p.plan_bytes
            # A different address must leave protected slots unchanged; write at a known observable key.
            z=x[:,0:1].clone();z[:,:,8]=1;z[:,:,9]=0;ids=z[:,:,:4].argmax(-1).squeeze(1)
            _,after,_=c(z,ns,x.shape[1]);before=ns.long if name=='compact' else torch.einsum('ak,bkv->bav',basis,ns.long);after=after.long if name=='compact' else torch.einsum('ak,bkv->bav',basis,after.long);mask=torch.arange(4)[None,:]!=ids[:,None];row[name+'_unrelated_write_max']=float((after-before)[mask].abs().max());assert row[name+'_unrelated_write_max']<1e-5
            z[:,:,8]=0;_,after,_=c(z,ns,x.shape[1]);row[name+'_no_write_bit_exact']=bool(torch.equal(ns.long,after.long));assert row[name+'_no_write_bit_exact'];p.close()
        out.append(row);print(row,flush=True)
    (ROOT/'verification_v02.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':verify()
