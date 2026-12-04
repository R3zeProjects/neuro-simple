"""SVYAZ v0.2 address-aware experiment. Explicit categorical address interface only.
Preserves ten banks, ACC, fast/long stores. No labels or expected values in forward.
Orthogonal address basis derived from inherited key projection; content still learned.
"""
from svyaz import *
class AddressCore(MergeCore):
    def address(self,x):
        # Observable categorical address; bounded +/-0.25 host residual preserves argmax.
        ids=x[:,:,:4].argmax(-1)
        return F.one_hot(ids,4).to(x.dtype) if self.compact_address else self.address_basis[ids]
    def initial_state(self,x):
        s=super().initial_state(x)
        return MergeState(s.h,s.m,s.fast,x.new_zeros(x.shape[0],4,32),s.started) if self.compact_address else s
    def validate(self,x,s):
        if not self.compact_address:return super().validate(x,s)
        if x.ndim!=3 or x.shape[-1]!=24 or min(x.shape[:2])<1:raise ValueError('input must be B,T,24')
        if not isinstance(s,MergeState) or s.h.shape!=(x.shape[0],512) or s.m.shape!=s.h.shape or s.fast.shape!=(x.shape[0],16,32) or s.long.shape!=(x.shape[0],4,32) or s.started.shape!=torch.Size([]):raise ValueError('compact state shape')
        if any(z.device!=x.device or z.dtype!=x.dtype for z in s[:4]) or s.started.dtype!=torch.bool or s.started.device!=x.device:raise ValueError('state dtype/device')
    def execute(self,x,state=None):return address_execute(self,x,state)[:4]
    def forward_with_reads(self,x,state=None):
        s=self.initial_state(x) if state is None else state;self.validate(x,s)
        if self.cp_chunk and torch.is_grad_enabled():raise NotImplementedError('checkpointed read head not yet implemented')
        return address_execute(self,x,s)
def address_from(c,read_route='query',strength=1.):
    c.__class__=AddressCore
    with torch.no_grad():
        a=c.key.weight[:,:4].detach().double();u,s,vh=torch.linalg.svd(a,full_matrices=False)
        assert float(s.min())>1e-8
        basis=(u@vh).T.to(c.w.dtype).contiguous()
    c.register_buffer('address_basis',basis)
    c.read_route=read_route;c.strength=float(strength);c.compact_address=False
    return c

def address_execute(self,x,state=None):
    flags=self.train_flags;state=self.initial_state(x) if state is None else state;h,m,mem,longmem,started=state;b,t,_=x.shape;w=self.w*self.mask
    if 'P' in flags:
        mods=[self.input,self.write,self.role,self.key,self.value,self.mem_gate];pw=torch.cat([self.input.weight*self.input_route]+[m.weight for m in mods[1:]]);pb=torch.cat([m.bias for m in mods]);u,gw,gr,key,val,gate=F.linear(x,pw,pb).split([m.out_features for m in mods],-1);key=F.normalize(key,dim=-1,eps=1e-6);val=val.tanh()
    else:u=F.linear(x,self.input.weight*self.input_route,self.input.bias);gw=self.write(x);gr=self.role(x);key=F.normalize(self.key(x),dim=-1,eps=1e-6);val=self.value(x).tanh();gate=self.mem_gate(x)
    gate=gate+5.*x[:,:,8:9]-5.*(1.-x[:,:,8:9]);aux=x.new_zeros(());h0,h1=self.hip;b0,b1=self.bg;c0,c1=self.cb
    prepared=[]
    for q,(a,end,i0,i1) in enumerate(self.ranges):
        c=x[:,:,i0:i1];cell=self.cells[q]
        if isinstance(cell,Transition):prepared.append(cell.prepare(c))
        else:prepared.append((cell.inp(c),cell.selector(c).softmax(-1),F.linear(c,cell.gate.weight[:,:c.shape[-1]],cell.gate.bias),cell.gate.weight[:,c.shape[-1]:]))
    address=self.address(x);rates_h,rates_m=self.rates();ev=[x[:,:,11:12],torch.maximum(x[:,:,21:22],x[:,:,22:23])];idle=[(~v.bool().any(0).squeeze(-1)).tolist() for v in ev];hs=[];reads=[]
    for j in range(t):
        drive=u[:,j]+F.linear(h,w)+.5*m;k=key[:,j];g=torch.sigmoid(gate[:,j]+self.bg_gate(h[:,b0:b1]))
        addr=address[:,j];fast=torch.bmm(k[:,None,:],mem).squeeze(1);slow=torch.bmm(addr[:,None,:],longmem).squeeze(1)
        marker=x[:,j,8:9].clamp(0,1);gl=marker*self.strength
        mem=self.fast_decay*mem+g[:,:,None]*k[:,:,None]*(val[:,j]-fast)[:,None,:]
        longmem=longmem+gl[:,:,None]*addr[:,:,None]*(val[:,j]-slow)[:,None,:]
        query=x[:,j,9:10].clamp(0,1)
        reads.append(slow*query)
        old=fast+(slow-fast)*query if self.read_route=='query' else slow
        # Fresh drive not used in an earlier nonlinear op; slice updates avoid padded temporaries.
        drive[:,h0:h1].add_(self.read(old));err=x[:,j]-self.prediction(h[:,c0:c1]);use=started.to(x.dtype) if j==0 else 1.;aux=aux+use*err.square().mean();drive[:,c0:c1].add_(use*self.correction(err))
        if 'F' in flags:hnew,mnew,gg=FusedState.apply(h,m,drive,gw[:,j],gr[:,j],self.write_h,self.write_m,self.role_h,self.role_m)
        else:
            z=.25*h+.75*torch.tanh(drive);gg=torch.sigmoid(gw[:,j]+self.write_h*h+self.write_m*m);r=torch.sigmoid(gr[:,j]+self.role_h*h+self.role_m*m);mnew=(1-gg)*m+gg*z;hnew=r*z+(1-r)*mnew
        parts=[];mp=[];last=0
        for q,(a,end,i0,i1) in enumerate(self.ranges):
            event=ev[q][:,j];prev=h[:,a:end];cell=self.cells[q]
            if idle[q][j]:hn=prev;mn=m[:,a:end]
            else:
                if isinstance(cell,Transition):initial,op=prepared[q];work=cell.step(prev,initial[:,j],op[:,j],x[:,j,22:23]>0)
                else:
                    inp,weights,gate0,gh=prepared[q];delta=(cell.up(cell.down(prev)).reshape(b,cell.experts,cell.d)*weights[:,j,:,None]).sum(1);candidate=torch.tanh(inp[:,j]+delta+drive[:,a:end]);g=torch.sigmoid(gate0[:,j]+F.linear(prev,gh));work=prev+g*(candidate-prev)
                memory=(1-gg[:,a:end])*m[:,a:end]+gg[:,a:end]*work;hn=prev+event*(work-prev);mn=m[:,a:end]+event*(memory-m[:,a:end])
            parts.extend((hnew[:,last:a],hn));mp.extend((mnew[:,last:a],mn));last=end
        hn=torch.cat((*parts,hnew[:,last:]),1);mn=torch.cat((*mp,mnew[:,last:]),1)
        if self.heterogeneous:
            h=torch.where(self.group==1,hn,h+rates_h*(hn-h));m=torch.where(self.group==1,mn,m+rates_m*(mn-m))
        else:h,m=hn,mn
        hs.append(h)
    hs=torch.stack(hs,1);logits=torch.cat((self.output(hs),*(head(hs[:,:,a:z]) for head,(a,z,_,_) in zip(self.heads,self.ranges))),-1)
    return hs,logits,MergeState(h,m,mem,longmem,torch.ones_like(started)),aux,torch.stack(reads,1)
