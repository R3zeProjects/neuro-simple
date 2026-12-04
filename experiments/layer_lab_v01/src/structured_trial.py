"""Placement ablation with the inherited structured protocol and frozen compact core.
The host-only logits test actual use of hidden units. Direct heads are evaluated
separately as a legacy compatibility check, not used for host training.
"""
from layer_trial import ROOT,CKPT_DIR,RES_DIR,Layer,D,W,WIDTH,N,MODES,param_count
from operator_train import load_final
from address_core import AddressCore
from native_address import NativeAddress,AddressPlan
from brain import get_data,loss
from compute import intermediate
from optimize import stress_data
from experiment import make_case
import torch, json,time,statistics,argparse
from torch import nn
from torch.nn import functional as F
W=8
class StructuredBranch(nn.Module):
    def __init__(self,seed):
        super().__init__();old=load_final(seed,native=False,compact=True,fused=True);self.core=old.base.block.core
        self.assoc_head=old.assoc_head;self.sum_head=old.sum_head;self.rule_head=old.rule_head;self.read_mix=old.read_mix;self.fpn_mix=old.fpn_mix
        for p in self.parameters():p.requires_grad_(False)
        self.project=nn.Linear(D,24);nn.init.zeros_(self.project.weight);nn.init.zeros_(self.project.bias)
        self.read=nn.Linear(N,D,bias=False);self.mix=nn.Linear(2*D,1);nn.init.constant_(self.mix.bias,-1.)
        mask=torch.ones(24);mask[[8,9,11,12,18,19,20,21,22,23]]=0;self.register_buffer('event_mask',mask)
    def forward(self,z,x,state=None,disable_read=False):
        inp=x+.25*self.project(z).tanh()*self.event_mask
        h,p,s,a,r=self.core.forward_with_reads(inp,state)
        d=self.read(h);d=d*self.mix(torch.cat((z,d),-1)).sigmoid()
        if disable_read:d=torch.zeros_like(d)
        return d,s,(h,r)
    def legacy(self,logits,x,features):
        h,r=features;p=self.read_mix.sigmoid();m=logits[:,:,:4]+x[:,:,9:10]*(1-p)*(self.assoc_head(r)-logits[:,:,:4]);a=logits[:,:,4:11];b=logits[:,:,11:16];p=self.fpn_mix.sigmoid();a=a+x[:,:,12:13]*(1-p[0])*(self.sum_head(h[:,:,96:144])-a);b=b+x[:,:,23:24]*(1-p[1])*(self.rule_head(h[:,:,144:192])-b);return torch.cat((m,a,b),-1)
    def native(self):self.core.native_plan=AddressPlan(self.core,5,1,16);self.core.__class__=NativeAddress
    def reference(self):self.core.native_plan.close();del self.core.native_plan;self.core.__class__=AddressCore

class Model(nn.Module):
    def __init__(self,mode,seed):
        super().__init__();self.mode=mode;self.at={'inside_early':0,'inside_late':1}.get(mode,-1);torch.manual_seed(seed);self.emb=nn.Linear(24,D);self.pos=nn.Parameter(torch.randn(W,D)*.02);self.layers=nn.ModuleList([Layer(WIDTH),Layer(WIDTH)]);self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,16))
        if mode in ('external_matched','inside_early','inside_late'):
            i=1 if mode=='inside_late' else 0;L=self.layers[i];u=nn.Linear(D,WIDTH-N);v=nn.Linear(WIDTH-N,D)
            with torch.no_grad():u.weight.copy_(L.up.weight[:WIDTH-N]);u.bias.copy_(L.up.bias[:WIDTH-N]);v.weight.copy_(L.down.weight[:,:WIDTH-N]);v.bias.copy_(L.down.bias)
            L.up=u;L.down=v
        if mode!='local':
            self.branch=StructuredBranch(seed);torch.manual_seed(seed+503)
            self.branch.read.reset_parameters();self.branch.mix.reset_parameters();nn.init.constant_(self.branch.mix.bias,-1.)
    def forward(self,x,state=None,legacy=False,disable_read=False):
        b,t,_=x.shape;assert t%W==0;z=self.emb(x).reshape(b,t//W,W,D)+self.pos
        features=None
        for i,L in enumerate(self.layers):
            z=L.attend(z);a=L.ln2(z);y=L.ff(a)
            if i==self.at:
                r,state,features=self.branch(a.flatten(1,2),x,state,disable_read);y=y+r.reshape_as(y)
            z=z+y
        z=z.flatten(1,2)
        if self.mode.startswith('external'):
            r,state,features=self.branch(z,x,state,disable_read);z=z+r
        p=self.head(z)
        if legacy and features is not None:p=self.branch.legacy(p,x,features)
        return p,state

def init():torch.set_num_threads(1);torch.set_num_interop_threads(1)

def cases(seed):
    return {'24':get_data('triple',128,551000+seed,24),'96':get_data('triple',128,551100+seed,96),'96_16':stress_data(128,551200+seed,96,16),'384_64':stress_data(64,551300+seed,384,64),'1024_delay':make_case(64,551400+seed,1024),'1024_rewrite64':make_case(64,551500+seed,1024,64,256)}
@torch.no_grad()
def assess(m,data):
    out={};m.eval()
    for key,(x,y) in data.items():
        modes=('host','legacy','disabled') if m.mode!='local' else ('host',);out[key]={}
        for mode in modes:
            ps=[]
            for a in x.split(8):ps.append(m(a,legacy=mode=='legacy',disable_read=mode=='disabled')[0][:,-1])
            p=torch.cat(ps);ok=torch.stack([a.argmax(-1) for a in p.split((4,7,5),-1)],-1)==y
            out[key][mode]={'n':len(x),'correct':ok.sum(0).tolist(),'joint':int(ok.all(1).sum())}
    return out

def train(mode,seed,steps):
    init();m=Model(mode,seed);opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.001);g=torch.Generator().manual_seed(seed+2000);x,y=get_data('triple',2048,442001,24);s,r=intermediate(x,y);hist=[];t0=time.perf_counter();cpu=time.process_time()
    for i in range(steps):
        idx=torch.randint(len(x),(16,),generator=g);a,b=x[idx],y[idx];opt.zero_grad(set_to_none=True);p,_=m(a);sm=a[:,:,11]>0;rm=(a[:,:,21]+a[:,:,22])>0
        l=loss(p[:,-1],b,'triple')+.25*(F.cross_entropy(p[:,:,4:11][sm],s[idx][sm])+F.cross_entropy(p[:,:,11:][rm],r[idx][rm]));l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();hist.append(float(l.detach()))
        if (i+1)%50==0:print(mode,seed,i+1,statistics.mean(hist[-50:]),flush=True)
    out={'mode':mode,'seed':seed,'steps':steps,'params':param_count(m),'training_wall_s':time.perf_counter()-t0,'training_cpu_s':time.process_time()-cpu,'loss_history':hist};torch.save(m.state_dict(),CKPT_DIR/f'struct_{mode}_{seed}.pt')
    if mode!='local':
        with torch.no_grad():
            a=x[:2];q,_=m(a);m.branch.native();z,_=m(a);out['native_max_logit']=float((q-z).abs().max());out['state_bytes']=6656
    out['metrics']=assess(m,cases(seed));(RES_DIR/f'struct_{mode}_{seed}.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='loss_history'}),flush=True)
    if mode!='local':m.branch.reference()

def bench(seed):
    init();models={};verification={}
    for mode in MODES:
        m=Model(mode,seed);m.load_state_dict(torch.load(CKPT_DIR/f'struct_{mode}_{seed}.pt',weights_only=True));m.eval();models[mode]=m
        if mode!='local':
            with torch.no_grad():
                x,y=get_data('triple',2,778000+seed,96);a,sa=m(x,legacy=True);m.branch.native();b,sb=m(x,legacy=True);st=None;parts=[]
                for xx in x.split(W,1):p,st=m(xx,st,legacy=True);parts.append(p)
                verification[mode]={'native_error':float((a-b).abs().max()),'chunk_error':float((b-torch.cat(parts,1)).abs().max()),'chunk_state_error':max(float((u-v).abs().max()) for u,v in zip(sb[:4],st[:4]))}
    rows=[]
    with torch.no_grad():
        for t,b in ((24,1),(96,1),(384,1),(96,32),(96,128),(1024,1)):
            x,y=get_data('triple',b,561000+seed,t);times={m:[] for m in MODES}
            for m in models.values():m(x,legacy=True)
            for i in range(5):
                for name in (MODES if i%2==0 else MODES[::-1]):
                    st=time.perf_counter_ns();models[name](x,legacy=True);times[name].append((time.perf_counter_ns()-st)/1e6)
            row={'t':t,'b':b,'median_ms':{k:statistics.median(v) for k,v in times.items()},'raw_ms':times};rows.append(row);print('TIMING',seed,t,b,row['median_ms'],flush=True)
    (RES_DIR/f'struct_paired_{seed}.json').write_text(json.dumps({'seed':seed,'verify':verification,'timing':rows},indent=2));print('VERIFY',verification,flush=True)
    for m in models.values():
        if m.mode!='local':m.branch.reference()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=MODES);p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=150);p.add_argument('--bench',action='store_true');a=p.parse_args();bench(a.seed) if a.bench else train(a.mode,a.seed,a.steps)
