"""Placement ablation for the unmodified SVYAZ v0.4 continuous core.
Local causal chunks, frozen inherited weights, same training data/steps.
"""
import os,sys,json,time,statistics,argparse,hashlib,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CKPT_DIR=ROOT/'checkpoints'; RES_DIR=ROOT/'results'
sys.path.insert(0,str(ROOT.parents[1]/'core'/'svyaz_v04'))
import torch
from torch import nn
from torch.nn import functional as F
from svyaz4.legacy import load_continuous
from native_merge import MergePlan,NativeMerge
from svyaz import MergeCore
D=64; W=16; WIDTH=1024; N=512
MODES=('local','external','external_matched','inside_early','inside_late')
CORPUS=Path(os.environ.get('CORPUS_DIR','/opt/pyvenv/lib/python3.13/site-packages/gensim/test/test_data'))

def bytes_tensor(p):return torch.tensor(list(p.read_bytes()),dtype=torch.long)
class Layer(nn.Module):
    def __init__(self,width):
        super().__init__();self.ln1=nn.LayerNorm(D);self.ln2=nn.LayerNorm(D);self.qkv=nn.Linear(D,3*D);self.out=nn.Linear(D,D);self.up=nn.Linear(D,width);self.down=nn.Linear(width,D)
    def attend(self,x):
        b,c,w,d=x.shape;z=self.qkv(self.ln1(x)).reshape(b*c,w,3,4,d//4).permute(2,0,3,1,4);q,k,v=z.unbind(0);a=F.scaled_dot_product_attention(q,k,v,is_causal=True);return x+self.out(a.transpose(1,2).reshape(b,c,w,d))
    def ff(self,z):return self.down(F.gelu(self.up(z)))

class Branch(nn.Module):
    def __init__(self,seed):
        super().__init__();self.core=load_continuous(seed,native=False)
        for p in self.core.parameters():p.requires_grad_(False)
        # Same continuous interface as v0.4 ContextAdapter: no authorized external writes.
        self.project=nn.Linear(2*D,24);self.read=nn.Linear(N,D,bias=False);self.mix=nn.Linear(2*D,1);nn.init.constant_(self.mix.bias,-2.)
        mask=torch.ones(24);mask[[8,9,11,12,18,19,20,21,22,23]]=0;self.register_buffer('event_mask',mask)
    def forward(self,x,state=None,reset=False):
        p=x.mean(2);u=self.project(torch.cat((p,torch.zeros_like(p)),-1)).tanh()*self.event_mask
        hs,_,s,_=self.core(u,state)
        init=x.new_zeros(x.shape[0],N) if state is None else state.h
        prev=torch.cat((init[:,None,:],hs[:,:-1]),1)
        if reset:prev=torch.zeros_like(prev)
        r=self.read(prev)[:,:,None,:].expand_as(x);return r*self.mix(torch.cat((x,r),-1)).sigmoid(),s
    def native(self):
        self.core.native_plan=MergePlan(self.core,5,1,16);self.core.__class__=NativeMerge
    def reference(self):
        self.core.native_plan.close();del self.core.native_plan;self.core.__class__=MergeCore

class Model(nn.Module):
    def __init__(self,mode,seed):
        super().__init__();self.mode=mode;self.at={'inside_early':0,'inside_late':1}.get(mode,-1)
        torch.manual_seed(seed);self.emb=nn.Embedding(256,D);self.pos=nn.Parameter(torch.randn(W,D)*.02)
        self.layers=nn.ModuleList([Layer(WIDTH),Layer(WIDTH)]);self.norm=nn.LayerNorm(D);self.head=nn.Linear(D,256);self.recall=nn.Linear(D,8)
        # Identical shared initial weights; retain the first half of original FFN coefficients.
        if mode in ('external_matched','inside_early','inside_late'):
            i=1 if mode=='inside_late' else 0;L=self.layers[i];u=nn.Linear(D,WIDTH-N);v=nn.Linear(WIDTH-N,D)
            with torch.no_grad():u.weight.copy_(L.up.weight[:WIDTH-N]);u.bias.copy_(L.up.bias[:WIDTH-N]);v.weight.copy_(L.down.weight[:,:WIDTH-N]);v.bias.copy_(L.down.bias)
            L.up=u;L.down=v
        if mode!='local':
            torch.manual_seed(seed+500);self.branch=Branch(seed)
            torch.manual_seed(seed+501)
            # load_continuous sets torch seed internally; initialize identical new read adapters.
            for m in (self.branch.project,self.branch.read,self.branch.mix):m.reset_parameters()
            nn.init.constant_(self.branch.mix.bias,-2.)
    def forward(self,tokens,state=None,reset=False,only_recall=False):
        b,t=tokens.shape;assert t%W==0;x=self.emb(tokens).reshape(b,t//W,W,D)+self.pos
        for i,L in enumerate(self.layers):
            x=L.attend(x);z=L.ln2(x);y=L.ff(z)
            if self.at==i:
                # 512 recurrent hidden units replace 512 GELU units, with the original
                # read projection as their gated output matrix; no extra FFN path.
                r,state=self.branch(z,state,reset);y=y+r
            x=x+y
        if self.mode.startswith('external'):
            r,state=self.branch(x,state,reset);x=x+r
        h=self.norm(x.flatten(1,2));return None if only_recall else self.head(h),self.recall(h[:,-1]),state

def corpus_batch(c,n,t,g):
    starts=torch.randint(len(c)-t-1,(n,),generator=g);z=c[starts[:,None]+torch.arange(t+1)];return z[:,:-1],z[:,1:]

def recall_batch(c,n,t,g):
    # One unknown 8-class code, 16-byte first chunk; final query never contains its value.
    x,_=corpus_batch(c,n,t,g);x=x.clone();y=torch.randint(8,(n,),generator=g)
    prefix=torch.tensor(list(b'Code = A.       '));assert len(prefix)==W
    x[:,:W]=prefix;x[:,7]=65+y
    q=torch.tensor(list(b'\nWhat is code?  '));assert len(q)==W
    x[:,-W:]=q
    return x,y

def param_count(m):return sum(p.numel() for p in m.parameters()),sum(p.numel() for p in m.parameters() if p.requires_grad)
@torch.no_grad()
def eval_all(m,test,seed,quick=False):
    m.eval();out={};g=torch.Generator().manual_seed(92001+seed)
    for t in (64,128,512,1024):
        # Fixed identical held-out byte ranges per model; overlap not independent.
        n=32 if t<=128 else 16;xx,yy=corpus_batch(test,n,t,g);ll=[]
        for a,b in zip(xx.split(4),yy.split(4)):
            logits,_,_=m(a);ll.append(float(F.cross_entropy(logits.reshape(-1,256),b.flatten(),reduction='sum')))
        ppl=__import__('math').exp(sum(ll)/(n*t))
        nrec=128 if t<=128 else 64;x,y=recall_batch(test,nrec,t,g);ok=0;okreset=0
        for a,b in zip(x.split(8),y.split(8)):
            _,r,_=m(a,only_recall=True);ok+=int((r.argmax(-1)==b).sum())
            if m.mode!='local':
                _,r,_=m(a,reset=True,only_recall=True);okreset+=int((r.argmax(-1)==b).sum())
        out[str(t)]={'ppl':ppl,'bytes':n*t,'recall_correct':ok,'recall_n':nrec,'reset_correct':okreset if m.mode!='local' else None}
    return out

def train(mode,seed,steps):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    train=bytes_tensor(CORPUS/'lee_background.cor');test=bytes_tensor(CORPUS/'lee.cor')
    m=Model(mode,seed);opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.001);g=torch.Generator().manual_seed(40911+seed);hist=[];t0=time.perf_counter();cpu=time.process_time()
    for i in range(steps):
        m.train();t=64 if i%2==0 else 128;xx,yy=corpus_batch(train,8,t,g);rx,ry=recall_batch(train,8,t,g)
        opt.zero_grad(set_to_none=True);l,r,_=m(torch.cat((xx,rx)));loss=F.cross_entropy(l[:8].reshape(-1,256),yy.flatten())+F.cross_entropy(r[8:],ry);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        hist.append(float(loss.detach()));
        if (i+1)%50==0:print(mode,seed,i+1,statistics.mean(hist[-50:]),flush=True)
    wall=time.perf_counter()-t0;cpu=time.process_time()-cpu
    out={'mode':mode,'seed':seed,'steps':steps,'params':param_count(m),'training_wall_s':wall,'training_cpu_s':cpu,'loss_history':hist,'train_bytes':len(train),'test_bytes':len(test)}
    torch.save(m.state_dict(),CKPT_DIR/f'{mode}_{seed}.pt')
    # Save training metadata immediately, then actual native inference evaluation.
    if mode!='local':m.branch.native()
    with torch.no_grad():out['metrics']=eval_all(m,test,seed)
    (RES_DIR/f'{mode}_{seed}.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='loss_history'}),flush=True)
    if mode!='local':m.branch.reference()

def verify_and_bench(seed):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);test=bytes_tensor(CORPUS/'lee.cor');g=torch.Generator().manual_seed(9921+seed)
    models={};verify={}
    for mode in MODES:
        m=Model(mode,seed);m.load_state_dict(torch.load(CKPT_DIR/f'{mode}_{seed}.pt',weights_only=True));m.eval();models[mode]=m
        x,_=corpus_batch(test,2,128,g)
        with torch.no_grad():
            a,r,s=m(x);z=x.clone();z[:,80:]=torch.randint(256,z[:,80:].shape,generator=g);b,_,_=m(z)
            v={'causal_prefix_error':float((a[:,:80]-b[:,:80]).abs().max())}
            if mode!='local':
                m.branch.native();b,rr,ss=m(x);v.update(native_logits_max=float((a-b).abs().max()),native_recall_max=float((r-rr).abs().max()),native_state_max=max(float((u-v).abs().max()) for u,v in zip(s[:4],ss[:4])),state_bytes=sum(u[0].numel()*u.element_size() for u in ss[:4]),plan_bytes=m.branch.core.native_plan.plan_bytes)
                pieces=[];st=None
                for xx in x.split(16,1):p,_,st=m(xx,st);pieces.append(p)
                v['stream_logits_max']=float((b-torch.cat(pieces,1)).abs().max());v['stream_state_max']=max(float((u-v).abs().max()) for u,v in zip(ss[:4],st[:4]))
            verify[mode]=v
    rows=[]
    with torch.no_grad():
        for t,b in ((64,1),(128,1),(512,1),(1024,1),(128,16),(512,8)):
            x,_=corpus_batch(test,b,t,g);times={m:[] for m in MODES}
            for m in models.values():m(x)
            for i in range(7):
                for name in (MODES if i%2==0 else MODES[::-1]):
                    st=time.perf_counter_ns();models[name](x);times[name].append((time.perf_counter_ns()-st)/1e6)
            row={'t':t,'b':b,'median_ms':{k:statistics.median(v) for k,v in times.items()},'raw_ms':times};rows.append(row);print('TIMING',seed,t,b,row['median_ms'],flush=True)
    out={'seed':seed,'verify':verify,'timing':rows};(RES_DIR/f'paired_{seed}.json').write_text(json.dumps(out,indent=2));print('VERIFY',verify,flush=True)
    for m in models.values():
        if m.mode!='local':m.branch.reference()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=MODES);p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=200);p.add_argument('--bench',action='store_true');a=p.parse_args();verify_and_bench(a.seed) if a.bench else train(a.mode,a.seed,a.steps)
