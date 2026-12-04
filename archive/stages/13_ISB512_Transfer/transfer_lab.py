"""Three causal hosts and matched GRU controls, bank-wise checkpoint expansion."""
import argparse, concurrent.futures as cf, json, time, statistics
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from isb import Adapter,SimpleState,HostLayer,FullISB
from training import set_mode
from brain import get_data,loss
from compute import intermediate,counts
from optimize import stress_data
from native512_backend import NativeISB,NativePlan
D=128; L=8; WIN=8
class ConvLayer(nn.Module):
    def __init__(self,d):
        super().__init__();self.norm=nn.LayerNorm(d);self.conv=nn.Conv1d(d,d,3);self.proj=nn.Linear(d,d);self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
    def forward(self,x,window):
        shape=x.shape;x=x.reshape(-1,window,shape[-1]);u=self.norm(x).transpose(1,2);x=x+self.proj(self.conv(F.pad(u,(2,0))).transpose(1,2));return (x+self.ff(x)).reshape(shape)
class MLPLayer(nn.Module):
    def __init__(self,d):
        super().__init__();self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))
    def forward(self,x,window):return x+self.ff(x)
@torch.no_grad()
def transplant(core,seed):
    src=FullISB(256,seed+300);sd=torch.load(f'weights_{seed}.pt',weights_only=True);src.load_state_dict({k.removeprefix('blocks.3.core.'):v for k,v in sd.items() if k.startswith('blocks.3.core.')})
    index=torch.cat([torch.where(core.group==g)[0][:int((src.group==g).sum())] if g!=1 else torch.cat([torch.arange(a,a+24) for a,_,_,_ in core.ranges]) for g in range(10)])
    assert len(index)==256 and len(index.unique())==256
    core.mask.copy_(core.protected);core.mask[index[:,None],index[None,:]]|=src.mask
    rng=torch.Generator().manual_seed(seed+920)
    for region,quota in zip((core.local,core.far),core.quotas(.2)):
        pool=torch.where((region&~core.mask).flatten())[0];remaining=quota-int((region&core.mask).sum());assert remaining>=0
        core.mask.flatten()[pool[torch.randperm(len(pool),generator=rng)[:remaining]]]=True
    core.w.mul_(core.mask);core.w[index]=0;core.w[index[:,None],index[None,:]]=src.w
    for name in ('input','write','role'):
        a,b=getattr(core,name),getattr(src,name);a.weight[index]=b.weight;a.bias[index]=b.bias
    for name in ('write_h','write_m','role_h','role_m'):getattr(core,name)[index]=getattr(src,name)
    core.output.weight.zero_();core.output.weight[:,index]=src.output.weight;core.output.bias.copy_(src.output.bias)
    for a,b in zip(core.heads,src.heads):a.weight.zero_();a.weight[:,:24]=b.weight;a.bias.copy_(b.bias)
    for name in ('key','value'):
        a,b=getattr(core,name),getattr(src,name);a.weight.mul_(.02);a.bias.mul_(.02);a.weight[:b.out_features]=b.weight;a.bias[:b.out_features]=b.bias
    core.read.weight[:24].zero_();core.read.weight[:24,:16]=src.read.weight
    core.mem_gate.load_state_dict(src.mem_gate.state_dict());core.bg_gate.weight.zero_();core.bg_gate.weight[:,:16]=src.bg_gate.weight
    core.prediction.weight.zero_();core.prediction.weight[:,:32]=src.prediction.weight;core.prediction.bias.copy_(src.prediction.bias);core.correction.weight[:32]=src.correction.weight
    a,b=core.cells[0],src.cells[0];a.inp.weight[:24]=b.inp.weight;a.inp.bias[:24]=b.inp.bias;a.selector.load_state_dict(b.selector.state_dict());a.down.weight.zero_();a.down.weight[:,:24]=b.down.weight;a.up.weight.view(4,48,12)[:,:24]=b.up.weight.view(4,24,12);a.gate.weight[:24].zero_();a.gate.weight[:24,:27]=b.gate.weight;a.gate.bias[:24]=b.gate.bias
    a,b=core.cells[1],src.cells[1];a.start.weight[:24]=b.start.weight;a.start.bias[:24]=b.start.bias;a.ops[:,:24].zero_();a.ops[:,:24,:24]=b.ops;a.bias[:,:24]=b.bias
    core.check(.2)
    return {'preserved_old_edges':int(src.mask.sum()),'total_edges':int(core.mask.sum()),'old_neurons':len(index),'new_neurons':core.n-len(index)}
class TransferModel(nn.Module):
    def __init__(self,host,mode,seed):
        super().__init__();self.host=host;self.mode=mode;self.embed=nn.Linear(24,D);self.layers=nn.ModuleList({'transformer':HostLayer,'conv':ConvLayer,'mlp':MLPLayer}[host](D) for _ in range(L));self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,16));self.transfer=None
        rng=torch.random.get_rng_state();candidate=Adapter(D,512,seed+300);target=sum(p.numel() for p in candidate.parameters());torch.random.set_rng_state(rng)
        if mode in ('warm','cold'):
            self.block=candidate
            if mode=='warm':self.transfer=transplant(self.block.core,seed)
            set_mode(self.block.core,'BE_train')
        else:
            width=min(range(1,700),key=lambda w:abs(3*w*(D+24+w+2)+w*D+D-target));self.block=SimpleState(D,'gru',width)
    def forward(self,x,state=None,offset=0):
        pos=torch.arange(offset,offset+x.shape[1],device=x.device,dtype=x.dtype)[:,None];freq=torch.exp(-torch.arange(0,D,2,device=x.device,dtype=x.dtype)*(9.21034/D));pe=torch.stack((torch.sin(pos*freq),torch.cos(pos*freq)),-1).flatten(-2)
        h=self.embed(x)+.1*pe
        for layer in self.layers:h=layer(h,WIN)
        h,s,a=self.block(h,x,state);return self.head(h),s,a/max(1,x.shape[1]-1)
    def size(self):
        p=sum(v.numel() for v in self.parameters());b=sum(v.numel() for v in self.block.parameters());is_bp=self.mode!='gru';active=p+(counts(self.block.core)[1]-counts(self.block.core)[0] if is_bp else 0)
        return {'params':p,'host_params':p-b,'block_params':b,'active_est':active,'state_bytes':6144 if is_bp else self.block.width*4,'gru_width':0 if is_bp else self.block.width}
def init():torch.set_num_threads(1);torch.set_num_interop_threads(1)
def tests():return {'24':get_data('triple',256,51024,24),'96':get_data('triple',256,51096,96),'96_16':stress_data(256,95096,96,16),'384_64':stress_data(64,95384,384,64)}
@torch.no_grad()
def evaluate(m,x,y):
    p=torch.cat([m(z)[0][:,-1] for z in x.split(32)]);ok=torch.stack([a.argmax(-1)==y[:,i] for i,a in enumerate(p.split((4,7,5),-1))],1);return dict(zip(('memory','sum','rules','joint'),[float(v) for v in (*ok.float().mean(0),ok.all(1).float().mean())]))
def train(spec):
    host,mode,seed,epochs=spec;torch.manual_seed(seed);m=TransferModel(host,mode,seed);opt=torch.optim.Adam(m.parameters(),lr=.002);rng=torch.Generator().manual_seed(seed+999);history=[];x,y=get_data('triple',1024,71001,24);s,r=intermediate(x,y);tt=tests();start=time.process_time();wall=time.perf_counter()
    for ep in range(epochs):
        m.train();total=0.
        for idx in torch.randperm(len(x),generator=rng).split(64):
            opt.zero_grad(set_to_none=True);xx=x[idx];p,_,aux=m(xx);sm=xx[:,:,11]>0;rm=(xx[:,:,21]+xx[:,:,22])>0
            l=loss(p[:,-1],y[idx],'triple')+.25*(F.cross_entropy(p[:,:,4:11][sm],s[idx][sm])+F.cross_entropy(p[:,:,11:][rm],r[idx][rm]))+.05*aux
            assert torch.isfinite(l);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            if mode!='gru':m.block.core.project()
            total+=float(l.detach())*len(idx)
        history.append(total/len(x));print('epoch',host,mode,seed,ep+1,round(history[-1],4),flush=True)
    sec=time.process_time()-start;elapsed=time.perf_counter()-wall;m.eval();metrics={k:evaluate(m,*v) for k,v in tt.items()};path=f'{host}_{mode}_{seed}.pt';torch.save(m.state_dict(),path)
    return {'host':host,'mode':mode,'seed':seed,'epochs':epochs,'train_cpu_s':sec,'train_wall_s':elapsed,'history':history,'metrics':metrics,'checkpoint':path,'transfer':m.transfer,**m.size()}
@torch.no_grad()
def bench(row):
    host,mode,seed=row['host'],row['mode'],row['seed'];torch.manual_seed(seed);m=TransferModel(host,mode,seed);m.load_state_dict(torch.load(row['checkpoint'],weights_only=True));m.eval();tt=tests();out={'host':host,'mode':mode,'seed':seed,'timing':{},'verification':{}}
    c=None if mode=='gru' else m.block.core
    if c is not None:
        plans={'exact':NativePlan(c,5,1,0),'poly':NativePlan(c,5,1,16)}
        out['native_plan_bytes']=plans['poly'].plan_bytes;out['torch_plan_bytes']=sum(z.numel()*4 for z in (plans['poly'].input_weight,plans['poly'].gh))
    def switch(k):
        if c is None:return
        if k=='BE':set_mode(c,'BE_train')
        else:c.__class__=NativeISB;c.native_plan=plans[k]
    keys=['GRU'] if c is None else ['BE','exact','poly']
    if c is not None:
        for key,(x,y) in tt.items():
            switch('BE');ref=torch.cat([m(z)[0] for z in x.split(32)])
            for k in ('exact','poly'):
                switch(k);q=torch.cat([m(z)[0] for z in x.split(32)]);assert torch.isfinite(q).all();a=torch.stack([z.argmax(-1) for z in ref[:,-1].split((4,7,5),-1)],1);b=torch.stack([z.argmax(-1) for z in q[:,-1].split((4,7,5),-1)],1)
                out['verification'][f'{key}_{k}']={'max_logit':float((q-ref).abs().max()),'disagree':float((a!=b).float().mean()),'joint':float((b==y).all(1).float().mean())}
        switch('poly');x=tt['96'][0][:2];p,s,_=m(x);parts=[];st=None
        for j in range(0,96,8):q,st,_=m(x[:,j:j+8],st,j);parts.append(q)
        out['chunk_max']=float((p-torch.cat(parts,1)).abs().max());out['state_max']=max(float((a-b).abs().max()) for a,b in zip(s[:3],st[:3]))
    for t in (24,96):
        for b in (1,32,128):
            x=tt[str(t)][0][:b].contiguous();times={k:[] for k in keys};cpu={k:[] for k in keys}
            for k in keys:switch(k);m(x)
            for i in range(5):
                for k in keys[i%len(keys):]+keys[:i%len(keys)]:
                    switch(k);t0=time.perf_counter();c0=time.process_time();m(x);cpu[k].append((time.process_time()-c0)*1000);times[k].append((time.perf_counter()-t0)*1000)
            out['timing'][f'{t}_{b}']={k:{'cpu_ms':statistics.median(cpu[k]),'wall_ms':statistics.median(times[k]),'raw_cpu':cpu[k],'raw_wall':times[k]} for k in keys}
    if c is not None:
        for p in plans.values():p.close()
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['train','bench'],default='train');p.add_argument('--epochs',type=int,default=4);p.add_argument('--workers',type=int,default=4);p.add_argument('--seeds',type=int,nargs='+',default=[11,22]);p.add_argument('--cold',action='store_true');a=p.parse_args()
    if a.phase=='train':
        specs=[(h,m,s,a.epochs) for s in a.seeds for h in ('transformer','conv','mlp') for m in ('warm','gru')];specs+=([(h,'cold',a.seeds[0],a.epochs) for h in ('transformer','conv','mlp')] if a.cold else []);rows=[]
        with cf.ProcessPoolExecutor(max_workers=a.workers,initializer=init) as ex:
            for f in cf.as_completed([ex.submit(train,s) for s in specs]):
                z=f.result();rows.append(z);Path('transfer_results.json').write_text(json.dumps(rows,indent=2));print('DONE',len(rows),len(specs),z['host'],z['mode'],z['seed'],z['train_cpu_s'],z['metrics'],flush=True)
    else:
        init();rows=[]
        for r in json.loads(Path('transfer_results.json').read_text()):
            z=bench(r);rows.append(z);Path('transfer_bench.json').write_text(json.dumps(rows,indent=2));print('BENCH',z['host'],z['mode'],z['seed'],z['timing']['96_1'],flush=True)
if __name__=='__main__':main()
