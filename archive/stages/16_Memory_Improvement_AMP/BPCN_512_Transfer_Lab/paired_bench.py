"""Direct, interleaved timing of matched models after training; one thread per worker."""
import concurrent.futures as cf, json, statistics, time
from pathlib import Path
from transfer_lab import *
@torch.no_grad()
def pair(spec):
    host,seed,rows=spec;models={};plans={};cores={};out={'host':host,'seed':seed,'timing':{},'verification':{},'model_size':{}}
    for r in rows:
        mode=r['mode'];torch.manual_seed(seed);m=TransferModel(host,mode,seed);m.load_state_dict(torch.load(r['checkpoint'],weights_only=True));m.eval();models[mode]=m;out['model_size'][mode]=m.size()
        if mode!='gru':
            c=m.block.core;cores[mode]=c;plans[mode]={'exact':NativePlan(c,5,1,0),'poly':NativePlan(c,5,1,16)}
            out['model_size'][mode].update(native_plan_bytes=plans[mode]['poly'].plan_bytes,torch_plan_bytes=sum(z.numel()*4 for z in (plans[mode]['poly'].input_weight,plans[mode]['poly'].gh)))
    def run(key,x,state=None,offset=0):
        if key=='gru':return models[key](x,state,offset)
        mode,kind=key.split('_');c=cores[mode]
        if kind=='BE':set_mode(c,'BE_train')
        else:c.__class__=NativeISB;c.native_plan=plans[mode][kind]
        return models[mode](x,state,offset)
    tt=tests()
    for mode,c in cores.items():
        out['verification'][mode]={}
        for case,(x,y) in tt.items():
            p=torch.cat([run(mode+'_BE',z)[0] for z in x.split(32)])
            a=torch.stack([z.argmax(-1) for z in p[:,-1].split((4,7,5),-1)],1)
            for k in ('exact','poly'):
                q=torch.cat([run(mode+'_'+k,z)[0] for z in x.split(32)]);assert torch.isfinite(q).all();b=torch.stack([z.argmax(-1) for z in q[:,-1].split((4,7,5),-1)],1)
                out['verification'][mode][f'{case}_{k}']={'max_logit':float((q-p).abs().max()),'disagree':float((a!=b).float().mean()),'joint':float((b==y).all(1).float().mean()),'n':len(x)}
        x=tt['96'][0][:2];p,s,_=run(mode+'_poly',x);parts=[];st=None
        for j in range(0,96,8):q,st,_=run(mode+'_poly',x[:,j:j+8],st,j);parts.append(q)
        out['verification'][mode]['chunk_max']=float((p-torch.cat(parts,1)).abs().max());out['verification'][mode]['state_max']=max(float((a-b).abs().max()) for a,b in zip(s[:3],st[:3]))
    # Full pass on paired models, warm candidate and GRU. Cold quality checked but not included in timing.
    keys=['gru','warm_BE','warm_exact','warm_poly']
    for t,b in ((24,1),(24,128),(96,1),(96,32),(96,128)):
        x=tt[str(t)][0][:b].contiguous();times={k:[] for k in keys};cpu={k:[] for k in keys}
        for k in keys:run(k,x)
        for i in range(5):
            for k in keys[i%len(keys):]+keys[:i%len(keys)]:
                t0=time.perf_counter();c0=time.process_time();run(k,x);cpu[k].append((time.process_time()-c0)*1000);times[k].append((time.perf_counter()-t0)*1000)
        out['timing'][f'{t}_{b}']={k:{'cpu_ms':statistics.median(cpu[k]),'wall_ms':statistics.median(times[k]),'raw_cpu':cpu[k],'raw_wall':times[k]} for k in keys}
    for p in plans.values():
        for v in p.values():v.close()
    return out

def main():
    rows=json.loads(Path('transfer_results.json').read_text());specs=[]
    for seed in sorted(set(r['seed'] for r in rows)):
        for host in ('transformer','conv','mlp'):
            rr=[r for r in rows if r['host']==host and r['seed']==seed]
            if {'warm','gru'}.issubset({r['mode'] for r in rr}):specs.append((host,seed,rr))
    out=[]
    with cf.ProcessPoolExecutor(max_workers=2,initializer=init) as ex:
        for f in cf.as_completed([ex.submit(pair,s) for s in specs]):
            z=f.result();out.append(z);Path('paired_results.json').write_text(json.dumps(out,indent=2));print('PAIR',z['host'],z['seed'],[(k,v['cpu_ms']) for k,v in z['timing']['96_1'].items()],[(k,v['cpu_ms']) for k,v in z['timing']['96_128'].items()],flush=True)
if __name__=='__main__':main()
