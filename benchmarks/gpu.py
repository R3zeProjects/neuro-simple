"""Run on a GPU host with a local OpenAI-compatible chat-completions server.
Measures actual API tokens, literal fact quality, client wall time, sampled board
VRAM/utilization/power. No invented measurements. Not a kernel profiler.
"""
import argparse
import json
import random
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path


class BoardSampler:
    def __init__(self, gpu, interval):
        self.gpu, self.interval = gpu, interval
        self.samples, self.errors = [], []
        self.stop_event = threading.Event()
        self.thread = None

    def read(self):
        command = ['nvidia-smi','-i',str(self.gpu),
                   '--query-gpu=memory.used,memory.total,utilization.gpu,power.draw',
                   '--format=csv,noheader,nounits']
        row = subprocess.check_output(command, text=True, timeout=5).strip().split(',')
        if len(row) != 4:
            raise RuntimeError('Expected exactly one GPU row')
        values=[]
        for item in row:
            try: values.append(float(item.strip()))
            except ValueError: values.append(None)
        return {'time_s':time.monotonic(), 'used_mib':values[0], 'total_mib':values[1],
                'util_pct':values[2], 'power_w':values[3]}

    def start(self):
        self.samples.append(self.read())
        def loop():
            while not self.stop_event.wait(self.interval):
                try:self.samples.append(self.read())
                except Exception as exc:self.errors.append(str(exc));return
        self.thread = threading.Thread(target=loop,daemon=True);self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        if self.thread:self.thread.join()
        try:self.samples.append(self.read())
        except Exception as exc:self.errors.append(str(exc))
        return self

    def summary(self):
        rows=self.samples
        memory=[r['used_mib'] for r in rows if r['used_mib'] is not None]
        active=[(a,b) for a,b in zip(rows,rows[1:]) if a['util_pct'] is not None and b['util_pct'] is not None]
        energy=[(a,b) for a,b in zip(rows,rows[1:]) if a['power_w'] is not None and b['power_w'] is not None]
        return {'board_sample_count':len(rows), 'board_vram_initial_mib':memory[0] if memory else None,
                'board_vram_sampled_peak_mib':max(memory) if memory else None,
                'board_utilization_integral_estimate_s':sum((b['time_s']-a['time_s'])*(a['util_pct']+b['util_pct'])/200 for a,b in active) if active else None,
                'board_energy_estimate_j':sum((b['time_s']-a['time_s'])*(a['power_w']+b['power_w'])/2 for a,b in energy) if energy else None,
                'sampler_errors':self.errors, 'samples':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',default='http://127.0.0.1:8080/v1/chat/completions')
    p.add_argument('--model',required=True)
    p.add_argument('--label',default='server-config-A',help='Record server version, context, KV type, offload settings separately.')
    p.add_argument('--ctx',type=int,default=4096)
    p.add_argument('--gpu',default='0')
    p.add_argument('--interval',type=float,default=.1)
    p.add_argument('--n',type=int,default=30)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--no-gpu',action='store_true',help='API correctness only; never reports GPU metrics.')
    p.add_argument('--out',type=Path,default=Path('gpu_ab.json'))
    args=p.parse_args()
    if args.n<1 or args.repeats<1 or args.interval<=0 or args.ctx<512:p.error('invalid benchmark configuration')
    if not args.no_gpu and shutil.which('nvidia-smi') is None:p.error('nvidia-smi unavailable; GPU/VRAM not measured. Use --no-gpu only for API checks.')
    from nexus_simple import NexusMemory
    cases=[(f'Unit-{i:04d}',f'V-{i:06d}') for i in range(args.n)]
    # Separate DB per fact so no unrelated newer evidence suppresses exact_fact mode.
    # This measures the explicit-key workload, not a representative chat distribution.
    runs=[]
    with tempfile.TemporaryDirectory() as temp:
        memories={}
        try:
            for mode in ('llm','literal'):
                for entity,value in cases:
                    m=NexusMemory(save_dir=Path(temp)/mode/entity,embed_provider='hash_offline',use_bpcn=False,
                                  llm_url=args.url,llm_model=args.model,llm_ctx_tokens=args.ctx,llm_max_tokens=32,
                                  literal_fact_reply=mode=='literal')
                    memories[(mode,entity)]=m
                    if m.ingest(f'remember {entity}|access code|{value}')!='written':raise RuntimeError('fixture write failed')
            # Warm the already running server; no claim of cold-start measurement.
            e,_=cases[0];memories[('llm',e)].ask(f'lookup {e}|access code')
            for rep in range(args.repeats):
                modes=['llm','literal'];random.Random(42+rep).shuffle(modes)
                for mode in modes:
                    sampler=None if args.no_gpu else BoardSampler(args.gpu,args.interval).start()
                    t0=time.perf_counter();cpu0=time.process_time();rows=[]
                    try:
                        for entity,value in cases:
                            t=time.perf_counter();result=memories[(mode,entity)].ask(f'lookup {entity}|access code')
                            rows.append({'entity':entity,'expected':value,'answer':result['answer'],
                                         'literal_exact':result['answer'].strip()==value,
                                         'contains_value':value in result['answer'],'prompt_tokens':result['prompt_tokens'],
                                         'completion_tokens':result['completion_tokens'],'mode':result['mode'],
                                         'wall_ms':(time.perf_counter()-t)*1000})
                    finally:
                        if sampler:sampler.stop()
                    times=sorted(r['wall_ms'] for r in rows)
                    runs.append({'rep':rep,'mode':mode,'n':len(rows),'exact':sum(r['literal_exact'] for r in rows),
                                 'contains':sum(r['contains_value'] for r in rows),'prompt_tokens':sum(r['prompt_tokens'] for r in rows),
                                 'completion_tokens':sum(r['completion_tokens'] for r in rows),'median_ms':statistics.median(times),
                                 'p95_ms':times[min(len(times)-1,int(.95*len(times)))], 'wall_s':time.perf_counter()-t0,
                                 'client_cpu_s':time.process_time()-cpu0, 'gpu':sampler.summary() if sampler else None,'rows':rows})
        finally:
            for m in memories.values():m.close()
    report={'label':args.label,'model':args.model,'url':args.url,'ctx_client_budget':args.ctx,
            'note':'Board-level sampling, not process VRAM or kernel timings. Server context/cache configuration must be independently set. Short requests can fall between samples; resident weights remain loaded. Client CPU excludes server. Literal exact and contains are different metrics.', 'runs':runs}
    args.out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    for r in runs:print({k:v for k,v in r.items() if k not in ('rows','gpu')},'board_peak_mib',r['gpu']['board_vram_sampled_peak_mib'] if r['gpu'] else 'NOT MEASURED')
    if any(r['exact']!=r['n'] for r in runs if r['mode']=='literal'):raise SystemExit('literal path failed expected-value gate')

if __name__=='__main__':main()
