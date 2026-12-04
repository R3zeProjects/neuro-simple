"""Direct timing of compact warm BPCN vs large matched-control GRU. Different budgets explicitly."""
import json,time,statistics
from pathlib import Path
import transfer_lab as tl
from transfer_lab import torch,NativePlan,NativeISB,set_mode
@torch.no_grad()
def main():
 tl.init();rows=[];tests=tl.tests();base=json.loads(Path('transfer_results.json').read_text());small=json.loads(Path('compact/compact_results.json').read_text())
 for r in small:
  h,s=r['host'],r['seed'];rr=next(z for z in base if (z['host'],z['seed'],z['mode'])==(h,s,'gru'))
  # TransferModel.forward uses module constants for position width; set them before each call.
  tl.D=64;tl.L=2;b=tl.TransferModel(h,'cold',s);b.load_state_dict(torch.load('compact/'+r['checkpoint'],weights_only=True));b.eval();c=b.block.core;c.native_plan=NativePlan(c,5,1,16);c.__class__=NativeISB
  tl.D=128;tl.L=8;g=tl.TransferModel(h,'gru',s);g.load_state_dict(torch.load(rr['checkpoint'],weights_only=True));g.eval();out={'host':h,'seed':s,'timing':{}}
  def run(k,x):
   tl.D=64 if k=='compact' else 128
   return (b if k=='compact' else g)(x)
  for t,batch in ((24,1),(24,128),(96,1),(96,32),(96,128)):
   x=tests[str(t)][0][:batch].contiguous();times={k:[] for k in ('compact','gru')}
   for k in times:run(k,x)
   for i in range(5):
    for k in (('compact','gru') if i%2==0 else ('gru','compact')):
     q=time.process_time();run(k,x);times[k].append((time.process_time()-q)*1000)
   out['timing'][f'{t}_{batch}']={k:{'ms':statistics.median(v),'raw':v} for k,v in times.items()}
  c.native_plan.close();rows.append(out);Path('compact_compare.json').write_text(json.dumps(rows,indent=2));print('COMPACT_PAIR',h,s,out['timing']['96_1'],out['timing']['96_128'],flush=True)
if __name__=='__main__':main()
