import os,sys,json,time,re,statistics,hashlib,random
from pathlib import Path
R=Path(os.environ.get('SVYAZ_ROOT','/mnt/data/BPCN_SVYAZ_v03')); H=Path(__file__).parent;sys.path.insert(0,str(R))
import torch
import text_router as tr
from text_router_v2 import TextFactSession,strict,matches,SUPPORTED
from fact_memory import FactStore,OK,MISS
torch.set_num_threads(1);torch.set_num_interop_threads(1)
raw=Path(os.environ.get('LEE_CORPUS','/opt/pyvenv/lib/python3.13/site-packages/gensim/test/test_data/lee.cor')).read_bytes();articles=raw.decode('latin1').splitlines()
# Manual annotations of historic news, not current claims. Labels used only for scoring and oracle API.
REAL={1:[('AMP','buyback plan','400 million dollars','How much was the share buyback plan worth?'),('AMP','fresh capital','750 million dollars','How much new capital would AMP raise?'),('AMP','chief executive','Paul Batchelor','Who was AMP’s chief executive?'),('AMP','half year profit','303 million dollars','What was AMP’s half-year profit?')],14:[('Victorian Independent Education Union','general secretary','Tony Keenan','Who was the union’s general secretary?')],19:[('environment summit','continent','Africa','On which continent was the summit held?'),('Sandton','city','Johannesburg','In which city is Sandton located?')],21:[('Federal Employment Services','minister','Mal Brough','Who was the employment services minister?'),('work for the dole','start date','July 1','When were the changes due to start?')],48:[('Commonwealth Bank','planned job cuts','1000','How many jobs did the bank plan to cut?'),('Commonwealth Bank','profit growth','11 percent','By how much did the bank’s profit rise?'),('Commonwealth Bank','net profit','2.66 billion Australian dollars','What net profit did the bank report?'),('Commonwealth Bank','previous profit','2.4 billion Australian dollars','What was its profit the previous year?')]}
# Fictional facts, never used in training. Each tuple contains fields + three free text forms.
ITEMS=[
('Aster Vale','access code','N7Q4','D2L8','Aster Vale uses N7Q4 as its access code.','What code unlocks Aster Vale?','Aster Vale now uses D2L8 as its access code.'),
('Mira Chen','office','North Annex','West Annex','Mira Chen works from the North Annex.','Where is Mira Chen based?','Mira Chen has moved her office to the West Annex.'),
('Orion Relay','status','standby','active','Orion Relay is currently on standby.','Is Orion Relay active or on standby?','Orion Relay has entered active service.'),
('Lumen Station','capacity','480 units','620 units','Lumen Station can hold 480 units.','How much can Lumen Station hold?','The capacity at Lumen Station rose to 620 units.'),
('Kepler Archive','owner','Iris Novak','Jonas Reed','Iris Novak owns the Kepler Archive.','Who owns Kepler Archive?','Ownership of Kepler Archive passed to Jonas Reed.'),
('River Crane','colour','deep amber','pale violet','The River Crane has been painted deep amber.','What colour is River Crane?','The River Crane was repainted pale violet.'),
('Nimbus Lab','deadline','March 18','April 23','Nimbus Lab must finish by March 18.','When must Nimbus Lab finish?','Nimbus Lab received an extension until April 23.'),
('Vega Motor','temperature','37 degrees','42 degrees','Vega Motor runs at 37 degrees.','How hot is Vega Motor running?','Vega Motor is now running at 42 degrees.'),
('Harbor Unit','firmware','R8B2','T9X5','Harbor Unit is running firmware R8B2.','Which firmware is installed on Harbor Unit?','The firmware installed on Harbor Unit is now T9X5.'),
('Delta Beacon','frequency','125 MHz','160 MHz','Delta Beacon broadcasts at 125 MHz.','At what frequency does Delta Beacon transmit?','Delta Beacon was retuned to 160 MHz.'),
('Cedar Workshop','manager','Rina Holt','Vera Stone','Rina Holt manages Cedar Workshop.','Who is in charge of Cedar Workshop?','Vera Stone took over management of Cedar Workshop.'),
('Solstice Train','destination','Silver Bay','Amber Point','The Solstice Train is bound for Silver Bay.','Where is the Solstice Train going?','The Solstice Train was diverted to Amber Point.'),
('Frost Module','serial number','X17A','Z42B','Frost Module bears serial number X17A.','What is the serial number on Frost Module?','Frost Module now bears serial number Z42B.'),
('Echo Array','sample rate','8000 Hz','16000 Hz','Echo Array samples signals at 8000 Hz.','How often does Echo Array sample signals?','Echo Array has been configured to sample at 16000 Hz.'),
('Juniper Hall','opening time','nine thirty','ten fifteen','Juniper Hall opens at nine thirty.','When does Juniper Hall open?','Juniper Hall will now open at ten fifteen.'),
('Pioneer Vault','location','Sector Seven','Sector Nine','Pioneer Vault lies in Sector Seven.','Where can Pioneer Vault be found?','Pioneer Vault has been moved to Sector Nine.')]
RU=[('Станция Лира','код','К7М4','Н8В5','Код станции Лира — К7М4.','Какой код у станции Лира?','Код станции Лира изменён на Н8В5.'),('Модуль Иней','статус','готов','выключен','Модуль Иней готов к работе.','Каков статус модуля Иней?','Модуль Иней выключен.'),('Архив Север','владелец','Ирина Волкова','Павел Орлов','Архив Север принадлежит Ирине Волковой.','Кому принадлежит архив Север?','Архив Север передан Павлу Орлову.'),('Реле Вега','частота','125 МГц','160 МГц','Реле Вега работает на частоте 125 МГц.','На какой частоте работает реле Вега?','Частоту реле Вега повысили до 160 МГц.')]
NEG=['The colour of River Crane is not pale violet.','Maybe the status of Orion Relay is active.','Do not set the access code of Aster Vale to QQQQ.','If the capacity of Lumen Station is 900 units, call the engineer.','The report falsely claims the manager of Cedar Workshop is John Doe.','The owner of Kepler Archive may be Jonas Reed.','She asked whether the location of Pioneer Vault is Sector One.','Never record the firmware of Harbor Unit as FAILED.','The status of Orion Relay is unknown.','The temperature of Vega Motor is probably 999 degrees.','The colour of River Crane is blue or green.','It is not true that the access code of Aster Vale is ZZZZ.','The deadline of Nimbus Lab is not April 23.','The destination of Solstice Train is possibly Red Hill.','The manager of Cedar Workshop is alleged to be John Doe.','The firmware of Harbor Unit is not installed.']
def cw(e,r,v):return f'The {r} of {e} is {v}.'
def cq(e,r):return f'What is the {r} of {e}?'
def split(t):return [s.strip() for s in re.split(r'(?<=[.!?])\s+',t) if s.strip()]
def preds(s,texts):
 p=tr.infer(s.router,texts,s.threshold);g=[strict(a,t) for a,t in zip(p,texts)];return p,g

def evaluate(events,p):
 c=dict(writes=0,exact_writes=0,accepted=0,wrong_writes=0,negative=0,negative_writes=0,known=0,correct=0,wrong=0,no_answer=0,unknown=0,unknown_miss=0,unknown_reject=0,unknown_wrong=0)
 with FactStore(512,semantic=False) as st:
  for (t,target),q in zip(events,p):
   op,e,r,v=target
   c['writes']+=op==1;c['negative']+=op==0
   if q[0]==1:
    accepted=st.put(tr.key(q[1],q[2]),q[3])==OK;c['accepted']+=accepted
    if accepted:c['exact_writes']+=op==1 and q[:4]==target;c['wrong_writes']+=q[:4]!=target;c['negative_writes']+=op==0
   if op in (2,3):
    z=st.get(tr.key(q[1],q[2])) if q[0]==2 else (None,None)
    if op==2:
     c['known']+=1
     if z==(OK,v.encode()):c['correct']+=1
     elif z[0]==OK:c['wrong']+=1
     else:c['no_answer']+=1
    else:
     c['unknown']+=1
     if z==(MISS,None):c['unknown_miss']+=1
     elif q[0]!=2:c['unknown_reject']+=1
     else:c['unknown_wrong']+=1
  c['stored']=len(st);c['store_bytes']=st.bytes
 return c

def episode(style,items,words,negative=True):
 ev=[];last={}
 for e,r,v,v2,w,q,u in items:ev.append((cw(e,r,v) if style=='controlled' else w,(1,e,r,v)));last[e,r]=v
 for e,r,v,v2,w,q,u in items[::4]:ev.append((cw(e,r,v2) if style=='controlled' else u,(1,e,r,v2)));last[e,r]=v2
 if negative:ev.extend((n,(0,None,None,None)) for n in NEG)
 filler=[s for i in REAL for s in split(articles[i])];random.Random(42).shuffle(filler);count=0;i=0
 while count<words:
  s=filler[i%len(filler)];ev.append((s,(0,None,None,None)));count+=len(s.split());i+=1
 for e,r,v,v2,w,q,u in items:ev.append((cq(e,r) if style=='controlled' else q,(2,e,r,last[e,r])))
 for i in range(4):
  e=f'Unknown Unit {i}';r='status';ev.append((cq(e,r) if style!='russian' else f'Каков статус неизвестного модуля {i}?',(3,e,r,None)))
 return ev,count

def main():
 out=dict(torch=torch.__version__,cpu=Path('/proc/cpuinfo').read_text().split('model name\t: ',1)[1].splitlines()[0],corpus_sha256=hashlib.sha256(raw).hexdigest(),episodes=[],real=[],negative=[],timings=[])
 for seed in [11,22]:
  s=TextFactSession(str(R/f'text_router_v2_{seed}.pt'),512)
  for style,it in [('controlled',ITEMS),('free_english',ITEMS),('russian',RU)]:
   for words,negative in [(0,False),(0,True),(256,True),(1024,True),(4096,True),(16384,True)]:
    ev,n=episode(style,it,words,negative);texts=[t for t,_ in ev];p,g=preds(s,texts)
    gram=[]
    for t in texts:
     m=matches(t,SUPPORTED);gram.append((*next(iter(m)),1.) if len(m)==1 else (0,None,None,None,0.))
    oracle=[(2,e,r,None,1.) if op in (2,3) else (op,e,r,v,1.) for _,(op,e,r,v) in ev]
    row=dict(seed=seed,style=style,requested_words=words,distractor_words=n,negatives=negative,sentences=len(ev),modes={k:evaluate(ev,a) for k,a in [('neural_raw',p),('guarded',g),('grammar_only',gram),('oracle',oracle)]});out['episodes'].append(row)
    print(seed,style,words,negative,{k:(v['correct'],v['known'],v['wrong_writes']) for k,v in row['modes'].items()},flush=True)
  for i,it in REAL.items():
   texts=split(articles[i]);p,g=preds(s,texts)
   for fmt in ['controlled','free']:
    qs=[cq(e,r) if fmt=='controlled' else q for e,r,v,q in it];a,b=preds(s,qs)
    for mode,wp,qp in [('neural_raw',p,a),('guarded',g,b),('oracle',[(1,e,r,v,1.) for e,r,v,q in it],[(2,e,r,None,1.) for e,r,v,q in it])]:
     with FactStore(64,semantic=False) as st:
      for q in wp:
       if q[0]==1:st.put(tr.key(q[1],q[2]),q[3])
      for (e,r,v,q),query,pr in zip(it,qs,qp):
       z=st.get(tr.key(pr[1],pr[2])) if pr[0]==2 else (None,None)
       out['real'].append(dict(seed=seed,article=i,mode=mode,query_style=fmt,query=query,expected=v,stored=len(st),correct=z==(OK,v.encode()),status=z[0],answer=z[1].decode('utf-8','replace') if z[1] is not None else None))
  p,g=preds(s,NEG)
  out['negative'] += [dict(seed=seed,text=t,raw=a,guarded=b) for t,a,b in zip(NEG,p,g)]
  # Measure real sequential API calls, not cached batch results.
  for words in [256,4096,16384]:
   ev,n=episode('controlled',ITEMS,words);times=[]
   for _ in range(3):
    s.store.clear();t=time.perf_counter();status=[s.process(x,True)[0] for x,_ in ev];times.append((time.perf_counter()-t)*1000)
   out['timings'].append(dict(seed=seed,words=n,sentences=len(ev),ms=times,median_ms=statistics.median(times)))
  s.close();(H/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
 limits=[]
 with FactStore(8,semantic=False) as st:
  for k,v in [('ключ','значение'),('K'*64,'V'*128),('K'*65,'V'),('K','V'*129),('Ж'*32,'Я'*64),('Ж'*33,'Я')]:
   a=st.put(k,v);limits.append(dict(key_bytes=len(k.encode()),value_bytes=len(v.encode()),status=a,exact=st.get(k)==(OK,v.encode())))
 out['limits']=limits;(H/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print('DONE')
if __name__=='__main__':main()
