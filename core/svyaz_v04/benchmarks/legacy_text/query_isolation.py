import json
from test_text import *
out=[]
for seed in (11,22):
 s=TextFactSession(str(R/f'text_router_v2_{seed}.pt'),512)
 for kind,items in [('fiction_english',[(e,r,v2,q) for e,r,v,v2,w,q,u in ITEMS]),('fiction_russian',[(e,r,v2,q) for e,r,v,v2,w,q,u in RU]),('news',[x for v in REAL.values() for x in v])]:
  s.store.clear()
  for e,r,v,q in items:assert s.commit(e,r,v)==OK
  for fmt in ('canonical','free'):
   for e,r,v,q in items:
    text=cq(e,r) if fmt=='canonical' else q
    z=s.process(text); out.append(dict(seed=seed,kind=kind,format=fmt,text=text,expected=v,result=z[0],correct=z==('read',(OK,v.encode())),read_status=z[1][0] if z[0]=='read' else None))
 s.close()
(H/'query_isolation.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
for k in ('fiction_english','fiction_russian','news'):
 for f in ('canonical','free'):
  rows=[r for r in out if r['kind']==k and r['format']==f]; print(k,f,sum(r['correct'] for r in rows),len(rows),sum(r['result']=='read' for r in rows))
