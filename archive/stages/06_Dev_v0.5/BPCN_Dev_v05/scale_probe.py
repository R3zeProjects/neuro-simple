from brain import Brain,get_data,loss,NAMES,init
from pathlib import Path
import torch,json
if __name__=='__main__':
    init();torch.manual_seed(11)
    m=Brain(13,1024,11,'develop',11,16);x,y=get_data('joint',4,818,24);opt=torch.optim.Adam(m.parameters(),lr=.003)
    r={'n':1024,'initial':int(m.mask.sum()),'stages':[]}
    for den in [.30,.20]:
        opt.zero_grad();p=m(x,capture=True);l=loss(p,y,'joint')+.05*m.aux;l.backward()
        assert torch.isfinite(l) and all(a.grad is not None and torch.isfinite(a.grad).all() for a in m.parameters())
        opt.step();m.project();m.develop(den,0.,opt);m.check(den)
        r['stages'].append({'density_control':den,'edges':int(m.mask.sum()),'local':int((m.mask&m.local).sum()),'loss':float(l.detach())})
    r['bank_sizes']={name:int((m.group==i).sum()) for i,name in enumerate(NAMES)}
    r['matrix_dst_src']=[[int(m.mask[m.group==i][:,m.group==j].sum()) for j in range(10)] for i in range(10)]
    assert r['stages'][-1]['edges']==16384
    Path('scale_probe.json').write_text(json.dumps(r,indent=2));print(r['n'],r['initial'],r['stages'],r['bank_sizes'])
