import concurrent.futures, tempfile, pathlib, random, math
import pytest
import torch
from svyaz4.store import FactStore,CapacityError,ConflictError
from svyaz4.session import Session
from svyaz4.language import canonical,unsafe_write
from svyaz4.evidence import EvidenceIndex
from svyaz4.fusion import FactFusion,ContextAdapter,encode_values
from svyaz4.system import SVYAZ

torch.set_num_threads(1)

def test_exact_unicode_and_namespaces():
    with FactStore(capacity=4) as st:
        f=st.put('Станция Ёлка','произвольная характеристика','Значение: λ / 世界 / 🛰')
        assert st.get('  станция ёлка ','ПРОИЗВОЛЬНАЯ ХАРАКТЕРИСТИКА')==f
        assert st.get('Станция Ёлка','произвольная характеристика',namespace='other') is None
        st.put('Станция Ёлка','произвольная характеристика','другое',namespace='other')
        assert st.get('Станция Ёлка','произвольная характеристика')==f

def test_batch_atomic_and_capacity():
    with FactStore(capacity=2,audit_limit=4) as st:
        a,b=st.put_many([('a','r','1'),('b','r','2')]);before=st.stats()
        with pytest.raises(CapacityError):st.put_many([('a','r','3'),('c','r','4')],replace=True)
        assert st.stats()==before and st.get('a','r')==a and st.get('b','r')==b
        with pytest.raises(ConflictError):st.put_many([('a','r','x')])
        with pytest.raises(ConflictError):st.put('a','r','2',expected_revision=0)
        assert st.delete('a','r',expected_revision=a.revision)
        assert st.put('c','r','4',expected_revision=0).value=='4'
        assert len(st.audit())==4

def test_budget_and_limits():
    with FactStore(capacity=20,payload_budget=100) as st:
        st.put('a','r','');before=st.stats()
        for v in ['x'*100,'x'*65537,'bad\x00value']:
            with pytest.raises((CapacityError,ValueError)):st.put('b','r',v)
        with pytest.raises(ValueError):st.put('a','r','x',confidence=float('nan'))
        assert before==st.stats()

def test_durable_concurrent_revision(tmp_path):
    p=tmp_path/'facts.db';kw=dict(capacity=8,payload_budget=4096,audit_limit=4)
    with FactStore(p,**kw) as a:
        first=a.put('x','r','old',expected_revision=0)
        with FactStore(p,**kw) as b:
            def f(st,v):
                try:return st.put('x','r',v,expected_revision=first.revision).value
                except ConflictError:return 'conflict'
            with concurrent.futures.ThreadPoolExecutor(2) as pool:out=list(pool.map(lambda x:f(*x),[(a,'one'),(b,'two')]))
            assert out.count('conflict')==1
    with FactStore(p,**kw) as a:assert a.get('x','r').value in ('one','two')
    with pytest.raises(ValueError):FactStore(p,capacity=9,payload_budget=4096,audit_limit=4)

def test_trust_and_conflict():
    with FactStore() as st:
        s=Session(st,router=False)
        assert s.process('The color of Test Object is amber.').status=='proposal'
        assert st.stats()['count']==0
        assert s.process('The color of Test Object is amber.',mode='explicit',trusted=True).status=='written'
        assert s.process('The color of Test Object is red.',mode='explicit',trusted=True).status=='conflict'
        assert s.process('The color of Test Object is not red.',mode='explicit',trusted=True,allow_update=True).status=='reject'
        assert s.process('The color of Test Object is red.',mode='explicit',trusted=True,allow_update=True).status=='written'
        assert s.ask('What is the colour of Test Object?').fact.value=='red'
        assert s.ask('lookup Missing | color').status=='miss'

def test_unknown_relation_and_ru():
    with FactStore() as st:
        s=Session(st,router=False)
        assert s.process('запомни Объект Ю | фазовый индекс | 9.17',mode='explicit',trusted=True).status=='written'
        assert s.ask('найди Объект Ю | фазовый индекс').fact.value=='9.17'
        s.commit('Станция Лира','частота','125 МГц')
        assert s.ask('На какой частоте работает станция Лира?').fact.value=='125 МГц'

def test_ambiguous_and_unknown():
    with FactStore() as st:
        s=Session(st,router=False)
        s.commit('Unit A','status','ready');s.commit('Unit B','status','idle')
        assert s.ask('What is the status of Unit A and Unit B?').status=='ambiguous'
        assert s.ask('What is the status of Unit C?').status=='miss'

def test_evidence_no_mutation():
    with SVYAZ(router=False) as s:
        text='Unit Maple weighs 17 kg. Unit Cedar is made of steel.'
        s.add_document('doc1',text)
        e=s.search_evidence('What material is Unit Cedar made of?',1)[0]
        assert e.text==text[e.start:e.end] and 'steel' in e.text and s.store.stats()['count']==0

def test_evidence_capacity_atomic():
    idx=EvidenceIndex(max_bytes=32,max_sentences=2);idx.add('a','Unit weighs 4 kg.')
    with pytest.raises(CapacityError):idx.add('b','x'*100)
    assert len(idx.docs)==1

def test_missing_memory_identity():
    torch.manual_seed(1);m=FactFusion(32,max_bytes=8);x=torch.randn(2,7,32);ids=torch.zeros(2,8,dtype=torch.long)
    a,b=m(x,ids);assert torch.equal(a,x) and torch.count_nonzero(b)==0
    ids=encode_values(['AB','CD'],8);a,_=m(x,ids);assert not torch.equal(a,x)

def test_adapter_causal_native_and_grad():
    torch.manual_seed(1);m=ContextAdapter(32,max_bytes=16);h=torch.randn(2,5,32);v=encode_values(['ABCD','1234'],16)
    # No future tokens influence prefix in causal mode.
    a,s=m.forward_causal_chunk(h,v);b,t=m.forward_causal_chunk(h[:,:2],v)
    assert torch.allclose(a[:,:2],b,atol=2e-6,rtol=0)
    a1,s1=m.forward_causal_chunk(h,v,s);b1,t1=m.forward_causal_chunk(h[:,:2],v,s)
    assert torch.allclose(a1[:,:2],b1,atol=2e-6,rtol=0)
    q,st=m(h,v);q.square().mean().backward();assert m.project.weight.grad is not None and torch.isfinite(m.project.weight.grad).all()
    assert sum(x[0].numel()*x.element_size() for x in st[:4])==8192
    m.eval()
    with torch.no_grad():
        p,s=m(h,v);m.enable_native();z,t=m(h,v);assert torch.allclose(p,z,atol=2e-5,rtol=0);m.disable_native()

def test_qa_e2e_and_missing():
    with SVYAZ(router=False) as s:
        s.load_answer_model(11);s.commit('Unit-C9','access code','Z8Q2')
        r=s.answer_code('What is the access code of Unit-C9?');assert r.status=='read' and r.value=='Z8Q2'
        assert s.answer_code('What is the code of Unit-unknown?').status=='miss'

def test_legacy_core_regression():
    from svyaz4.legacy import load_structured
    from final_path import forward_last
    from experiment import make_case
    for seed in (11,22):
        m=load_structured(seed);x,y=make_case(8,975001+seed,96,16)
        with torch.no_grad():
            a,s,_=m(x);b,t,_=forward_last(m,x)
            pred=torch.stack([z.argmax(-1) for z in b[:,-1].split((4,7,5),-1)],-1)
            assert torch.equal(pred,y) and torch.allclose(a[:,-1:],b,atol=5e-6,rtol=0)
        m.base.block.core.native_plan.close()

def test_controlled_bilingual_policy():
    with FactStore() as st:
        s=Session(st,router=False)
        a='Sensor Zorb transmits at 73 MHz.'
        assert s.process(a).status=='proposal' and st.stats()['count']==0
        assert s.process(a,mode='controlled',trusted=True).status=='written'
        assert s.ask('At what frequency does Sensor Zorb transmit?').fact.value=='73 MHz'
        assert s.process('Код модуля Кварц — Q7R9.',mode='controlled',trusted=True).status=='written'
        assert s.ask('Какой код у модуля Кварц?').fact.value=='Q7R9'
        assert s.process('Maybe Sensor Zorb transmits at 75 MHz.',mode='controlled',trusted=True,allow_update=True).status=='reject'
        assert s.process('Sensor Zorb was retuned to 91 MHz.',mode='controlled',trusted=True).status=='conflict'
        assert s.process('Sensor Zorb was retuned to 91 MHz.',mode='controlled',trusted=True,allow_update=True).status=='written'
        assert s.ask('At what frequency does Sensor Zorb transmit?').fact.value=='91 MHz'

def test_compound_ambiguity():
    with FactStore() as st:
        s=Session(st,router=False)
        s.commit('Machine A','status','ready');s.commit('Long Device B','status','idle')
        assert s.ask('What is the status of Machine A and Long Device B?').status=='ambiguous'
        assert s.process('The status of Machine A is ready and the status of Long Device B is idle.',mode='explicit',trusted=True).status=='reject'
