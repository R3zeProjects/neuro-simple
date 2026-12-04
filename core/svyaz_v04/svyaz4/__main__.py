import argparse,json
from dataclasses import asdict
from .system import SVYAZ

def main():
    p=argparse.ArgumentParser(description='SVYAZ v0.4: explicit facts and bilingual proposals')
    p.add_argument('--db',default='svyaz.sqlite3');p.add_argument('--capacity',type=int,default=4096);p.add_argument('--budget',type=int,default=16777216);p.add_argument('--namespace',default='default');p.add_argument('--threads',type=int,default=1)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('put');q.add_argument('entity');q.add_argument('relation');q.add_argument('value');q.add_argument('--source',default='user');q.add_argument('--replace',action='store_true')
    q=sub.add_parser('get');q.add_argument('entity');q.add_argument('relation')
    q=sub.add_parser('ask');q.add_argument('text')
    q=sub.add_parser('propose');q.add_argument('text')
    q=sub.add_parser('delete');q.add_argument('entity');q.add_argument('relation');q.add_argument('--revision',required=True,type=int)
    q=sub.add_parser('evidence');q.add_argument('file');q.add_argument('question');q.add_argument('--top-k',type=int,default=3)
    q=sub.add_parser('answer-code');q.add_argument('question');q.add_argument('--seed',type=int,choices=[11,22],default=11)
    sub.add_parser('stats');sub.add_parser('list')
    a=p.parse_args();import torch;torch.set_num_threads(a.threads)
    use_router=a.command in ('ask','propose','answer-code')
    with SVYAZ(a.db,capacity=a.capacity,payload_budget=a.budget,namespace=a.namespace,router=use_router) as s:
        if a.command=='put':out=asdict(s.commit(a.entity,a.relation,a.value,source=a.source,expected_revision=None if a.replace else 0))
        elif a.command=='get':
            from .language import relation_id
            f=s.store.get(a.entity,relation_id(a.relation),namespace=a.namespace);out=asdict(f) if f else None
        elif a.command=='ask':out=asdict(s.ask(a.text))
        elif a.command=='propose':out=asdict(s.process(a.text))
        elif a.command=='delete':
            from .language import relation_id
            out=s.store.delete(a.entity,relation_id(a.relation),namespace=a.namespace,expected_revision=a.revision)
        elif a.command=='evidence':
            from pathlib import Path
            f=Path(a.file);s.add_document(str(f),f.read_text(encoding='utf-8'));out=[asdict(x) for x in s.search_evidence(a.question,a.top_k)]
        elif a.command=='answer-code':out=asdict(s.load_answer_model(a.seed).answer_code(a.question))
        elif a.command=='stats':out=s.store.stats()
        else:out=[asdict(x) for x in s.store.list(namespace=a.namespace)]
    print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
