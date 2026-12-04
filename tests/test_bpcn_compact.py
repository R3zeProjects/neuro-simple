"""Actual bundled RNC checkpoint: compact recurrence vs dense inference."""
import random
import unittest
import torch
from nexus_simple import NexusMemory
from nexus_simple.bpcn.bridge import BPCNEngine


def tensor_payload(core):
    tensors=list(core.parameters())+list(core.buffers())
    return sum(sum(x.numel()*x.element_size() for x in (t.values(),t.crow_indices(),t.col_indices()))
               if t.layout==torch.sparse_csr else t.numel()*t.element_size() for t in tensors)


class CompactBPCNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_bundled_checkpoint_stream_equivalence(self):
        dense=BPCNEngine(11);packed=BPCNEngine(11,compact_recurrence=True)
        self.assertGreater(tensor_payload(dense.core)/tensor_payload(packed.core),5)
        self.assertEqual(packed.core._packed_w.layout,torch.sparse_csr)
        self.assertFalse(hasattr(packed.core,'w'))
        for seed in (42,43,44):
            dense.reset();packed.reset();rng=random.Random(seed)
            for i in range(120):
                text=f'Reactor {rng.randrange(20)} is {rng.choice(("green","red","blue"))} sensor {i}'
                dense.step(text,write=i%3==0);packed.step(text,write=i%3==0)
                for a,b in zip(dense.state[:4],packed.state[:4]):
                    torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-6)
                self.assertEqual(dense.state.started,packed.state.started)
                if i%5==0:
                    a,b=dense.recommend_budget(text),packed.recommend_budget(text)
                    for key in ('bpcn_gate','top_k_delta','min_score_delta','budget_scale'):
                        self.assertEqual(a[key],b[key])
                    self.assertLessEqual(abs(a['drive_ratio']-b['drive_ratio']),0.00011)
        with self.assertRaises(RuntimeError):packed.core.train()
        with self.assertRaises(RuntimeError):packed.core.state_dict()
        with self.assertRaises(RuntimeError):packed.core(torch.zeros(1,1,24))
        self.assertIn('w',dense.core.state_dict())

    def test_public_memory_facade(self):
        with NexusMemory(embed_provider='hash_offline',bpcn_compact_recurrence=True) as mem:
            self.assertTrue(mem.bpcn_status()['enabled'])
            mem.ingest('remember Reactor A | status | green')
            self.assertEqual(mem.ctrl.bpcn.core._packed_w.layout,torch.sparse_csr)
            self.assertIn('context',mem.ask_context_dynamic('lookup Reactor A | status'))

if __name__=='__main__':unittest.main()
