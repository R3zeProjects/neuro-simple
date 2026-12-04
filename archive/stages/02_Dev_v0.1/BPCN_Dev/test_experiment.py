import unittest
import torch
from experiment import Recurrent, budget, delay_data

class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(42)
        self.m=Recurrent(4,64,4,'state_develop',42)
        self.opt=torch.optim.Adam(self.m.parameters(),lr=.003)
    def step(self,density,turnover=.10):
        m=self.m; opt=self.opt
        x,y=delay_data(32,123,8)
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(m(x,capture=True),y)
        loss.backward()
        self.assertTrue((m.effective.grad[~m.mask].abs()>0).any())
        self.assertTrue((m.w.grad[~m.mask]==0).all())
        opt.step()
        with torch.no_grad():m.w.mul_(m.mask)
        old=m.mask.clone()
        m.develop(density,turnover,opt)
        changed=old^m.mask
        self.assertTrue((m.w[changed]==0).all())
        for v in opt.state[m.w].values():
            if isinstance(v,torch.Tensor) and v.shape==m.w.shape:
                self.assertTrue((v[changed]==0).all())
        return m.changes[-1]
    def test_initial_and_local_reserve(self):
        self.m.check(.10)
        self.assertEqual(int(self.m.mask.sum()),403)
        self.assertEqual(int((self.m.mask&self.m.local).sum()),282)
    def test_growth_pruning_replacement(self):
        a=self.step(.20); b=self.step(.30); c=self.step(.20); d=self.step(.20)
        self.assertGreater(a['born'],a['removed']); self.assertGreater(b['active'],a['active'])
        self.assertGreater(c['removed'],c['born']); self.assertEqual(d['born'],d['removed']); self.assertGreater(d['born'],0)
        self.m.check(.20)
    def test_schedule(self):
        seq=[budget(i,24) for i in range(24)]
        self.assertAlmostEqual(seq[0],.10); self.assertAlmostEqual(seq[-1],.20)
        self.assertGreater(max(seq),.29)
        self.assertEqual(len(set(seq[18:])),1)
    def test_infeasible_density(self):
        with self.assertRaises(ValueError):self.m.quotas(1.)
    def test_reproducible_mask(self):
        torch.manual_seed(42); b=Recurrent(4,64,4,'state_develop',42)
        self.assertTrue(torch.equal(self.m.mask,b.mask)); self.assertTrue(torch.equal(self.m.w,b.w))
    def test_static_mask_is_fixed(self):
        m=Recurrent(4,64,4,'static',42); before=m.mask.clone(); opt=torch.optim.Adam(m.parameters())
        x,y=delay_data(32,1,8); loss=torch.nn.functional.cross_entropy(m(x),y);loss.backward();opt.step()
        self.assertTrue(torch.equal(before,m.mask)); m.check(.20)

if __name__=='__main__':unittest.main(verbosity=2)
