"""Numerical equivalence and serialized state regressions. BSL-1.0."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_train import model, save
from generic_neural_tree import policy
from strategic_memory import (AVERAGES, REPRESENTATIONS, Codec, State, conditional_innovation,
                              decode, encode, encoded_step, initialize_chart, restore_checkpoint,
                              strategic)


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_exact_encode_decode_and_recurrent_equivalence(self):
        for name in ('kuhn','leduc'):
            g=Benchmark(name)
            rng=np.random.default_rng(42)
            shape=(len(g.row_obs),g.width)
            p=policy(rng.random(shape),g.game.counts)
            start=State(p,.1*p,np.zeros_like(p),0,0.)
            start,_=strategic(g,start,13)
            for reg in REPRESENTATIONS:
                for avg in AVERAGES:
                    codec=Codec(reg,avg)
                    coded=encode(g,start,codec)
                    s=decode(g,start.p,coded,codec,start.clock)
                    np.testing.assert_allclose(s.regret,start.regret,atol=2e-14)
                    np.testing.assert_allclose(s.average,start.average,atol=2e-14)
                    exact,inno=strategic(g,start,4)
                    p1,coded,t,obs=encoded_step(g,start.p,coded,codec,start.clock,4)
                    recovered=decode(g,p1,coded,codec,t)
                    np.testing.assert_allclose(recovered.p,exact.p,atol=2e-10)
                    np.testing.assert_allclose(obs,inno,atol=2e-12)
                    np.testing.assert_allclose(recovered.regret,exact.regret,atol=2e-12)
                    np.testing.assert_allclose(recovered.average,exact.average,atol=2e-12)

    def test_zero_rows_and_exact_reach_factoring(self):
        g=Benchmark('kuhn')
        p=np.zeros((len(g.row_obs),g.width))
        p[:,0]=1.
        s=State(p,np.zeros_like(p),np.zeros_like(p),3,1.)
        for r in REPRESENTATIONS:
            c=Codec(r,'factor')
            z=decode(g,p,encode(g,s,c),c,s.clock)
            np.testing.assert_array_equal(z.regret,np.zeros_like(p))
            np.testing.assert_array_equal(z.average,np.zeros_like(p))
        m,a,q=conditional_innovation(g,s)
        _,expected=strategic(g,s,1)
        np.testing.assert_allclose(q,expected,rtol=0.,atol=3e-15)
        np.testing.assert_allclose(m[:,None]*a,expected,rtol=0.,atol=3e-15)

    def test_moments_and_scales_reload(self):
        g=Benchmark('kuhn')
        cfg=dict(variant='D',width=64,seed=42,codec=dict(regret='mass',average='factor'))
        n=model(g,cfg,True)
        p=policy(np.ones((len(g.row_obs),g.width)),g.game.counts)
        st=strategic(g,State(p,.1*p,np.zeros_like(p),0,0.),6)[0]
        c=Codec(**cfg['codec'])
        enc=initialize_chart(g,n,st,c)
        opt=torch.optim.Adam(n.parameters(),lr=1e-3)
        n.average.bias.sum().backward()
        opt.step()
        with TemporaryDirectory() as root:
            a=Path(root)/'sample.pt.gz'
            save(a,n,opt,cfg,dict(clock=st.clock,global_regret=enc.global_regret,
                                 average_mass=enc.average_mass))
            other,reloaded,state,codec=restore_checkpoint(g,a)
            self.assertEqual(codec,c)
            self.assertEqual(state.clock,st.clock)
            self.assertEqual(state.mass,st.mass)
            for k,v in n.state_dict().items():
                torch.testing.assert_close(v,other.state_dict()[k],rtol=0.,atol=0.)
            old=opt.state_dict()['state']
            for ix,q in reloaded.state_dict()['state'].items():
                torch.testing.assert_close(old[ix]['exp_avg'],q['exp_avg'],rtol=0.,atol=0.)
                torch.testing.assert_close(old[ix]['exp_avg_sq'],q['exp_avg_sq'],rtol=0.,atol=0.)


if __name__=='__main__':
    unittest.main()
