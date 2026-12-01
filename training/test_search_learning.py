"""Parity, resume, KP-13 support and certificate tests. BSL-1.0."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import rollout
from belief_bootstrap_train import load, model
from generic_neural_tree import best_responses, policy
from nnue_cfr_optimizer import train as archived_train
from nnue_search_learning import SCHEDULE, Work, certify, train


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_zero_search_reproduces_archived_optimizer(self):
        g=Benchmark('kuhn')
        setup=dict(seed=42,variant='D',width=64,init_bias=.08)
        a=dict(**setup,method='A',B_train=0)
        b=dict(**setup,method='pdcfr+',schedule=asdict(SCHEDULE))
        with TemporaryDirectory() as root:
            pa,pb=[Path(root)/f'{x}.pt.gz' for x in ('a','b')]
            train(g,a,8,np.inf,pa,lambda _:None,snapshots=False)
            archived_train(g,b,8,pb,lambda _:None)
            nets=[]
            for path,cfg in ((pa,a),(pb,b)):
                n=model(g,cfg,True)
                n.load_state_dict(load(path)['net'])
                nets.append(n)
            for average in (True,False):
                np.testing.assert_allclose(rollout(g,nets[0],average)[0],
                                           rollout(g,nets[1],average)[0],atol=3e-13,rtol=0.)

    def test_resume_reproduces_batched_weights(self):
        g=Benchmark('perturbed')
        cfg=dict(method='D',B_train=8,seed=42,variant='D',width=64,init_bias=.08)
        with TemporaryDirectory() as root:
            a,b=[Path(root)/f'{x}.pt.gz' for x in ('a','b')]
            train(g,cfg,10,np.inf,a,lambda _:None,snapshots=False)
            train(g,cfg,4,np.inf,b,lambda _:None,snapshots=False)
            train(g,cfg,10,np.inf,b,lambda _:None,resume=True,snapshots=False)
            for k,v in load(a)['net'].items():
                torch.testing.assert_close(v,load(b)['net'][k],rtol=0.,atol=0.)

    def test_uniform_kuhn13_transfer_and_mask(self):
        g=Benchmark('kuhn13')
        self.assertEqual(len(g.game.counts),52)
        prior=g.prior[0]
        np.testing.assert_array_equal(np.diag(prior),np.zeros(13))
        np.testing.assert_allclose(prior[~np.eye(13,dtype=bool)],1/156,rtol=0.,atol=1e-14)
        cfg=dict(method='D',B_train=4,seed=0,variant='D',width=64,init_bias=.08)
        with TemporaryDirectory() as root:
            a=Path(root)/'k.pt.gz'
            train(g,cfg,5,np.inf,a,lambda _:None,snapshots=False)
            n=model(g,cfg,True)
            n.load_state_dict(load(a)['net'])
            p,_,_,b=rollout(g,n,True)
            np.testing.assert_allclose(p.sum(1),1.,atol=1e-14)
            np.testing.assert_array_equal(b[~g.valid.reshape(-1,169)],0.)
            np.testing.assert_allclose(b.sum(1),1.,atol=1e-14)

    def test_safeguard_does_not_increase_either_opponent_value(self):
        g=Benchmark('leduc')
        rng=np.random.default_rng(42)
        shape=(len(g.row_obs),g.width)
        sample=lambda:policy(rng.random(shape),g.game.counts)
        base=sample()
        w=Work()
        incumbent=certify(g,base,(sample(),sample()),w)
        self.assertTrue(np.all(best_responses(incumbent,g.tree)<=
                               best_responses(base,g.tree)+2e-15))
        self.assertEqual((w.calls_br,w.full_passes),(6,9))


if __name__=='__main__':
    unittest.main()
