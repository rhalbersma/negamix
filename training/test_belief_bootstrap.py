"""No-lookahead, posterior and resume regressions. BSL-1.0."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from belief_bootstrap_net import BootstrapNNUE, rollout
from belief_bootstrap_train import load, selfplay
from generic_neural_tree import forward


class BootstrapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_capacity_and_legality(self):
        for name in GAMES_ORDER:
            g=Benchmark(name)
            p=g.exact_policy()
            for variant in 'ABCD':
                n=BootstrapNNUE(len(g.features.vocabulary),g.width,variant).double()
                self.assertTrue(n.factor_supervised(g,p,g.targets(p)))
                deployed,_,_,belief=rollout(g,n)
                np.testing.assert_allclose(deployed,p,atol=2e-13)
                self.assertLess(g.exploit(deployed),1e-6)
                np.testing.assert_array_equal(deployed[~g.legal[g.row_obs]],0.)
                if variant in 'CD':
                    np.testing.assert_array_equal(belief[~g.valid.reshape(-1,9)],0.)

    def test_physical_joint_and_reach(self):
        for name in ('kuhn','leduc'):
            g=Benchmark(name)
            n=BootstrapNNUE(len(g.features.vocabulary),g.width).double()
            p,r,_,_=rollout(g,n)
            joint,total=g.posterior(r)
            material=np.zeros_like(joint)
            reach=forward(p,g.tree)
            for h,o,a,b in g.histories:
                material[o,a*3+b]+=g.tree[3][h]*np.prod(reach[h])
            np.testing.assert_allclose(material.sum(1),total,atol=1e-14)
            np.testing.assert_allclose(joint[total>0],(material/total[:,None])[total>0],atol=1e-14)

    def test_deployment_no_exact_belief(self):
        g=Benchmark('kuhn')
        n=BootstrapNNUE(len(g.features.vocabulary),g.width).double()
        with patch.object(g,'posterior',side_effect=AssertionError('oracle invoked')):
            p,*_=rollout(g,n)
        np.testing.assert_allclose(p.sum(1),1.,atol=1e-14)
        with torch.no_grad():
            ranging=torch.from_numpy(np.full((len(g.seat),6),1/3))
            original=n(g.features,ranging).policy.clone()
            n.belief.bias[0]=100.
            changed=n(g.features,ranging).policy
            # This legal coordinate exists in Leduc. Kuhn diagonal is forbidden.
            torch.testing.assert_close(original,changed)
            n.belief.bias[1]=100.
            changed=n(g.features,ranging).policy
            self.assertGreater(torch.max(torch.abs(original-changed)).item(),1e-8)

    def test_neural_only_resume_equivalence(self):
        g=Benchmark('pennies')
        cfg=dict(game='pennies',variant='D',method='cfr+',width=64,seed=13,
                 auxiliary=True,weighted=False)
        with TemporaryDirectory() as tmp, patch.object(
                g,'exact_policy',side_effect=AssertionError('self-play used LP')):
            a,b=(Path(tmp)/s for s in ('a.pt.gz','b.pt.gz'))
            run=partial(selfplay,g,cfg,lambda _:None)
            run(a,6,2,False)
            run(b,3,2,False)
            run(b,6,2,True)
            x,y=load(a),load(b)
            self.assertEqual(x['stats']['iteration'],y['stats']['iteration'])
            for k,v in x['net'].items():
                torch.testing.assert_close(v,y['net'][k],rtol=0.,atol=0.)
            for key, fields in x['optimizer']['state'].items():
                for field,v in fields.items():
                    torch.testing.assert_close(v,y['optimizer']['state'][key][field],
                                               rtol=0.,atol=0.)


if __name__=='__main__':
    unittest.main()
