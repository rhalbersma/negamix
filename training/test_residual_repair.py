"""Reproducibility and independent deployment checks. SPDX-License-Identifier: BSL-1.0."""

import unittest
import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from generic_neural_tree import best_responses, policy
from nnue_recovery_ivey import response_policy, value
from residual_fixtures import make_damage
from residual_repair import Deployment, Work, restricted
from run_repair_ivey import response_curve


class RepairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_defect_calibration_changes_only_its_seat(self):
        game=Benchmark('leduc')
        p=game.exact_policy()
        a=make_damage(game,p,'root',42,1,0)
        b=make_damage(game,p,'root',42,1,0)
        self.assertEqual(a.labels,b.labels)
        self.assertEqual(a.labels['status'],'calibrated')
        self.assertLess(abs(game.exploit(a.policy)-1e-3),1e-9)
        np.testing.assert_array_equal(a.policy[game.game.seats==0],p[game.game.seats==0])

    def test_certificate_is_realized_by_composed_policy(self):
        game=Benchmark('kuhn')
        legal=game.legal[game.row_obs]
        rng=np.random.default_rng(42)
        initial=policy(legal.astype(float),game.game.counts)
        for tolerance in (0.,1e-6):
            w=Work()
            d=Deployment(game.tree,initial,w,tolerance)
            for _ in range(10):
                raw=policy(rng.random(initial.shape)*legal,game.game.counts)
                d.offer(raw)
                actual=best_responses(d.p,game.tree)
                np.testing.assert_allclose(actual,d.bounds,rtol=0.,atol=2e-15)
                self.assertTrue(np.all(actual<=d.anchor+tolerance+2e-15))
            self.assertEqual(w.br,22)

    def test_pinned_oracle_diagnostic_retains_external_rows(self):
        game=Benchmark('leduc')
        p=game.exact_policy()
        d=make_damage(game,p,'root',0,0,0)
        evidence=list(restricted(game,d.policy,'rank',selected=d.labels['selected']))
        _,candidate,deployed,w,_=evidence[-1]
        other=np.setdiff1d(np.arange(len(p)),d.labels['selected'])
        np.testing.assert_array_equal(candidate[other],d.policy[other])
        self.assertLess(game.exploit(deployed),1e-6)
        self.assertGreater(w['lp'],0)

    def test_exact_ivey_offense_does_not_improve_frozen_target(self):
        g=Benchmark('kuhn')
        p=g.exact_policy()
        for seat in (0,1):
            exact=best_responses(p,g.tree)[seat]
            response=response_policy(p,g.tree,seat)
            for _,refined,_ in response_curve(g,response,seat):
                self.assertAlmostEqual(value(g,refined,seat),exact,places=13)


if __name__=='__main__':
    unittest.main()
