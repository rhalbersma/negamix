# SPDX-License-Identifier: BSL-1.0
"""Gap-aware fitting (training/gap_aware.py): the entropic surrogate against the exact gap, the shared network's
policy assembly against the F2 candidate, the exact gap against the native check, and the work accounting. Seconds."""

import unittest

import numpy as np
import torch

import gap_aware as G
from native_search import load
from neural_boundary import BASES, FrozenNetwork
from s7_followup import candidate, target_dense
from search_evaluation import Context
from search_training import load_contexts, train_select

torch.set_default_dtype(torch.float64)


class GapAware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = load()
        cls.d = load_contexts('leduc', ['d2'])['d2']
        cls.ctx = Context(cls.ns, 'leduc')
        cls.base = G.ROOT/BASES[('leduc', 0)]
        cls.frozen = FrozenNetwork(cls.base)
        cls.items = G.contexts(cls.ns, cls.d, np.flatnonzero(train_select(cls.d))[:6], cls.frozen, cls.ctx)
        cls.shared = G.Shared(cls.frozen, cls.d, cls.items)

    def test_entropic_best_response_is_an_upper_bound_that_converges(self):
        rng = np.random.default_rng(0)
        for it in self.items:
            g = it['game']
            p = rng.dirichlet(np.ones(g.A), g.n)*g.legal.numpy()
            p = torch.tensor(p/p.sum(1, keepdims=True))
            g.rho = 0.
            exact = float(g.gap(p))
            previous = np.inf
            for rho in (1e-1, 1e-2, 1e-3, 1e-9):
                g.rho = rho
                smooth = float(g.gap(p))
                self.assertGreaterEqual(smooth, exact - 1e-12)                  # log-sum-exp >= max, row by row
                self.assertLessEqual(smooth, previous + 1e-12)                  # monotone in the temperature
                previous = smooth
            self.assertAlmostEqual(previous, exact, delta=1e-7)
            g.rho = 0.

    def test_shared_assembly_is_the_teacher_propagated_candidate_and_the_gap_is_exact(self):
        with torch.no_grad():
            pols = self.shared.policies()
        for it, p in zip(self.items, pols):
            q = dict(state=it['state'], observation=it['observation'], range0=it['native'][0], range1=it['native'][1])
            c, _, _ = candidate(self.frozen, self.ctx.boundary['d2'], q, self.ctx.rows['d2'],
                                target_dense(self.frozen, it['rows'], it['target']))
            self.assertLess(np.abs(c - p.numpy()).max(), 1e-7)                 # float32 training-row inputs
            native = G.check(self.ctx, [it], [p.numpy()])[0]
            self.assertAlmostEqual(float(it['game'].gap(p)), native, delta=1e-12)

    def test_work_accounting_and_isolation_of_the_base(self):
        before = [p.detach().clone() for p in self.frozen.net.parameters()]
        trace, work = G.fit('free', 'gap-exact', self.items, self.ctx, self.frozen, self.shared, 3, {3})
        self.assertEqual((work['steps'], work['gradient_evaluations'], work['best_response_passes']),
                         (3, 3*len(self.items), 2*3*len(self.items)))
        self.assertEqual([r['step'] for r in trace], [0, 3])
        for a, b in zip(before, self.frozen.net.parameters()):              # free logits never touch the network
            self.assertTrue(torch.equal(a, b))
        _, work = G.fit('free', 'imitation', self.items, self.ctx, self.frozen, self.shared, 2, set())
        self.assertEqual(work['best_response_passes'], 0)


    def test_desaturated_start_floors_every_legal_action(self):
        # D1's control: the base policy mixed with 1% uniform; zero steps leave the start unchanged
        trace, _ = G.fit('free', 'imitation', self.items, self.ctx, self.frozen, self.shared, 0, set(), mix=.01)
        with torch.no_grad():
            base = self.shared.policies()
        kls = []
        for it, p in zip(self.items, base):
            legal = it['game'].legal
            start = (.99*p + .01*legal/legal.sum(1, keepdim=True))
            self.assertGreaterEqual(float(start[legal].min()), .01/3 - 1e-15)
            kls.append(float(G.kl(it['target'], start, legal)))
        self.assertEqual(trace[0]['step'], 0)
        self.assertAlmostEqual(trace[0]['fitted']['kl_mean'], float(np.mean(kls)), delta=1e-10)   # fit starts there


if __name__ == '__main__':
    unittest.main()
