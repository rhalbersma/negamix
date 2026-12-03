# SPDX-License-Identifier: BSL-1.0
"""S8c streaming exact acceptance (cpp-ext StreamingCheck) against the pinned materialized check (Local.check).

For random continuation policies (Dirichlet rows, some rows pure) and random ranges with exact zeros, at boundary
states of Kuhn13, Leduc, LD6 and LP13: the streaming gap, typed best-response conditional values and counterfactual
masses equal the pinned exact check to 1e-12 (ranges rescaled by their maxima as the pinned check does), for both
streaming designs ('hold': histories of each public state on the path are held; 'replay': no histories are stored,
they are regenerated from the boundary's roots); a generator called once per expanded public state gives the
identical result and requests every continuation row exactly once. A range-conditioned network generator (the
policy head at each public state, at the reaches the replay computes there) gives exactly the gap of the pinned
check of the network's materialized reconstruction (S6), i.e. the continuation is generated on demand, not stored.
Deterministic, seconds.
"""

from pathlib import Path
import sys
import unittest

import numpy as np

from native_search import load

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
try:
    import negamix_ext_cpp as ext
    import negamix_search_ext as sx
except ImportError:
    ext = sx = None
CASES = (('kuhn13', 'd1'), ('leduc', 'd2'), ('leduc', 'd4'), ('ld6', 'd2'), ('ld6', 'd4'), ('lp13', 'd2'))


def policy(info, seed):
    g = np.random.default_rng(seed)
    p = np.zeros((len(info['counts']), info['width']))
    for i, c in enumerate(info['counts']):
        p[i, :c] = g.dirichlet(np.ones(c)) if g.random() > .2 else np.eye(c)[g.integers(c)]
    return p


@unittest.skipIf(ext is None, 'build cpp-ext first')
class Streaming(unittest.TestCase):
    def test_streaming_equals_the_pinned_check(self):
        ns = load()
        for name, horizon in CASES:
            module = sx if name == 'lp13' else ns
            game = ext.Game(name, 'procedural')
            info = game.info()
            p = policy(info, 1)
            local = module.Local(name, horizon)
            rows = {r['observation']: np.asarray(r['rows']) for r in local.rows()}
            states = module.Search(name, 'procedural', horizon, 'profile', blueprint=p).info()['boundary']
            g = np.random.default_rng(2)
            for b in states[:3]:
                o = int(b['observation'])
                r0, r1 = g.random(b['types'][0]), g.random(b['types'][1])
                r0[g.random(len(r0)) < .2] = 0.
                r0[0] = max(r0[0], .5)
                ref = local.check(o, r0, r1, np.ascontiguousarray(p[rows[o]]))
                s0, s1 = r0/r0.max(), r1/r1.max()
                for method in ('hold', 'replay'):
                    out = game.streaming_check(horizon, o, s0, s1, p, method)
                    self.assertAlmostEqual(out['gap'], ref['gap'], delta=1e-12, msg=(name, o, method))
                    for k in ('values0', 'values1', 'mass0', 'mass1'):
                        self.assertLess(np.abs(out[k] - ref[k]).max(), 1e-12, (name, o, k, method))
                calls = []
                gen = game.streaming_check(horizon, o, s0, s1, lambda ids: (calls.append(len(ids)), p[ids])[1], 'replay')
                self.assertEqual(gen['gap'], out['gap'])
                self.assertEqual(sum(calls), len(rows[o]))
                self.assertEqual(out['rows_generated'], len(rows[o]))
                self.assertGreater(out['peak_bytes'], 0)


if __name__ == '__main__':
    unittest.main()


@unittest.skipIf(ext is None, 'build cpp-ext first')
class NetworkOnDemand(unittest.TestCase):
    def test_network_generated_continuation_equals_the_materialized_reconstruction(self):
        from neural_boundary import FrozenNetwork
        ns = load()
        for name, path, horizon in (('kuhn', 'results/negamix-nnue/q3/R-E/kuhn-0/checkpoint.pt.gz', 'd1'),
                                    ('leduc', 'results/quantal-logspace/E-quantal-log-1024/leduc-0/checkpoint.pt.gz', 'd2')):
            net = FrozenNetwork(ROOT/path)
            g = net.game
            game = ext.Game(name, 'procedural')
            local = ns.Local(name, horizon)
            rows_of = [np.asarray(r['rows']) for r in local.rows()]
            boundary = {b['observation']: b for b in ns.Search(name, 'procedural', horizon, 'profile',
                        blueprint=policy(game.info(), 0)).info()['boundary']}
            width = game.info()['width']

            def generate(ids, obs, r0, r1):
                ranges = np.stack((r0, r1))[None, :, :net.T]*net.type_mask[obs][None]
                out = net.forward([obs], ranges)['policy'].numpy()[0]
                p = np.zeros((len(ids), width))
                for k, i in enumerate(ids):
                    p[k, :net.counts[i]] = out[g.seat[obs], g.row_rank[i], :net.counts[i]]
                return p
            for state, (o, b) in enumerate(list(boundary.items())[:3]):
                rng = np.random.default_rng(state)
                r0, r1 = rng.random(b['types'][0]) + .1, rng.random(b['types'][1]) + .1
                r0, r1 = r0/r0.max(), r1/r1.max()
                rec = net.reconstruct(boundary, [dict(state=state, observation=o, range0=r0, range1=r1)], rows_of)[0][0]
                ref = local.check(o, r0, r1, np.ascontiguousarray(rec))
                out = game.streaming_check(horizon, o, r0, r1, generate, 'replay-ranged')
                self.assertAlmostEqual(out['gap'], ref['gap'], delta=1e-12, msg=(name, o))
                self.assertEqual(out['rows_generated'], len(rows_of[state]))
