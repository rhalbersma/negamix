# SPDX-License-Identifier: BSL-1.0
"""Parity of the native neural provider (extension 0.2.0) with the PyTorch and NumPy incremental paths.

Smoke inputs only, not experiments: KP3, KP13 and LP3 checkpoints of this repository (S6), a few outer rounds of the
S6 neural-check search (fixed S4 rule, tau = 1e-2). Needs cpp-ext/build (negamix_search_ext).

* reconstruction: on every query the search actually issued, the native continuation policy and typed values equal
  FrozenNetwork.reconstruct with the PyTorch forward and with the NumPy incremental forward (native_s0_driver
  IncrementalNNUE) to 1e-12;
* accumulators: the native incremental accumulators equal the PyTorch full recompute to 1e-12;
* search: a search with the native provider reproduces the search with the Python provider (same deployed profile
  to 1e-12, identical integer work counters), and the native provider is the one called on every seat update.
"""

import json
import unittest

import numpy as np
import torch

import native_provider
from native_s0_driver import IncrementalNNUE
from neural_boundary import FrozenNetwork, Provider

CASES = {
    'kuhn': ('../results/negamix-nnue/q3/R-E/kuhn-0/checkpoint.pt.gz', 'd1', 256, 16, 6),
    'kuhn13': ('../results/negamix-nnue/q3/E/kuhn13-0/checkpoint.pt.gz', 'd1', 256, 16, 6),
    'leduc': ('../results/quantal-logspace/E-quantal-log-1024/leduc-0/checkpoint.pt.gz', 'round', 256, 16, 2),
}
TOL = 1e-12


def search_for(ns, game, horizon, iterations, check):
    adaptive = dict(rule=0, low=check, check=check, tolerance=1e-2, commitments=True, neural=True, forget=True)
    return ns.Search(game, 'materialized', horizon, 'nested', nested_iterations=iterations, adaptive=adaptive)


def numpy_network(path):
    """FrozenNetwork whose forward is the S0 driver's NumPy incremental NNUE (the verified certification path)."""
    net = FrozenNetwork(path)
    g = net.game
    sd = {k: v.detach().double().numpy() for k, v in net.net.state_dict().items()}
    width = sd['shared.weight'].shape[0]
    joint = sd['strategic.weight'].shape[1] == width + 2*net.T + net.T*net.T
    export = {'meta': json.dumps(dict(types=net.T, actions=net.A, joint_input=bool(joint),
                                      independent_chance=net.factors is not None)),
              'weight_names': np.array(sorted(sd)), 'feature_indices': g.features.indices.numpy(),
              'feature_offsets': g.features.offsets.numpy(), 'parent': g.parent, 'depth': g.depth}
    export.update({f'w:{k}': v for k, v in sd.items()})
    model = IncrementalNNUE(export)

    def forward(obs, ranges):
        obs = np.asarray(obs)
        compat = tuple(c[obs] for c in net.factors) if net.factors is not None else g.chance[obs]
        v, p = model.forward(obs, np.asarray(ranges), compat, net.type_mask[obs], g.legal[obs])
        net.forwards += 1
        net.states_evaluated += len(obs)
        return dict(values=torch.from_numpy(v), policy=torch.from_numpy(p))
    net.forward = forward
    return net


class Recorder:
    """A Python provider that records every query and its outputs."""

    def __init__(self, network, search):
        self.inner = Provider(network, search)
        self.log = []

    def __call__(self, queries):
        out = self.inner(queries)
        self.log.append(([dict(q) for q in queries], out))
        return out


class NativeProviderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = native_provider.load_module()

    def test_extension_version(self):
        self.assertEqual(self.ns.extension_version, '0.2.0')

    def test_reconstruction_parity_against_pytorch_and_numpy(self):
        for game, (path, horizon, iterations, check, rounds) in CASES.items():
            with self.subTest(game=game):
                torch_net = FrozenNetwork(path)
                search = search_for(self.ns, game, horizon, iterations, check)
                recorder = Recorder(torch_net, search)
                search.set_neural(recorder)
                search.advance(rounds)
                self.assertGreater(len(recorder.log), 0)
                native = native_provider.from_frozen(torch_net, self.ns)
                numpy_net = numpy_network(path)
                layout = native_provider.layouts(search)
                rows_of = [np.asarray(r) for r in search.continuation_rows()]
                boundary = {b['observation']: b for b in search.info()['boundary']}
                worst = dict(torch=0., numpy=0.)
                for queries, reference in recorder.log:
                    items = []
                    for q in queries:
                        lay = layout[q['state']]
                        self.assertEqual(lay['observation'], q['observation'])
                        items.append(dict(lay, range0=q['range0'], range1=q['range1']))
                    mine = native.reconstruct(items)
                    ref_numpy = numpy_net.reconstruct(boundary, queries, rows_of)
                    for (p, v0, v1), (tp, t0, t1), (np_, n0, n1) in zip(mine, reference, ref_numpy):
                        worst['torch'] = max(worst['torch'], np.abs(p - tp).max(), np.abs(v0 - t0).max(),
                                             np.abs(v1 - t1).max())
                        worst['numpy'] = max(worst['numpy'], np.abs(p - np_).max(), np.abs(v0 - n0).max(),
                                             np.abs(v1 - n1).max())
                self.assertLessEqual(worst['torch'], TOL, worst)
                self.assertLessEqual(worst['numpy'], TOL, worst)

    def test_accumulators_against_full_recompute(self):
        for game, (path, *_rest) in CASES.items():
            with self.subTest(game=game):
                net = FrozenNetwork(path)
                g = net.game
                with torch.no_grad():
                    full = (net.net.transform(g.features.indices, g.features.offsets) + net.net.transform_bias)
                native = native_provider.from_frozen(net, self.ns)
                mine = native.accumulators().reshape(full.shape)
                self.assertLessEqual(np.abs(mine - full.double().numpy()).max(), TOL)
                self.assertEqual(native.parameter_bytes, sum(v.numel()*8 for k, v in net.net.state_dict().items()
                                                             if not k.startswith('belief')))

    def test_search_with_native_provider_reproduces_the_python_provider(self):
        for game, (path, horizon, iterations, check, rounds) in CASES.items():
            with self.subTest(game=game):
                net = FrozenNetwork(path)
                python_search = search_for(self.ns, game, horizon, iterations, check)
                python_search.set_neural(Provider(net, python_search))
                python_search.advance(rounds)
                native_search = search_for(self.ns, game, horizon, iterations, check)
                native = native_provider.from_frozen(net, self.ns)
                native_search.set_native_neural(native)
                native_search.advance(rounds)
                a, b = python_search.stitch_accumulated(), native_search.stitch_accumulated()
                self.assertLessEqual(np.abs(np.asarray(a) - np.asarray(b)).max(), TOL)
                wa, wb = python_search.work(), native_search.work()
                for key in ('histories', 'nested_histories', 'provisional_histories', 'continuation_histories',
                            'rows_updated', 'nested_rows_updated', 'neural_calls', 'neural_queries',
                            'neural_candidates', 'neural_accepted'):
                    self.assertEqual(wa[key], wb[key], key)
                counters = native.counters()
                self.assertEqual(counters['calls'], wb['neural_calls'])
                self.assertEqual(counters['queries'], wb['neural_queries'])
                self.assertEqual(counters['states_evaluated'], net.states_evaluated)
                self.assertGreater(counters['inference_ns'], 0)
                self.assertLessEqual(counters['inference_ns'], counters['total_ns'])

    def test_clear_and_refusals(self):
        path, horizon, iterations, check, _ = CASES['kuhn']
        net = FrozenNetwork(path)
        search = search_for(self.ns, 'kuhn', horizon, iterations, check)
        native = native_provider.from_frozen(net, self.ns)
        search.set_native_neural(native)
        search.clear_native_neural()
        with self.assertRaises(Exception):          # neural mode with no provider is refused by the pinned engine
            search.advance(1)
        profile = self.ns.Search('kuhn', 'materialized', 'd1', 'profile')
        with self.assertRaises(Exception):          # only the nested boundary takes a provider
            profile.set_native_neural(native)
        with self.assertRaises(ValueError):
            native_provider.from_export({'meta': json.dumps(dict(cfg=dict(game='ld6')))}, self.ns)


if __name__ == '__main__':
    unittest.main()
