"""Inference and checkpoint interface. BSL-1.0."""

from pathlib import Path
import gzip
import json
import tempfile
import unittest

import numpy as np
import torch

from negamix_interface import Negamix, checkpoint_metadata

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT/'results/quantal-logspace/E-quantal-log-1024/leduc-0/checkpoint.pt.gz'


class Interface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.nx = Negamix.load(REFERENCE)

    def test_reported_exploitability_is_reproduced(self):
        progress = checkpoint_metadata(REFERENCE)['progress']
        for context, key in (('learned', 'deployed_learned'), ('own', 'deployed_own'), ('teacher', 'deployed_snapshot')):
            self.assertAlmostEqual(self.nx.exploitability(context), progress[key], delta=1e-15)
        self.assertAlmostEqual(self.nx.exploitability('learned', perturbed=False), progress['deployed_learned_untrembled'],
                               delta=1e-15)

    def test_infer_shapes_and_conventions(self):
        out = self.nx.infer()
        g = self.nx.game
        n, t, a = len(g.seat), g.channels, g.width
        self.assertEqual(out['joint'].shape, (n, t, t))
        self.assertEqual(out['policy'].shape, (n, 2, t, a))
        np.testing.assert_allclose(out['policy_rows'].sum(1), 1., rtol=1e-12)
        exact = self.nx.teacher().ranges
        override = self.nx.infer(ranges=exact)
        self.assertFalse(np.allclose(override['values'], out['values']))   # the context matters

    def test_checkpoint_round_trip_and_topology_portability(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'copy.pt.gz'
            self.nx.save(path)
            again = Negamix.load(path)
            for k, v in self.nx.net.state_dict().items():
                self.assertTrue(torch.equal(v, again.net.state_dict()[k]))
            procedural = Negamix.load(path, topology='procedural')
            self.assertEqual(procedural.exploitability('learned'), self.nx.exploitability('learned'))
            np.testing.assert_array_equal(procedural.infer()['joint'], self.nx.infer()['joint'])


if __name__ == '__main__':
    unittest.main()
