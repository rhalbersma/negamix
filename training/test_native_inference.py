# SPDX-License-Identifier: BSL-1.0
"""Native C++ NNUE inference (cpp-ext NativeNNUE) against the verified NumPy incremental path and the full recompute.

Kuhn, Kuhn13 and Leduc checkpoints exported with this repository's training code (identical NegamixNNUE): incremental
accumulators, values and policies at every public state and range probe agree to 1e-12; the S0 driver records the
backend actually used. Performance-only path: no timing is claimed here. Deterministic, seconds.
"""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

import native_s0_driver as driver
from test_native_s0 import KUHN, LEDUC, ROOT, export, plan

sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
try:
    import negamix_ext_cpp
except ImportError:
    negamix_ext_cpp = None
KUHN13 = ROOT/'results'/'negamix-nnue'/'q3'/'E'/'kuhn13-0'/'checkpoint.pt.gz'


@unittest.skipIf(negamix_ext_cpp is None, 'build cpp-ext first')
class NativeInference(unittest.TestCase):
    def test_native_equals_numpy_and_reference(self):
        for checkpoint in (KUHN, KUHN13, LEDUC):
            with tempfile.TemporaryDirectory() as tmp:
                ex = export(checkpoint, ROOT/'training', tmp)
            cpp, numpy = driver.NativeIncrementalNNUE(ex), driver.IncrementalNNUE(ex)
            cross = driver.cross_parity(cpp, numpy, ex)
            for k, v in cross.items():
                self.assertLessEqual(v, 1e-12, (checkpoint.parent.name, k))
            ref = driver.parity(cpp, ex)
            for k in ('policy_max_abs', 'value_max_abs', 'incremental_accumulator_max_abs'):
                self.assertLessEqual(ref[k], 1e-12, (checkpoint.parent.name, k))
            self.assertEqual(cpp.updates, numpy.updates)
            # the belief head is not needed with explicit ranges, so the native model does not hold it
            self.assertEqual(cpp.native.parameter_bytes,
                             sum(v.nbytes for k, v in numpy.w.items() if not k.startswith('belief.')))

    def test_driver_records_the_backend_used(self):
        os.environ.setdefault('NEGAMIX_CONTROLLER_ROOT', str(ROOT))
        with tempfile.TemporaryDirectory() as tmp:
            path, _ = plan(tmp)
            config = Path(tmp)/'config.json'
            config.write_text(json.dumps(dict(contract=dict(inference_backend='cpp'))))
            os.environ['NEGAMIX_S0_CONFIG'] = str(config)
            try:
                result = driver.run(path, Path(tmp)/'result.json')
            finally:
                del os.environ['NEGAMIX_S0_CONFIG']
        self.assertTrue(result['inference']['native_cpp'])
        self.assertEqual(result['inference']['path'], 'cpp-float64-incremental')
        for p in result['parity']['per_seed']:
            self.assertLessEqual(max(p['cpp_vs_numpy'].values()), 1e-12)


if __name__ == '__main__':
    unittest.main()
