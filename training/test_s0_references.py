# SPDX-License-Identifier: BSL-1.0
"""LP13 and Mia at the S0 adapter interface against independently produced references (#105, Codex's answer 6).

Fixtures: results/native-s0/references/ (verbatim copies, provenance in PROVENANCE.txt).
  LP13  #103 (research/lp13-reference f94731b): the sequence-form LP equilibrium with its best-response bracket and the
        PDCFR+ state after 4,096 rounds with its exploitability trace, from training/generic_leduc_games.py and
        training/leduc_rank_reference.py. Checked: the semantic row/action mapping through the driver's own identity
        check (`native_identity`: information sets as (public state, channel), action counts, seats), and the chart's
        utility scale (BB, 1 BB = 2 chips) through exact best responses of the reference profiles.
  Mia   #93 G1 (research/mia-local-games 7af504e): training/mia.py's LP equilibrium and its exact START interval;
        #97 G2 (research/mia-autonomous-neural ff5799b): the BH bottom-up profile after 8,192 rounds and its
        independently evaluated security interval. Checked: the turn-DAG mapping (reduced roller/receiver strategies
        onto the perfect-recall turns, continuation convention) and the exact cash utilities (ordinary claims 0.5,
        Mia 1 cash unit; 1 BB = 0.5 cash units).
The extension modules (cpp-ext/build) are required; the tests skip without them.
"""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

import native_s0_driver as driver

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT/'results'/'native-s0'/'references'
sys.path.insert(0, str(ROOT/'cpp-ext'/'build'))
try:
    import negamix_search_ext
    import negamix_ext_cpp
except ImportError:
    negamix_search_ext = negamix_ext_cpp = None


@unittest.skipUnless(negamix_search_ext, 'needs the extension build (cpp-ext/build)')
class LP13Reference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eq = dict(np.load(REF/'lp13'/'equilibrium.npz'))
        cls.pd = dict(np.load(REF/'lp13'/'pdcfr+.npz'))
        cls.ref = json.loads((REF/'lp13'/'reference.json').read_text())

    def export_view(self, groups, counts, seats):
        """The chart fields the driver's identity check reads, built from the reference's own row layout."""
        n_obs = int(groups[:, 0].max()) + 1
        seat = np.full(n_obs, -1)
        seat[groups[:, 0]] = seats
        return dict(row_obs=groups[:, 0], row_rank=groups[:, 1], counts=counts, seat=seat)

    def test_semantic_row_and_action_mapping_at_the_adapter_interface(self):
        g, c, s = self.pd['groups'], self.pd['counts'], self.pd['seats']
        self.assertTrue(np.array_equal(g, self.eq['groups']))
        driver.native_identity(negamix_search_ext, 'lp13', self.export_view(g, c, s))     # must not refuse
        swapped = g.copy()
        swapped[[0, 1], 1] = swapped[[1, 0], 1] + 1                                         # a changed channel
        for bad in (self.export_view(swapped, c, s), self.export_view(g, np.roll(c, 1), s)):
            with self.assertRaisesRegex(driver.Refusal, 'information sets differ'):
                driver.native_identity(negamix_search_ext, 'lp13', bad)
        info = negamix_search_ext.game_info('lp13')
        self.assertEqual((len(info['counts']), int(info['observations'])),
                         (self.ref['infosets'], self.ref['public_states']))

    def test_chart_utility_scale_matches_the_reference(self):
        br = negamix_search_ext.best_responses('lp13', np.ascontiguousarray(self.eq['policy']))
        np.testing.assert_allclose(br, self.ref['lp']['game_br'], rtol=0., atol=1e-12)     # BB, as #103 reports
        lower, upper = float(self.eq['lower']), float(self.eq['upper'])
        self.assertLessEqual(-br[1], upper + 1e-12)
        self.assertGreaterEqual(br[0], lower - 1e-12)
        last = self.ref['traces']['pdcfr+'][-1]
        self.assertEqual(int(self.pd['iteration']), last['rounds'])
        for key, profile in (('average', 'deployed'), ('current', 'current')):
            mine = negamix_search_ext.exploit('lp13', np.ascontiguousarray(self.pd[profile]))
            self.assertAlmostEqual(mine, last[key], delta=1e-12*max(1., abs(last[key])) + 1e-15, msg=key)


def reduced(path):
    """{(previous, throws): (roller [n, 21, claims + 1], receiver [n, claims])} from a #93/#97 profile archive."""
    data = np.load(path)
    out = {}
    for key in data.files:
        c, n, role = key.split('_')
        out.setdefault((int(c), int(n)), {})[role] = data[key]
    return {k: (v['roller'], v['receiver']) for k, v in out.items()}


@unittest.skipUnless(negamix_ext_cpp, 'needs the extension build (cpp-ext/build)')
class MiaReference(unittest.TestCase):
    def test_g1_lp_equilibrium_interval_in_cash_units(self):
        import mia_parity
        profile = reduced(REF/'mia'/'g1-lp-policy.npz')
        self.assertEqual(set(profile), set(mia_parity.states()))                          # the 61-key turn DAG
        lower, upper, value = mia_parity.interval(profile)
        ref = json.loads((REF/'mia'/'g1-lp.json').read_text())
        start = mia_parity.START
        np.testing.assert_allclose([lower[start], upper[start]], ref['float_interval'], rtol=0., atol=1e-12)
        self.assertAlmostEqual(value[start], ref['value'], delta=1e-12)

    def test_g2_bottom_up_bh_interval_in_cash_units(self):
        import mia_parity
        lower, upper, _ = mia_parity.interval(reduced(REF/'mia'/'g2-bottom-up-bh.npz'))
        rows = [json.loads(line) for line in (REF/'mia'/'g2-tabular.jsonl').read_text().splitlines() if line.strip()]
        row = next(r for r in rows if (r['schedule'], r['method'], r['rounds']) == ('bh', 'bottom-up', 8192))
        start = mia_parity.START
        np.testing.assert_allclose([lower[start], upper[start]], row['average_security_interval'], rtol=0., atol=1e-12)
        self.assertAlmostEqual((upper[start] - lower[start])/2, row['average_exploit'], delta=1e-12)

    def test_stakes(self):
        self.assertEqual((driver.STAKES['ordinary_cash_units'], driver.STAKES['mia_cash_units'],
                          driver.STAKES['bb_in_cash_units']), (.5, 1., .5))
        import mia_parity
        self.assertEqual(mia_parity.TOP, 20)                                               # Mia is the top claim


if __name__ == '__main__':
    unittest.main()
