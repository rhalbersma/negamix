# SPDX-License-Identifier: BSL-1.0
"""Tests of window, rollback and lineage contracts."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from unified_calibration import CONTEXTS, Config, calibrate, proposal_scale, realization_mix, streak


class Emulator:
    def __init__(self, seed, config):
        self.adam = 0
        self.phase = None

    def enter(self, phase):
        self.phase = phase

    def fit(self):
        self.adam += 128
        return dict(accepted=True, adam=self.adam)

    def save(self, path):
        path.write_text(json.dumps((self.adam,self.phase)))

    def restore(self, path):
        self.adam,self.phase = json.loads(path.read_text())


def observe(_):
    return dict.fromkeys(CONTEXTS, 0.0009)


class TestContracts(unittest.TestCase):
    def test_strict_window_and_failure_context(self):
        rows=[dict(fit=i,adam=128*i,accepted=True,scores=observe(None)) for i in range(1,33)]
        self.assertIsNone(streak(rows[1:],CONTEXTS,.001,128))
        self.assertIsNotNone(streak(rows,CONTEXTS,.001,128))
        rows[10]['scores']['autonomous_learned']=.001
        self.assertIsNone(streak(rows,CONTEXTS,.001,128))
        rows[10]['scores']=observe(None)
        rows[11]['adam']+=1
        self.assertIsNone(streak(rows,CONTEXTS,.001,128))

    def test_pair_resume_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            c=Config(max_fits=32)
            x=calibrate(Emulator,d,{'version':1},.001,observe,c,'B')
            self.assertEqual(list(x['phases']),list('AB'))
            y=calibrate(Emulator,d,{'version':1},.001,observe,c)
            self.assertTrue(all(v['status']=='Certified' for v in y['phases'].values()))
            self.assertEqual(y['phases']['E']['seeds']['0'][-1]['adam'],5*32*128)
            with self.assertRaises(ValueError):
                calibrate(Emulator,d,{'version':2},.001,observe,c)
            path=Path(d)/y['phases']['E']['seeds']['0'][-1]['checkpoint']
            path.write_text('broken')
            with self.assertRaises(ValueError):
                calibrate(Emulator,d,{'version':1},.001,observe,c)

    def test_tv_limit(self):
        a,b=np.array([[.25,.75]]),np.array([[.75,.25]])
        self.assertEqual(proposal_scale(a,a,.001),1.)
        self.assertAlmostEqual(proposal_scale(a,b,.001),.002)

    def test_observer_miss_stops_progression(self):
        with tempfile.TemporaryDirectory() as d:
            observer=lambda _:dict.fromkeys(CONTEXTS,.01)
            result=calibrate(Emulator,d,{},.001,observer,Config(max_fits=32))
            self.assertEqual(list(result['phases']),['A'])
            self.assertEqual(result['phases']['A']['status'],'Failed gate')

    def test_realization_mix_and_zero_reach(self):
        first=np.array([[1.,0.],[.9,.1],[.6,.4]])
        second=np.array([[0.,1.],[.1,.9],[.6,.4]])
        rows,plan=realization_mix(first,second,[(-1,-1),(0,0),(0,1)],.5)
        np.testing.assert_allclose(rows,[[.5,.5],[.9,.1],[.6,.4]])
        np.testing.assert_allclose(plan,[[.5,.5],[.45,.05],[.3,.2]])
        rows,plan=realization_mix(first,second,[(-1,-1),(0,0),(0,1)],0.)
        np.testing.assert_array_equal(rows,first)
        np.testing.assert_array_equal(plan[2],[0.,0.])
