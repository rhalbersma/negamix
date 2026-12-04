# SPDX-License-Identifier: BSL-1.0
"""ReBeL game semantics and exact adapter regression tests."""

import unittest

import numpy as np

from ld4_reference import reference
from ld6 import LiarDiceRules


class Rules(unittest.TestCase):
    def test_rebel_bid_challenge_and_private_deal(self):
        game = LiarDiceRules(4, fixed_deal=True)
        deals = list(game.edges(game.root))
        self.assertEqual(len(deals),16)
        self.assertEqual({p for p,_ in deals},{1/16})
        for _,start in deals:
            self.assertEqual(start.actor,0)
            self.assertEqual(len(list(game.edges(start))),8)
            for bid,(_,bid_state) in enumerate(game.edges(start)):
                self.assertEqual(bid_state.actor,1)
                self.assertEqual(bid_state.public,(bid+1,))
                responses = list(game.edges(bid_state))
                self.assertEqual(len(responses),8-bid)
                self.assertTrue(all(s.cards==start.cards for _,s in responses))
                for _,raise_state in responses[:-1]:
                    self.assertGreater(raise_state.public[-1],bid+1)
                _,challenge = responses[-1]
                self.assertEqual(challenge.actor,-1)
                quantity,face = divmod(bid,4)
                correct = sum(d[0]==face+1 or d[0]==4 for d in start.cards)>=quantity+1
                self.assertEqual(challenge.payoff,1. if correct else -1.)

    def test_independent_lp_and_regression_counts(self):
        result,sigma = reference()
        self.assertEqual(result['histories'],8177)
        self.assertEqual(result['public_states'],256)
        self.assertEqual(result['infosets'],[512,512])
        self.assertEqual(result['sequences'],[1021,1021])
        self.assertEqual(result['lp_values'],[.0625,-.0625])
        np.testing.assert_allclose(sigma.sum(1),1.,atol=1.e-14,rtol=0.)
