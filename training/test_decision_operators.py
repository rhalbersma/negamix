"""Exact opponent plane and rare-action regression. BSL-1.0."""

import unittest

import numpy as np

from decision_cases import rare_game
from decision_operators import WitnessContext, strict_replacement
from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import best_responses, policy
from pinned_root_oracle import PinnedOracle
from probe_decision_operators import Proposer


class OperatorTest(unittest.TestCase):
    def test_feasible_upper_and_reply(self):
        for name in GAMES_ORDER:
            game=load_game(name)
            o=PinnedOracle(game)
            c=WitnessContext(game)
            rng=np.random.default_rng(42)
            rival=policy(rng.random((len(game.counts),game.data[-1])),game.counts)
            upper=c.upper(rival)
            foe=1-c.hero
            plan=np.ones(len(o.index[foe]))
            parents=game.data[7]
            for i in o.rows_by_seat[foe]:
                for a in range(game.counts[i]):
                    plan[o.index[foe][i,a]]=plan[o.index[foe][tuple(parents[i])]]*rival[i,a]
            for _ in range(2):
                p=policy(rng.random(rival.shape),game.counts)
                bound=o.support(o.payoff@plan,0,False,pinned=o.pins(p))
                self.assertAlmostEqual(bound,upper.value(p[o.rows]),places=9)
                self.assertLessEqual(o.solve(p).value,bound+2e-10)
            lower,_=c.loss_reply(rival)
            self.assertAlmostEqual(lower,-best_responses(rival,game.data)[1],places=11)

    def test_rare_blunder_repair(self):
        game,p=rare_game(.002)
        o=PinnedOracle(game)
        s=Proposer(game,p,'witness-bundle')
        _,_,lower,upper,accepted=s.step()
        self.assertTrue(accepted)
        self.assertTrue(strict_replacement(lower,upper))
        self.assertLess(o.loss(s.inc)[0],1e-10)
        np.testing.assert_array_equal(s.inc[0],p[0])


if __name__=='__main__':
    unittest.main()
