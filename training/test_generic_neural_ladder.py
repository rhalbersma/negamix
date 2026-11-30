"""Independent structural gates for the generic neural ladder. SPDX-License-Identifier: BSL-1.0."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_ladder_run import trial
from generic_neural_cfr import advance, deploy, export_limits, features, fit, initial, readout, unpack
from generic_neural_tree import best_responses, evaluate, forward, strategic_step
from kuhn_ladder import OWNERS, tree as kuhn_tree
from matrix_ladder import GAMES
from strategic_acceleration import GameChart
from tabular_leduc import best_response, critic, ranges_for


def policies(game):
    rng = np.random.default_rng(42)
    random = np.zeros((len(game.counts),game.data[-1]))
    for i, count in enumerate(game.counts):
        random[i,:count] = rng.dirichlet(np.ones(count))
    boundary = random.copy()
    boundary[::2] = 0.
    boundary[::2,0] = 1.
    boundary[0,0] -= 1e-14
    boundary[0,1] += 1e-14
    return random, boundary


class Verification(unittest.TestCase):
    def test_game_semantics(self):
        for name in GAMES_ORDER:
            with self.subTest(game=name):
                game = load_game(name)
                for p in policies(game):
                    reach = forward(p, game.data)
                    replies = best_responses(p,game.data)
                    if name in GAMES:
                        matrix = GAMES[name]
                        size = len(matrix)
                        q0 = matrix @ p[1,:size]
                        q1 = -(matrix.T @ p[0,:size])
                        np.testing.assert_allclose(replies,[max(q0),max(q1)],atol=2e-15)
                        for seat, q in enumerate((q0,q1)):
                            ours,_ = evaluate(p,reach,game.data,seat)
                            np.testing.assert_allclose(ours[seat,:size],q,atol=2e-15)
                    elif name == 'kuhn':
                        packed = np.zeros((4,3))
                        for i,(h,r) in enumerate(game.groups):
                            packed[h,r] = p[i,1]
                        reference = kuhn_tree(packed)[0]
                        for seat in (0,1):
                            q,_ = evaluate(p,reach,game.data,seat)
                            rows = np.flatnonzero(game.seats==seat)
                            np.testing.assert_allclose(q[rows],reference[tuple(game.groups[rows].T)],atol=2e-15)
                            pure = []
                            for bits in product((0.,1.),repeat=len(rows)):
                                potential = packed.copy()
                                potential[tuple(game.groups[rows].T)] = bits
                                pure.append((1-2*seat)*kuhn_tree(potential)[-1])
                            self.assertAlmostEqual(replies[seat],max(pure),places=14)
                    else:
                        chart = GameChart('leduc',include_face=False)
                        full = np.zeros_like(chart.neutral_tree)
                        for i,(g,r) in enumerate(game.groups):
                            full[chart.game.ids[g],r,:p.shape[1]] = p[i]
                        x,y = chart.realization(full[chart.game.ids].reshape(chart.neutral.shape))
                        expected = [best_response(chart.rows[0],chart.matrix@y)/2.,
                                    best_response(chart.rows[1],-(chart.transpose@x))/2.]
                        np.testing.assert_allclose(replies,expected,atol=2e-14)
                        conditional = critic(full,*chart.tree,chart.game.term,chart.deck)
                        ranges = ranges_for(full,*chart.tree)
                        masses = np.zeros(len(game.counts))
                        for i,(g,r) in enumerate(game.groups):
                            h, seat = chart.game.ids[g], game.seats[i]
                            deck = chart.deck[h,r] if seat == 0 else chart.deck[h,:,r]
                            masses[i] = deck @ ranges[h,1-seat]
                        for seat in (0,1):
                            q, value = evaluate(p,reach,game.data,seat)
                            rows = np.flatnonzero(game.seats==seat)
                            gr = game.groups[rows]
                            reference = conditional[chart.game.ids[gr[:,0]],gr[:,1],:p.shape[1]]
                            np.testing.assert_allclose(q[rows],reference*masses[rows,None],atol=2e-14)
                            self.assertAlmostEqual(value,float(x @ (chart.matrix@y))/2.,places=14)

    def test_signed_step(self):
        p = np.array([[.25,.75]])
        q = np.array([[0.,2.]])
        r = np.array([[-2.,2.]])
        strategic_step(r,p,q,np.array([2]),np.array([0]),0,True,.8,.2)
        np.testing.assert_allclose(r,[[-.7,2.]])
        strategic_step(r,p,q,np.array([2]),np.array([0]),0,False,1.,1.)
        np.testing.assert_allclose(r,[[0.,2.5]])

    def test_matched_neural_and_resume(self):
        for name in GAMES_ORDER:
            game = load_game(name)
            _,_,design,inverse,_ = features(game.observations,42)
            for discounted in (False,True):
                args = (discounted,1.5,.5,2 if discounted else 1,42,0,0.,2e-13)
                begin = [initial(game,is_neural,design,inverse,42,name in GAMES_ORDER[:3])
                         for is_neural in (False,True)]
                for stop in (1,2,12):
                    t = advance(*begin[0],game.data,game.groups,design,inverse,False,0,stop,*args)
                    n = advance(*begin[1],game.data,game.groups,design,inverse,True,0,stop,*args)
                    for i in (0,1):
                        decoded = unpack(design@n[i],game.groups,game.counts,game.data[-1],2e-13)
                        np.testing.assert_allclose(t[i],decoded,atol=1e-10,rtol=0.)
                state = advance(*begin[1],game.data,game.groups,design,inverse,True,0,6,*args)
                resumed = advance(*state[:2],game.data,game.groups,design,inverse,True,6,12,*args)
                np.testing.assert_array_equal(n[0],resumed[0])
                np.testing.assert_array_equal(n[1],resumed[1])

    def test_positive_part_and_zero(self):
        game = load_game('pennies')
        _,_,design,inverse,_ = features(game.observations,43)
        src = np.array([[-1.,4.e-16],[3.,-4.]])
        weights = fit(src,game.groups,design,inverse,2)[0]
        np.testing.assert_allclose(readout(game,weights,design,True,2e-13),[[.5,.5],[1.,0.]])
        decoded = unpack(design@weights,game.groups,game.counts,2,2e-13)
        np.testing.assert_allclose(decoded,[[-1.,0.],[3.,-4.]],atol=1e-14)


    def test_direct_deployment(self):
        for name in GAMES_ORDER:
            game = load_game(name)
            transform,bias,design,inverse,_ = features(game.observations,43)
            rng = np.random.default_rng(42)
            target = rng.normal(size=(len(game.counts),game.data[-1]))
            cols = (game.groups[:,1].max()+1)*game.data[-1]
            weights = fit(target, game.groups, design, inverse, cols)[0]
            cut = export_limits(game,design,weights,guard=2e-13)[0]
            reference = readout(game,weights,design,True,2e-13)
            for i,(group,channel) in enumerate(game.groups):
                count = game.counts[i]
                p = deploy(game.observations[group],channel,count,game.data[-1],
                           transform,bias,weights,cut)
                np.testing.assert_allclose(p,reference[i,:count],atol=2e-14)


    def test_disk_resume_off_cadence(self):
        with TemporaryDirectory() as path:
            path = Path(path)
            split, whole = path/'split', path/'whole'
            split.mkdir()
            whole.mkdir()
            game = load_game('pennies')
            config = (game, 'pennies', 'dcfr', True, 43)
            trial(*config, 1450, split)
            name = 'pennies-dcfr-neural-s43.npz'
            resumed = trial(*config, 3000, split, resume=split/name)
            direct = trial(*config, 3000, whole)
            with np.load(split/name) as a, np.load(whole/name) as b:
                for key in ('regret','average','w','b','readout_cutoff'):
                    np.testing.assert_array_equal(a[key],b[key])
            scheduled = [r for r in resumed['records'] if r['step']%1000 == 0]
            self.assertEqual([r['step'] for r in scheduled],[0,1000,2000,3000])
            self.assertEqual([r['average_micro'] for r in scheduled],
                             [r['average_micro'] for r in direct['records']])


if __name__ == '__main__':
    unittest.main()
