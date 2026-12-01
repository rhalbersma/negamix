"""Differential checks against independent full map assembly. BSL-1.0."""

import unittest
import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import best_responses,policy
from negamix_boundary import local_map,realization,response
from negamix_commitment import reuse_witness,witness
from negamix_incremental_search import IncrementalSearch
from run_generic_negamix import assumptions


class CacheTest(unittest.TestCase):
    def test_differential_reconstruction(self):
        rng=np.random.default_rng(42)
        for name in GAMES_ORDER:
            game=load_game(name)
            p=policy(rng.random((len(game.counts),game.data[-1])),game.counts)
            s=IncrementalSearch(game,p,directions=False)
            for obs in [-1,*range(len(game.observations))]:
                f=s.public.forest(obs)
                for depth in (1,2):
                    layout=s.layout(f,depth)
                    for hero in (0,1):
                        old,hit,invalid=s.books.acquire(f,layout,depth,p,hero)
                        self.assertFalse(hit or invalid)
                        fresh,_,_=s.books.acquire(f,layout,depth,p,hero)
                        self.assertIs(fresh,old)
                        for updated in (False,True,False):
                            new=p.copy()
                            if updated and old.fixed_infos.size:
                                i=old.fixed_infos[len(old.fixed_infos)//2]
                                new[i,:game.counts[i]]=rng.dirichlet(np.ones(game.counts[i]))
                            built,_,_=s.books.acquire(f,layout,depth,new,hero)
                            expected=local_map(s.public,f,layout[3],new,hero)
                            np.testing.assert_allclose((built.payoff-expected.payoff).data,
                                                       0.,atol=2e-15,rtol=0.)
                            x=s.public.ancestor_reach(new,built.hero_keys)
                            z=realization(s.public,built,new,x)
                            np.testing.assert_allclose(response(s.public,built,z)[0],
                                                       response(s.public,expected,z)[0],
                                                       atol=2e-15,rtol=0.)

    def test_eviction_and_nash_with_combination(self):
        for name in GAMES_ORDER:
            game=load_game(name)
            for _,p in assumptions(game,name):
                s=IncrementalSearch(game,p,cache_capacity=2)
                root=s.public.forest(-1)
                b,m,*_=s.inherit(root,1,0)
                saved=witness(m,p,b,b.caps)
                s.inherit(root,2,0)
                s.inherit(root,2,1)
                refreshed,copy,*_=s.inherit(root,1,0)
                self.assertIsNot(copy,m)
                np.testing.assert_array_equal(reuse_witness(s.public,copy,p,p,refreshed,saved),b.caps)
                np.testing.assert_array_equal(s.incumbent,p)
                for k in (2,4):
                    prev=best_responses(s.incumbent,game.data)
                    result=s.run(2,k)
                    actual=best_responses(result,game.data)
                    np.testing.assert_array_less(actual-3e-13,prev)
                self.assertLess(max(0.,actual.sum()),2e-12)
                state=s.raw.copy()
                saved=s.incumbent.copy()
                s.discard_computation()
                self.assertFalse(s.books.cached)
                self.assertEqual(list(s.raw),list(state))
                np.testing.assert_array_equal(s.incumbent,saved)


if __name__=='__main__':
    unittest.main()
