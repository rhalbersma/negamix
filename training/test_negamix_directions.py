"""Binding-cap and independent global response controls. BSL-1.0."""

import unittest
import numpy as np

from generic_neural_tree import Node,compile_tree,best_responses
from negamix_directions import coordinated,blocked_ray
from negamix_nested import NestedSearch
from negamix_nested_oracle import entry_lp
from test_generic_negamix import options


class DirectionTest(unittest.TestCase):
    def test_coordinated_cancellation(self):
        payoff=np.array([[1.,-1.],[-2.,1.]])
        def entry(e,h):
            child=Node(0,options(Node(-1,payoff=0.),Node(-1,payoff=-payoff[e,h])),
                       info=('hero',h),observation=1,channel=h)
            return Node(1,options(child,Node(-1,payoff=0.)),info=('rival',e),
                        observation=0,channel=e)
        game=compile_tree(Node(-2,tuple((.25,entry(e,h)) for e in range(2) for h in range(2))),
                          np.eye(2),1.)
        p=np.tile([1.,0.],(len(game.counts),1))
        s=NestedSearch(game,p)
        f=s.public.forest(1)
        b,m,*_=s.inherit(f,1,0)
        raw=p.copy()
        raw[m.hero_infos[0]]=[0.,1.]
        self.assertTrue(blocked_ray(s.public,m,p,raw,b))
        out,values,work=coordinated(s.public,m,p,raw,b)
        self.assertGreater(work.lp_calls,0)
        self.assertLess(float(sum(values)),-.24)
        self.assertAlmostEqual(entry_lp(s.public,m,b)['value'],sum(values),places=13)
        np.testing.assert_array_less(best_responses(out,game.data)-1e-14,
                                     best_responses(p,game.data))


if __name__=='__main__':
    unittest.main()
