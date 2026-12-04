# SPDX-License-Identifier: BSL-1.0
import unittest

import numpy as np

from directional_strategic_certificate import CertificateRequest, Endpoint, FrontierInterval, evaluate
from incremental_strategic_dp import Graph


class SignedCertificateTest(unittest.TestCase):
    def setUp(self):
        # Rows 1 and 2 can coexist on action 1. Row 3 is exclusive.
        self.graph = Graph(np.array([[0,1,3],[1,3,4],[1,4,5],[2,5,6]]),
                           np.array([-1,0,0,1,2,3]))
        self.gaps = np.array([0.,.125,0.,0.,0.,0.])

    def test_signed_shared_margin_and_switch(self):
        d = Endpoint(self.graph,self.gaps,True)
        d.update({}, {0:FrontierInterval(-1,1,'root')})
        d.update({2:-.0625}, {i:FrontierInterval(0,.25,'leaf') for i in (1,2,3)},0)
        self.assertEqual(d.values[0],.375)
        d.update({3:.0625},{},1)
        self.assertEqual(d.values[0],.1875)
        d.update({4:.0625},{},2)
        self.assertEqual(d.values[0],.1875)
        self.assertEqual(d.influence(3),1)
        d.update({}, {},3)
        self.assertEqual(d.values[0],0.)
        d = Endpoint(self.graph,self.gaps,False)
        d.update({}, {0:FrontierInterval(-1,1,'root')})
        d.update({1:-.125,2:-.25},{},0)
        self.assertEqual(d.values[0],-.25)

    def test_tied_subgradients_and_strict_clamp(self):
        for last in (False,True):
            d = Endpoint(self.graph,np.zeros(6),True,last_tie=last)
            d.update({}, {0:FrontierInterval(-1,1,'root')})
            live = {i:FrontierInterval(0,0,'zero') for i in (1,2,3)}
            d.update({},live,0)
            self.assertEqual(d.influence(1),not last)
            self.assertEqual(d.influence(3),last)
            self.assertEqual(d.values[0],0.)
        root = Endpoint(self.graph,np.zeros(6),True)
        root.update({}, {0:FrontierInterval(-1,0,'tight')})
        root.update({}, {1:FrontierInterval(0,.25,'loose')},0)
        self.assertEqual(root.values[0],0.)
        self.assertEqual(root.influence(1),0)
        root.update({}, {},1)
        self.assertEqual(root.values[0],0.)

    def test_absolute_relative_and_independent_anchor_endpoints(self):
        relative = CertificateRequest('fixture',0,'a','b',0.)
        absolute = CertificateRequest('fixture',0,'a','b',1.,(.75,1.25))
        self.assertEqual(relative.decide(-.25,0.),'admit')
        self.assertEqual(absolute.decide(-.25,0.),'unresolved')
        self.assertEqual(absolute.decide(-.5,-.25),'admit')
        self.assertEqual(absolute.decide(.25,.5),'unresolved')
        self.assertEqual(absolute.decide(.5,.75),'reject')
        lo = Endpoint(self.graph,self.gaps,False)
        hi = Endpoint(self.graph,self.gaps,True)
        frontier = {0:FrontierInterval(-.5,.75,'fixture')}
        for d in (lo,hi):
            d.update({},frontier)
        snapshot = evaluate(relative,lo,hi,frontier,{0:2})
        self.assertEqual(snapshot.priority,{0:.625})


if __name__ == '__main__':
    unittest.main()
