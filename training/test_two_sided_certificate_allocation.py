# SPDX-License-Identifier: BSL-1.0
from fractions import Fraction
import unittest

import numpy as np

from directional_strategic_certificate import CertificateRequest, Endpoint, FrontierInterval
from incremental_strategic_dp import Graph
from two_sided_certificate_allocation import active, choose


class TwoSidedTest(unittest.TestCase):
    def setUp(self):
        # The root can choose the precise path or a broad but inferior path.
        self.graph = Graph(np.array([[0,1,3],[1,3,4],[2,4,5]]),
                           np.array([-1,0,0,1,2]))
        self.gaps = np.zeros(5)
        self.live = {1:FrontierInterval(.125,.25,'fixture'),
                     2:FrontierInterval(-1.,1.,'fixture')}

    def endpoints(self,last_tie=False,clamp=True):
        endpoints = [Endpoint(self.graph,self.gaps,upper,clamp,last_tie) for upper in (False,True)]
        for endpoint in endpoints:
            endpoint.update({}, {0:FrontierInterval(-1.,1.,'outer')})
            endpoint.update({},self.live,0)
        return endpoints

    def test_irrelevant_broad_plan_and_decision_direction(self):
        lo,hi = self.endpoints()
        self.assertEqual(active(lo,self.live),{1})
        self.assertEqual(active(hi,self.live),{2})
        rows = [(1,.125,0,1),(2,2.,1,0)]
        self.assertEqual(choose(rows,.875,.001,'decision').direction,'reject')
        self.assertEqual(choose(rows,.875,.001,'decision').row,1)
        self.assertEqual(choose(rows,.001,.875,'decision').direction,'accept')
        self.assertEqual(choose(rows,.001,.875,'decision').row,2)
        self.assertEqual(choose(rows,.875,.001,'hybrid').row,2)
        algebraic = max(Fraction(3,16),Fraction(-1,4))
        self.assertLessEqual(Fraction(lo.values[0]),algebraic)
        self.assertGreaterEqual(Fraction(hi.values[0]),algebraic)
        for endpoint in (lo,hi):
            endpoint.update({4:-.25},{},2)
        self.assertEqual(active(hi,{1}),{1})
        for endpoint in (lo,hi):
            endpoint.update({3:.1875},{},1)
            self.assertEqual(Fraction(endpoint.values[0]),algebraic)
        self.assertEqual(CertificateRequest('toy',0,'a','b',.15).decide(.1875,.1875),'reject')
        self.assertEqual(CertificateRequest('toy',0,'a','b',.2).decide(.1875,.1875),'admit')

    def test_tied_plans_and_binding_retained_cap(self):
        self.live = {i:FrontierInterval(0.,2.,'fixture') for i in (1,2)}
        for last_tie in (False,True):
            lo,hi = self.endpoints(last_tie=last_tie)
            self.assertEqual(active(lo,self.live),{2 if last_tie else 1})
            self.assertEqual(active(hi,self.live),set())
            for endpoint in (lo,hi):
                endpoint.update({3:.125},{},1)
                endpoint.update({4:.25},{},2)
                self.assertEqual(Fraction(endpoint.values[0]),Fraction(1,4))

    def test_coordinated_endpoint_updates(self):
        lo,hi = self.endpoints(clamp=False)
        # Exact continuation insertions flip the upper plan. Lower values can
        # increase even at a row whose original lower influence was zero.
        for endpoint in (lo,hi):
            endpoint.update({3:.125},{},1)
            endpoint.update({4:.5},{},2)
            self.assertEqual(endpoint.values[0],.5)


if __name__ == '__main__':
    unittest.main()
