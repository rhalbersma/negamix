"""Independent pure-policy checks for the convergence ladder. BSL-1.0."""
import unittest
from itertools import product

import numpy as np

from kuhn_ladder import DEALS, EQUILIBRIUM, OWNERS, KuhnNet, metric, reply, tree
from matrix_ladder import GAMES, nashconv
from perturbed_rps_spectrum import A, EQUILIBRIUM as LOG_NASH, jacobian, probabilities, update


def enumerate_kuhn(p):
    answer = 0.
    for x, y in DEALS:
        winner = 1 if x > y else -1
        check_branch = (1-p[1,y])*winner + p[1,y]*(2*winner*p[3,x] - (1-p[3,x]))
        bet_branch = 1-p[2,y]+2*winner*p[2,y]
        answer += ((1-p[0,x])*check_branch+p[0,x]*bet_branch)/6
    return answer


class ExactEvaluators(unittest.TestCase):
    def test_matrix_pure_responses(self):
        equilibria = {'pennies': np.ones(2)/2, 'rps': np.ones(3)/3,
                      'perturbed': np.array([1.,3.,3.])/7}
        for name, a in GAMES.items():
            p = equilibria[name]
            self.assertAlmostEqual(nashconv(a,p,p),0.,12)
            x, y = np.eye(len(a))[0], np.eye(len(a))[-1]
            candidates = np.eye(len(a))
            independent = max(r @ a @ y for r in candidates) - min(x @ a @ r for r in candidates)
            self.assertAlmostEqual(nashconv(a,x,y),independent,12)

    def test_kuhn_value_family_and_pure_responses(self):
        for bluff in (0., .1, 1/3):
            p=EQUILIBRIUM.copy()
            p[0,[0,2]]=[bluff,3*bluff]
            p[3,1]=1/3+bluff
            self.assertAlmostEqual(tree(p)[-1],-1/18,12)
            self.assertAlmostEqual(metric(p),0.,12)
        p=np.random.default_rng(12).random((4,3))
        self.assertAlmostEqual(tree(p)[-1],enumerate_kuhn(p),12)
        for seat in (0,1):
            values=[]
            for pure in product(range(2),repeat=6):
                altered=p.copy()
                altered[OWNERS==seat]=np.array(pure).reshape(2,3)
                values.append((1-2*seat)*enumerate_kuhn(altered))
            self.assertAlmostEqual(reply(p,seat)[1],max(values),12)
        for name,count in [('policy',289),('residual',301),('joint',1948)]:
            self.assertEqual(sum(p.numel() for p in KuhnNet(name).parameters()),count)

    def test_complete_moving_update(self):
        eta, alpha, gamma = .1, 1., .05
        state = np.random.default_rng(42).normal(size=8)
        x, y, m, n = probabilities(state)
        p = (np.stack((x,y))*np.stack((m,n))**(eta*alpha)
             * np.exp(eta*np.stack((A@y,-A.T@x))))**(1/(1+eta*alpha))
        p /= p.sum(1,keepdims=True)
        rho = np.stack((m,n))**(1-gamma)*p**gamma
        rho /= rho.sum(1,keepdims=True)
        np.testing.assert_allclose(probabilities(update(state,eta,alpha,gamma)),
                                   np.vstack((p,rho)), atol=1e-14)
        j = jacobian(eta,alpha,gamma)
        self.assertAlmostEqual(max(abs(np.linalg.eigvals(j))), .9995158111165506, 12)
        d = np.eye(8)*1e-5
        fd = np.column_stack([(update(LOG_NASH+e,eta,alpha,gamma)-
                               update(LOG_NASH-e,eta,alpha,gamma))/(2e-5) for e in d])
        np.testing.assert_allclose(j,fd,atol=1e-9)


if __name__ == '__main__':
    unittest.main()
