# SPDX-License-Identifier: BSL-1.0
"""C5: endogenous belief shift for belief-conditioned policies.

Self-contained (numpy only).
  * A tiny two-player zero-sum EFG library: exact NashConv by sequential best response, and the
    strategic weight Omega by exact enumeration of the exploiter's pure plans.
  * Lemma 1 audit:  NC(s') <= NC(s) + 2U (Omega_1 + Omega_2) on random profile pairs.
  * Counterexample A (zero reach, entry deterrence): teacher-conditioned NC = O(eps) while
    own-strategy NC >= 1/8 for every continuous or discontinuous belief map that is not
    deterring at the deployed posterior; the posterior is arbitrary as eps -> 0.
  * Counterexample B (interior, half-street bluff): a Lipschitz map f_L gives
    NC_own - NC_tc = Theta(L eps), with the Lemma 1 / Theorem 4 bound evaluated alongside.
  * Typed robustness (Theorem 5): a belief-robust deterring map transfers for every deployed
    posterior, with no density ratio.
Run:  python3 c5_shift.py
"""
import itertools
import numpy as np


class Game:
    """Nodes: ('c', [(p, child)]), ('p', player, infoset, [children]), ('t', u1)."""
    def __init__(self):
        self.nodes, self.info = [], {}          # info[(player, key)] = list of action labels count

    def chance(self, branches):
        self.nodes.append(('c', branches)); return len(self.nodes) - 1

    def decide(self, player, key, children):
        self.info[(player, key)] = len(children)
        self.nodes.append(('p', player, key, children)); return len(self.nodes) - 1

    def term(self, u1):
        self.nodes.append(('t', float(u1))); return len(self.nodes) - 1

    def infosets(self, player):
        return [k for (p, k) in self.info if p == player]

    def U(self):
        return max(abs(n[1]) for n in self.nodes if n[0] == 't')

    # ---- evaluation -----------------------------------------------------------------------
    def value(self, sigma, node=None):
        node = self.root if node is None else node
        n = self.nodes[node]
        if n[0] == 't': return n[1]
        if n[0] == 'c': return sum(p * self.value(sigma, c) for p, c in n[1])
        _, pl, key, ch = n
        return sum(sigma[(pl, key)][a] * self.value(sigma, c) for a, c in enumerate(ch))

    def br_value(self, sigma, br):
        """max over br's pure plans of u_br (u_br = u1 for player 0, -u1 for player 1)."""
        best = -np.inf
        keys = self.infosets(br)
        for plan in itertools.product(*[range(self.info[(br, k)]) for k in keys]):
            s = dict(sigma)
            for k, a in zip(keys, plan):
                s[(br, k)] = np.eye(self.info[(br, k)])[a]
            v = self.value(s); best = max(best, v if br == 0 else -v)
        return best

    def nashconv(self, sigma):
        return self.br_value(sigma, 0) + self.br_value(sigma, 1)

    def omega(self, sigma, sigma2, player):
        """max over the OTHER player's pure plans tau of
           sum_{I in I_player} pi_c pi_tau pi_player^{sigma}(I) * TV(sigma(I), sigma2(I))."""
        opp = 1 - player
        tv = {k: 0.5 * np.abs(np.asarray(sigma[(player, k)]) - np.asarray(sigma2[(player, k)])).sum()
              for k in self.infosets(player)}
        best = 0.
        okeys = self.infosets(opp)
        for plan in itertools.product(*[range(self.info[(opp, k)]) for k in okeys]):
            s = dict(sigma)
            for k, a in zip(okeys, plan):
                s[(opp, k)] = np.eye(self.info[(opp, k)])[a]
            reach = {}
            def walk(node, r):
                n = self.nodes[node]
                if n[0] == 't': return
                if n[0] == 'c':
                    for p, c in n[1]: walk(c, r * p)
                    return
                _, pl, key, ch = n
                if pl == player: reach[key] = reach.get(key, 0.) + r
                for a, c in enumerate(ch): walk(c, r * s[(pl, key)][a])
            walk(self.root, 1.)
            best = max(best, sum(reach.get(k, 0.) * tv[k] for k in tv))
        return best


# ---- games ----------------------------------------------------------------------------------
def entry_game(sH=1.5, sL=0., fH=2., fL=-2., aH=1., aL=1.):
    """Chance: type H/L (1/2). P1 (type-private): Stay (game ends: sH / sL) or Enter.
    After Enter, P2 (sees only Enter) Fights or Accommodates. Payoffs to P1 (zero sum)."""
    g = Game(); kids = []
    for t, (s, f, a) in (('H', (sH, fH, aH)), ('L', (sL, fL, aL))):
        p2 = g.decide(1, 'E', [g.term(f), g.term(a)])
        kids.append((0.5, g.decide(0, t, [g.term(s), p2])))
    g.root = g.chance(kids); return g

def half_street():
    """Chance: H/L (1/2). P1 checks (H +1, L -1) or bets. P2 after bet: fold (+1) or call
    (H +2, L -2). Equilibrium: H bets, L bluffs 1/3, P2 calls 2/3 at posterior P(H|bet)=3/4."""
    g = Game(); kids = []
    for t, (chk, call) in (('H', (1., 2.)), ('L', (-1., -2.))):
        p2 = g.decide(1, 'B', [g.term(1.), g.term(call)])          # fold, call
        kids.append((0.5, g.decide(0, t, [g.term(chk), p2])))      # check, bet
    g.root = g.chance(kids); return g

def kuhn():
    g = Game(); kids = []
    for c0, c1 in itertools.permutations(range(3), 2):
        win = 1. if c0 > c1 else -1.
        cb = g.decide(0, f'{c0}cb', [g.term(-1.), g.term(2 * win)])                # fold, call
        p1c = g.decide(1, f'{c1}c', [g.term(win), cb])                             # check, bet
        p1b = g.decide(1, f'{c1}b', [g.term(1.), g.term(2 * win)])                 # fold, call
        kids.append((1 / 6, g.decide(0, f'{c0}', [p1c, p1b])))                     # check, bet
    g.root = g.chance(kids); return g

def random_profile(g, rng):
    return {k: rng.dirichlet(np.ones(n) * rng.uniform(.2, 3)) for k, n in g.info.items()}


# ---- belief-conditioned deployment -----------------------------------------------------------
def posterior(ranges):
    m = sum(ranges)
    return None if m == 0 else ranges[0] / m        # P(H | public state); None = zero range

def deploy_entry(eps_H, eps_L, f):
    """P1 enters with eps_t (approximation error of a teacher that never enters). P2's policy
    at 'E' is f(posterior) for the given input; the teacher range at 'E' is zero."""
    s1 = {(0, 'H'): np.array([1 - eps_H, eps_H]), (0, 'L'): np.array([1 - eps_L, eps_L])}
    tc = dict(s1); tc[(1, 'E')] = f(None)                       # teacher-conditioned: zero range
    own = dict(s1); own[(1, 'E')] = f(posterior([0.5 * eps_H, 0.5 * eps_L]))
    return tc, own

def deploy_half_street(eps, f):
    """P1 deviates from the teacher bluff 1/3 by eps; P2 = f(posterior) at 'B'."""
    l = 1 / 3 + eps
    s1 = {(0, 'H'): np.array([0., 1.]), (0, 'L'): np.array([1 - l, l])}
    tc = dict(s1); tc[(1, 'B')] = f(0.75)                      # teacher posterior
    own = dict(s1); own[(1, 'B')] = f(posterior([0.5, 0.5 * l]))
    return tc, own


def main():
    rng = np.random.default_rng(0)
    print('Lemma 1 (strategic Lipschitz bound) on random profile pairs: worst slack')
    for name, g in (('entry', entry_game()), ('half-street', half_street()), ('kuhn', kuhn())):
        worst = np.inf; U = g.U()
        for _ in range(60 if name == 'kuhn' else 400):
            s = random_profile(g, rng); s2 = dict(s)
            for k in s:
                if rng.random() < .5: s2[k] = random_profile(g, rng)[k] if rng.random() < .5 else \
                    (1 - .05) * s[k] + .05 * rng.dirichlet(np.ones(len(s[k])))
            lhs = g.nashconv(s2) - g.nashconv(s)
            rhs = 2 * U * (g.omega(s, s2, 0) + g.omega(s, s2, 1))
            worst = min(worst, rhs - lhs)
        print(f'  {name:12s} min(rhs - lhs) = {worst:.3e}  (>= 0 required)')

    g = entry_game()
    print('\nCounterexample A (entry deterrence, zero teacher reach at E). Deterring set: phi in [1/3, 1/2].')
    def bayes_br(h):           # posterior-optimal local response; convention 0.4 at zero range
        if h is None: return np.array([.4, .6])
        return np.array([1., 0.]) if h < .75 else np.array([0., 1.])
    print('  eps_H    eps_L    posterior  NC_tc      NC_own     ratio')
    for eH, eL in ((1e-2, 1e-2), (1e-4, 1e-4), (1e-6, 1e-6), (1e-8, 3e-8), (3e-8, 1e-8), (1e-9, 0.)):
        tc, own = deploy_entry(eH, eL, bayes_br)
        a, b = g.nashconv(tc), g.nashconv(own)
        print(f'  {eH:.0e}  {eL:.0e}  {posterior([eH, eL]):.3f}     {a:.3e}  {b:.3e}  {b / a:.2e}')
    print('  any continuous map f: posterior P(H|E) = eps_H/(eps_H+eps_L) takes every value in [0,1]')
    hs = np.linspace(0, 1, 11)
    for name, f in (('smooth logistic', lambda h: (lambda c: np.array([c, 1 - c]))(.4 if h is None else 1 / (1 + np.exp(20 * (h - .75))))),
                    ('belief-robust (typed)', lambda h: np.array([.4, .6]))):
        worst = max(g.nashconv(deploy_entry(1e-9 * h + 1e-12, 1e-9 * (1 - h) + 1e-12, f)[1]) for h in hs)
        print(f'  {name:22s} worst own-strategy NC over posteriors = {worst:.3e}')

    g = half_street(); U = g.U()
    print('\nCounterexample B (interior, Lipschitz map f_L(h) = clip(2/3 - L(h - 3/4))):')
    print('  L      eps     NC_tc      NC_own     ratio   Lemma-1 bound on NC_own')
    for L in (1., 10., 100., 1000.):
        f = lambda h, L=L: (lambda c: np.array([1 - c, c]))(float(np.clip(2 / 3 - L * (h - .75), 0, 1)))
        for eps in (1e-3, 1e-5):
            tc, own = deploy_half_street(eps, f)
            a, b = g.nashconv(tc), g.nashconv(own)
            bound = a + 2 * U * (g.omega(tc, own, 0) + g.omega(tc, own, 1))
            print(f'  {L:6.0f} {eps:.0e}  {a:.3e}  {b:.3e}  {b / a:7.1f}  {bound:.3e}')


if __name__ == '__main__':
    main()
