# SPDX-License-Identifier: BSL-1.0
"""C5 audit of the transaction, selective-expansion, convergence, PI and VOI claims (#95, Track 4).

Exact lightweight fixtures for docs/c5-safe-blueprint-improvement.md section 6.
"""
import itertools
import numpy as np
from scipy.optimize import linprog
from c5_efg import EFG, Kuhn, Leduc
from c5_safe import Frontier, GAMES4, noisy_blueprint

# ------------------------------------------------------------------------- 4a closure for the best responder

def closure(trials=500):
    """Regions K_t = subtrees after a private chance draw t (not public).  The best responder P1 cannot
    observe t.  Independent per-region maximization lets P1 condition on t (an information relaxation)."""
    rng = np.random.default_rng(0); loose = 0; gaps = []; shared_ok = 0
    for _ in range(trials):
        nt, na = 3, 3
        p = rng.dirichlet(np.ones(nt)); V = rng.uniform(-1, 1, (nt, na))      # P1 payoff of action a in K_t
        indep = sum(p[t] * V[t].max() for t in range(nt))                     # per-region maximization
        exact = max(p @ V[:, a] for a in range(na))                           # one shared plan
        # shared sequence-form variable: max over y in simplex of sum_t p_t V_t . y (LP) = exact
        res = linprog(-(p @ V), A_eq=[np.ones(na)], b_eq=[1.], bounds=[(0, None)] * na, method='highs')
        shared_ok += abs(-res.fun - exact) < 1e-12
        loose += indep > exact + 1e-12; gaps.append(indep - exact)
    print(f'4a closure: per-region best responses with a cut best-responder infoset are upper bounds, strictly loose in '
          f'{loose}/{trials} (mean gap {np.mean(gaps):.3f}); a shared plan variable recovers the exact value in {shared_ok}/{trials}')
    print('   matching-pennies witness: p = (1/2, 1/2), V = I: independent 1.0, exact 0.5')

# ------------------------------------------------------------------------- 4b selective sufficiency

def random_trunk(rng, depth=3):
    """Rival max-sum trunk: max nodes and chance nodes; leaves are regions (exact value B, cap U >= B)."""
    leaves = []
    def build(d):
        if d == depth or (d > 0 and rng.random() < .25):
            B = rng.uniform(0, 1); loose = rng.random() < .6
            U = B + (rng.uniform(0, .6) if loose else 0.); leaves.append([B, U, B if not loose else B - rng.uniform(0, .3)])
            return ('leaf', len(leaves) - 1)
        if rng.random() < .5: return ('max', [build(d + 1) for _ in range(rng.integers(2, 4))])
        k = rng.integers(2, 4); return ('chance', rng.dirichlet(np.ones(k)), [build(d + 1) for _ in range(k)])
    return build(0), leaves

def T(node, val):
    if node[0] == 'leaf': return val[node[1]]
    if node[0] == 'max': return max(T(c, val) for c in node[1])
    return sum(p * T(c, val) for p, c in zip(node[1], node[2]))

def argmax_plan(node, val, out):
    if node[0] == 'leaf': out.append(node[1]); return
    if node[0] == 'max':
        k = int(np.argmax([T(c, val) for c in node[1]])); argmax_plan(node[1][k], val, out); return
    for c in node[2]: argmax_plan(c, val, out)

def upward_margin(node, leaves, k, cur):
    """Largest increase of leaf k's value leaving T unchanged (bisection)."""
    base = T(node, cur); lo, hi = 0., 2.
    for _ in range(40):
        mid = (lo + hi) / 2; v = list(cur); v[k] += mid
        if T(node, v) <= base + 1e-12: lo = mid
        else: hi = mid
    return lo

def selective(trials=400):
    rng = np.random.default_rng(1); static_fail = 0; iter_exact = 0; exp_static = exp_iter = loose_total = 0
    for _ in range(trials):
        tree, leaves = random_trunk(rng)
        B = [l[0] for l in leaves]; U = [l[1] for l in leaves]; L = [l[2] for l in leaves]
        exact = T(tree, B); loose_total += sum(u > b + 1e-12 for u, b in zip(U, B))
        # static rule (earlier note): expand every region with looseness U - L above its margin at the initial caps
        cur = list(U); expand = [k for k in range(len(leaves)) if U[k] - L[k] > upward_margin(tree, leaves, k, U) + 1e-12]
        for k in expand: cur[k] = B[k]
        exp_static += len(expand); static_fail += T(tree, cur) > exact + 1e-9
        # iterative rule: expand loose regions on the current argmax plan until that plan is tight
        cur = list(U); tight = [u <= b + 1e-12 for u, b in zip(U, B)]; n = 0
        while True:
            plan = []; argmax_plan(tree, cur, plan); todo = [k for k in plan if not tight[k]]
            if not todo: break
            for k in todo: cur[k] = B[k]; tight[k] = True; n += 1
        exp_iter += n; iter_exact += abs(T(tree, cur) - exact) < 1e-12
    print(f'4b selective sufficiency on {trials} random trunks ({loose_total} loose regions):')
    print(f'   static rule (looseness > margin at the initial caps): not exact in {static_fail}/{trials}, {exp_static} expansions')
    print(f'   iterative argmax-plan rule: exact in {iter_exact}/{trials}, {exp_iter} expansions')
    # named witnesses
    tie = ('max', [('leaf', 0), ('leaf', 1)])
    print(f'   ties: caps (1, 1), exact (0.5, 0.5): lowering either cap alone leaves T = 1; '
          f'T(caps) = {T(tie, [1, 1])}, T(exact) = {T(tie, [.5, .5])}')
    print(f'   late relevance: caps A = 1 (exact 0.2), C = 0.8 (exact 0.7, lower bound 0.7, margin 0.2):'
          f' after expanding A only, T = {T(tie, [.2, .8])} vs exact {T(tie, [.2, .7])}')
    print('   zero sensitivity, large potential: exact values A = 1 (on the plan), B = 0.9 (margin 0.1):'
          ' improving A alone to 0 lowers T by 0.1; improving A and B lowers it by 1.0')

# ------------------------------------------------------------------------- 4c stagnation

def stagnation():
    print('4c convergence with rejected proposals (Leduc, searcher P0, strong blueprint, seed 0):')
    G = EFG(Leduc()); s, o = 0, 1; F = Frontier(G, s, GAMES4[2][2][0]); eq = [G.equilibrium(0), G.equilibrium(1)]
    rng = np.random.default_rng(100); bp = [noisy_blueprint(G, 0, eq[0], .03, rng), noisy_blueprint(G, 1, eq[1], .03, rng)]
    bo = G.behaviour(o, bp[1]); x = bp[0]; E = lambda z: G.br(o, z)[0]; hist = []
    for rnd in range(3):                                      # single-valued generator: identical rejected proposal
        bs = G.behaviour(s, x); r, _ = F.solve(bs, {J: [F.plan(bo, J)] for J in F.types}); c = F.deploy(r, bs)
        ok = E(c) <= E(x); hist.append(f'{E(c):.4f} {"accepted" if ok else "rejected"}')
        if ok: x = c
    print(f'   single-valued generator: incumbent {E(bp[0]):.4f}; proposals ' + ', '.join(hist) +
          ' (the same proposal every round: no transaction is ever accepted, so fairness over accepted transactions is vacuous)')
    x = bp[0]; hist = []
    for rnd in range(3):                                      # exact multi-valued generator, fixed own continuation
        bs = G.behaviour(s, x); c = F.deploy(F.solve(bs), bs); ok = E(c) <= E(x) - 1e-12
        hist.append(f'{E(c):.4f} {"accepted" if ok else "no gain"}')
        if ok: x = c
    print(f'   exact multi-valued generator with the own continuation fixed: ' + ', '.join(hist) +
          f' -> stagnates above E* = {E(eq[0]):.4f} (prefix-optimal; the continuation must also change)')
    bs = G.behaviour(s, bp[0]); xp = F.own_portfolio(F.own_bias_plans(bs))
    print(f'   own continuation chosen from a Pluribus-style portfolio (blueprint + 3 biased), rival exact: {E(xp):.4f}')
    print(f'   full depth (continuation free): {E(G.equilibrium(0)):.4f}')

# ------------------------------------------------------------------------- 4d perfect information

def perfect_information(trials=200, depth=8, cut=4, noise=.2):
    rng = np.random.default_rng(2); off = 0; above = below = 0; spe_bad = 0
    for _ in range(trials):
        leaves = rng.uniform(-1, 1, 2 ** depth)
        def mm(node, d):
            if d == depth: return leaves[node - 2 ** depth]
            v = [mm(2 * node + k, d + 1) for k in (0, 1)]; return max(v) if d % 2 == 0 else min(v)
        heur = {}
        def ab(node, d, a, b):                              # depth-limited alpha-beta with a noisy evaluation
            if d == cut:
                if node not in heur: heur[node] = mm(node, d) + rng.normal(0, noise)
                return heur[node]
            maxp = d % 2 == 0; v = -np.inf if maxp else np.inf
            for k in (0, 1):
                cv = ab(2 * node + k, d + 1, a, b)
                v = max(v, cv) if maxp else min(v, cv)
                if maxp: a = max(a, v)
                else: b = min(b, v)
                if a >= b: break
            return v
        h, m = ab(1, 0, -np.inf, np.inf), mm(1, 0)
        off += abs(h - m) > 1e-12; above += h > m; below += h < m
        # root-unexploitable but not subgame-perfect: optimal on the proof trees, arbitrary elsewhere
        visited = set(); best = {}
        def ab2(node, d, a, b):
            visited.add(node)
            if d == depth: return leaves[node - 2 ** depth]
            maxp = d % 2 == 0; v = -np.inf if maxp else np.inf
            for k in (0, 1):
                cv = ab2(2 * node + k, d + 1, a, b)
                if (maxp and cv > v) or (not maxp and cv < v): v, best[node] = cv, k
                if maxp: a = max(a, v)
                else: b = min(b, v)
                if a >= b: break
            return v
        ab2(1, 0, -np.inf, np.inf)
        bad = 0
        for node in range(1, 2 ** depth):
            d = int(np.log2(node))
            if node in best: continue
            # unvisited internal node: deployed completion = action 0; is it suboptimal in its own subtree?
            v = [mm(2 * node + k, d + 1) for k in (0, 1)]; opt = int(np.argmax(v)) if d % 2 == 0 else int(np.argmin(v))
            bad += v[0] != v[opt]
        spe_bad += bad > 0
    print(f'4d perfect information: depth-{cut} alpha-beta with a noisy evaluation returns a value different from the minimax '
          f'value in {off}/{trials} trees (above {above}, below {below}): heuristic bounds are not value bounds.')
    print(f'   exact alpha-beta: the root certificate holds for any completion off the proof trees, yet the completion is '
          f'suboptimal in some unvisited subtree in {spe_bad}/{trials} trees (root-unexploitable, not subgame-perfect).')

# ------------------------------------------------------------------------- 4e VOI generality

def voi():
    U = 1.; m = 1.
    # (i) reveal also unlocks an action: o deterministic (I = 0) but the revealed game offers payoff U
    hidden = max(0., 0.); revealed = max(0., U)
    print(f'4e VOI: (i) uninformative reveal (I = 0) that also unlocks an action worth U: VOI = {revealed - hidden:.2f} '
          f'> U m sqrt(2I) = 0  (plan classes differ)')
    # (ii) the defender's fixed continuation conditions on the reveal: payoff vectors differ between the games
    b = np.array([.5, .5]); V_hid = np.array([[0., 0.], [0., 0.]])         # defender pools: rival gets 0
    V_rev = np.array([[1., -1.], [-1., 1.]])                                # defender's revealed policy is exploitable
    hid = max(b @ V_hid[:, c] for c in range(2)); rev = sum(b[x] * max(V_rev[x]) for x in range(2))
    print(f'   (ii) the defender\'s continuation differs after the reveal: hidden {hid:.2f}, revealed {rev:.2f} with I = 0'
          ' (o uninformative about x) -> the bound needs identical payoff vectors')
    # (iii) garbling condition holds: random check of the bound with identical plan classes
    rng = np.random.default_rng(3); worst = -np.inf
    for _ in range(2000):
        nx, no, nc = 3, 3, 3; px = rng.dirichlet(np.ones(nx)); po_x = rng.dirichlet(np.ones(no), nx)
        V = rng.uniform(-U, U, (nx, nc)); pxo = px[:, None] * po_x; po = pxo.sum(0); bo = pxo / po
        Bh = max(px @ V[:, c] for c in range(nc)); Br = sum(po[k] * max(bo[:, k] @ V[:, c] for c in range(nc)) for k in range(no))
        I = sum(po[k] * np.sum(bo[:, k] * np.log(np.maximum(bo[:, k], 1e-300) / px)) for k in range(no))
        worst = max(worst, (Br - Bh) - U * np.sqrt(2 * I))
    print(f'   (iii) identical plan classes and payoff vectors: max of VOI - U sqrt(2I) over 2000 cases = {worst:.3f} (no violation)')

if __name__ == '__main__':
    closure(); selective(); stagnation(); perfect_information(); voi()
