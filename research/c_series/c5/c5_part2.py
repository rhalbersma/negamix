# SPDX-License-Identifier: BSL-1.0
"""C5 part 2: executable checks and counterexamples (numpy only; uses c5_shift.Game).

1. Range-drift lemma: ||r^O_j(s) - r^T_j(s)||_1 <= 2 sum_{I<s, I in I_j} pi_c pi^T_j(I) TV_I.
2. Substitution gains: cumulative substitutions telescope exactly; independent gains do not.
   * either-gate game (sub-additive): independent gains sum to 0, total gain 1/4;
   * both-gates game (super-additive): independent gains sum to 2 x total;
   * order dependence: the two cumulative orders attribute (0, G) and (G, 0);
     Shapley gives (G/2, G/2).
3. Continuity of typed quantities in the rival range (entry continuation):
   fixed-continuation typed value and typed BR value are degree-1 and 2U-Lipschitz;
   the ranged equilibrium value is continuous and concave; typed values of the selected
   equilibrium jump; normalized conditional values are undefined at zero mass.
4. Compositional caps (two-gate nested game): the outer typed BR computed with inner caps as leaf
   values upper-bounds the exact typed BR, equals it for exact caps, and inflates by at most the
   plan-weighted cap excess.
5. Typed substitution step of the high/low theorem: NC(pi^mid) - NC(pi^T) <= sum of typed
   excesses (exploiter-weighted), on random profile pairs.
Run:  python3 c5_part2.py
"""
import itertools, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_shift import Game, kuhn, random_profile

rng = np.random.default_rng(7)

# ---- 1. range drift --------------------------------------------------------------------------
def own_ranges(g, sigma, player):
    """r_player(I) for every infoset of the OTHER player: sum over histories of pi_c * pi_player."""
    out = {}
    def walk(node, rc, rp):
        n = g.nodes[node]
        if n[0] == 't': return
        if n[0] == 'c':
            for p, c in n[1]: walk(c, rc * p, rp)
            return
        _, pl, key, ch = n
        if pl != player: out[key] = out.get(key, 0.) + rc * rp
        for a, c in enumerate(ch):
            walk(c, rc, rp * (sigma[(pl, key)][a] if pl == player else 1.))
    walk(g.root, 1., 1.)
    return out

def drift_bound(g, sT, sO, player):
    """For each infoset s of the other player: 2 sum over player's infosets I preceding s of
    pi_c pi^T_player(I) TV_I (I precedes s if some history of s passes through I)."""
    tv = {k: .5 * np.abs(sT[(player, k)] - sO[(player, k)]).sum() for k in g.infosets(player)}
    # For each infoset s of the other player and each own infoset I on the path to some history of s,
    # accumulate pi_c pi^T(I) over those histories (reach of I restricted to paths that lead to s).
    total = {}
    def walk2(node, rc, rp, path):
        n = g.nodes[node]
        if n[0] == 't': return
        if n[0] == 'c':
            for p, c in n[1]: walk2(c, rc * p, rp, path)
            return
        _, pl, key, ch = n
        if pl != player:
            for (I, w) in path: total.setdefault(key, {}).setdefault(I, 0.)
            for (I, w) in path: total[key][I] += w
        for a, c in enumerate(ch):
            np_ = path + ([(key, rc * rp)] if pl == player else [])
            walk2(c, rc, rp * (sT[(pl, key)][a] if pl == player else 1.), np_)
    walk2(g.root, 1., 1., [])
    return {s: 2 * sum(w * tv[I] for I, w in d.items()) for s, d in total.items()}

def check_drift():
    worst = np.inf
    for name, g in (('kuhn', kuhn()),):
        for _ in range(300):
            sT = random_profile(g, rng); sO = dict(sT)
            for k in sT:
                if rng.random() < .6: sO[k] = rng.dirichlet(np.ones(len(sT[k])))
            for pl in (0, 1):
                rT, rO = own_ranges(g, sT, pl), own_ranges(g, sO, pl)
                bd = drift_bound(g, sT, sO, pl)
                for s in rT:
                    worst = min(worst, bd.get(s, 0.) - abs(rO[s] - rT[s]))
    return worst

# ---- 2. substitution gains ---------------------------------------------------------------------
def either_gate():
    g = Game(); kids = []
    for t, (s, f) in (('H', (1.5, 2.)), ('L', (0., -2.))):
        e1 = g.decide(1, 'E1', [g.term(f), g.term(1.)])
        e2 = g.decide(1, 'E2', [g.term(f), g.term(1.)])
        kids.append((.5, g.decide(0, t, [g.term(s), e1, e2])))
    g.root = g.chance(kids); return g

def both_gates():
    g = Game(); kids = []
    for t, (s, f) in (('H', (1.5, 2.)), ('L', (0., -2.))):
        g2 = g.decide(1, 'G2', [g.term(f), g.term(1.)])            # fight, accommodate
        g1 = g.decide(1, 'G1', [g.term(-1.), g2])                  # block, pass
        kids.append((.5, g.decide(0, t, [g.term(s), g1])))
    g.root = g.chance(kids); return g

def substitution(g, ref, cand, states):
    """Return total gain, independent gains, and both cumulative attributions (2 states)."""
    def nc_with(subset):
        s = dict(cand)
        for k in subset: s[(1, k)] = ref[(1, k)]
        return g.nashconv(s)
    base = nc_with([]); full = nc_with(states)
    indep = [base - nc_with([k]) for k in states]
    orders = {}
    for perm in itertools.permutations(states):
        att, done, prev = {}, [], base
        for k in perm:
            done.append(k); cur = nc_with(done); att[k] = prev - cur; prev = cur
        orders[perm] = att
    return base - full, indep, orders

# ---- 3. continuity ---------------------------------------------------------------------------
def entry_cont_values(rH, rL, phi):
    """Typed counterfactual values of P1 types at E for a FIXED P2 continuation phi (fight prob).
    Counterfactual units: chance and P2 reach (=1) included, P1's own range excluded. P2's range is
    the rival range for P1's values; for P2's values, the rival range is P1's (rH, rL)."""
    vP1 = {'H': .5 * (2 * phi + (1 - phi)), 'L': .5 * (-2 * phi + (1 - phi))}
    vP2 = -(rH * (2 * phi + (1 - phi)) + rL * (-2 * phi + (1 - phi)))   # degree 1 in P1's range
    return vP1, vP2

def selected_phi(rH, rL, sel=.4):
    m = rH + rL
    if m == 0: return sel
    h = rH / m
    return 1. if h < .75 else (0. if h > .75 else sel)

def check_continuity():
    rows = []
    for rH in (0., 1e-9, 1e-6, .3, .74999, .75, .75001, 1.):
        rL = 1. - rH if rH > 0 else 0.
        for scale in (1., 1e-6):
            phi_fixed = .4
            _, v2_fixed = entry_cont_values(scale * rH, scale * rL, phi_fixed)
            phi_sel = selected_phi(scale * rH, scale * rL)
            vP1_sel, v2_sel = entry_cont_values(scale * rH, scale * rL, phi_sel)
            ranged = max(entry_cont_values(scale * rH, scale * rL, p)[1] for p in (0., 1.))   # P2's ranged eq. value (max of linear)
            m = scale * (rH + rL)
            cond = (v2_sel / m) if m > 0 else float('nan')
            rows.append((rH, scale, v2_fixed, ranged, vP1_sel['H'], cond))
    return rows

# ---- 4. compositional caps -----------------------------------------------------------------------
def typed_br_both_gates(sig2, leaf_G2=None):
    """P1 type values of entering (counterfactual): outer region = G1, inner = G2 (or its caps)."""
    out = {}
    for t, (f) in (('H', 2.), ('L', -2.)):
        inner = leaf_G2[t] if leaf_G2 is not None else (sig2['G2'][0] * f + sig2['G2'][1] * 1.)
        out[t] = sig2['G1'][0] * (-1.) + sig2['G1'][1] * inner
    return out

def check_composition():
    worst_ub = np.inf; worst_exact = 0.; worst_infl = np.inf
    for _ in range(2000):
        sig2 = {'G1': rng.dirichlet([1, 1]), 'G2': rng.dirichlet([1, 1])}
        exact_inner = {t: sig2['G2'][0] * f + sig2['G2'][1] for t, f in (('H', 2.), ('L', -2.))}
        excess = {t: rng.uniform(0, .5) for t in 'HL'}
        caps = {t: exact_inner[t] + excess[t] for t in 'HL'}
        exact = typed_br_both_gates(sig2); viacap = typed_br_both_gates(sig2, caps)
        viaexact = typed_br_both_gates(sig2, exact_inner)
        for t in 'HL':
            worst_ub = min(worst_ub, viacap[t] - exact[t])                       # >= 0
            worst_exact = max(worst_exact, abs(viaexact[t] - exact[t]))          # = 0
            worst_infl = min(worst_infl, sig2['G1'][1] * excess[t] - (viacap[t] - exact[t]))  # >= 0
    return worst_ub, worst_exact, worst_infl

# ---- 5. typed substitution step ------------------------------------------------------------------
def check_typed_step():
    """either_gate: low set = {E2}. NC(pi^mid) - NC(pi^T) <= sum_t prior(t) [B_t(E2; mid) - B_t(E2; T)]_+
    where B_t(E2) is P1 type t's value of entering E2 (exploiter reach 1 at the root choice)."""
    g = either_gate(); worst = np.inf
    for _ in range(3000):
        sT = random_profile(g, rng); sO = random_profile(g, rng)
        mid = dict(sT); mid[(1, 'E2')] = sO[(1, 'E2')]
        lhs = g.nashconv(mid) - g.nashconv(sT)
        def B(s, t, f): return s[(1, 'E2')][0] * f + s[(1, 'E2')][1] * 1.
        kappa = sum(.5 * max(0., B(mid, t, f) - B(sT, t, f)) for t, f in (('H', 2.), ('L', -2.)))
        worst = min(worst, kappa - lhs)
    return worst

def main():
    print('1. range-drift lemma (Kuhn, 300 random pairs): min(bound - |dr|) =', f'{check_drift():.3e}')

    print('\n2. substitution gains (reference deters with phi=0.4 / block; candidate fails):')
    for name, g, states, ref, cand in (
        ('either-gate', either_gate(), ['E1', 'E2'],
         {(1, 'E1'): np.array([.4, .6]), (1, 'E2'): np.array([.4, .6])},
         {(1, 'E1'): np.array([1., 0.]), (1, 'E2'): np.array([1., 0.])}),
        ('both-gates', both_gates(), ['G1', 'G2'],
         {(1, 'G1'): np.array([1., 0.]), (1, 'G2'): np.array([.4, .6])},
         {(1, 'G1'): np.array([0., 1.]), (1, 'G2'): np.array([1., 0.])})):
        p1 = {(0, 'H'): np.eye(len(g.nodes[[i for i, n in enumerate(g.nodes) if n[0] == 'p' and n[2] == 'H'][0]][3]))[0],
              (0, 'L'): np.eye(len(g.nodes[[i for i, n in enumerate(g.nodes) if n[0] == 'p' and n[2] == 'L'][0]][3]))[0]}
        R = {**p1, **ref}; C = {**p1, **cand}
        total, indep, orders = substitution(g, R, C, states)
        indep = [float(x) for x in indep]; orders = {k: {s: float(v) for s, v in a.items()} for k, a in orders.items()}
        print(f'  {name:12s} total gain {total:.3f}; independent gains {[round(x, 3) for x in indep]} (sum {sum(indep):.3f});',
              'cumulative:', {'>'.join(k): {s: round(v, 3) for s, v in a.items()} for k, a in orders.items()})

    print('\n3. continuity in the rival range (entry continuation; P2 values in counterfactual units):')
    print('   (rL = 1 - rH; scale multiplies both: degree-1 quantities scale, degree-0 ones do not)')
    print('   rH      scale   fixed-phi P2 value   ranged eq. value   P1(H) typed value of selected eq.   normalized cond. value (selected)')
    for rH, sc, vf, rv, vh, cond in check_continuity():
        print(f'   {rH:<7g} {sc:<7g} {vf:+.6e}        {rv:+.6e}      {vh:+.3f}                              {cond:+.4f}')

    ub, ex, infl = check_composition()
    print(f'\n4. compositional caps (2000 random): min(cap-based - exact) = {ub:.2e} (>=0), '
          f'max|exact-cap - exact| = {ex:.1e}, min(plan-weighted excess - inflation) = {infl:.2e} (>=0)')
    print(f'\n5. typed substitution step (either-gate, 3000 random pairs): min(kappa - dNC) = {check_typed_step():.2e} (>=0)')

if __name__ == '__main__':
    main()
