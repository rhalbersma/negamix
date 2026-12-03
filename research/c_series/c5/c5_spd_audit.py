# SPDX-License-Identifier: BSL-1.0
"""Track 3: audit of S_pd and joint policy improvement (docs/c5-frontier-certificates.md). Exact.

1. Augmented single-pass S_pd (rival backward induction over infosets with modified terminal payoffs and node
   bonuses) vs exhaustive rival-plan enumeration (c5_constrained.s_pd), on Kuhn (rival infosets with several
   histories), W5 (nested rows), boundary policies (exact zeros/ones) and tiny weights (1e-12).
2. Soundness S_pd >= dBR and the ordering S_pd vs S_str (the earlier claim S_pd <= S_str is tested, not assumed).
3. Screen soundness for nested, large changes (Lemma-1 decoupling with spans).
4. Joint improvement: prefix-only worse, continuation-only worse, joint better; certificates of each; nested
   repair of the continuation after a prefix change.
"""
import itertools, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from c5_shift import Game, kuhn, random_profile
from c5_constrained import P, R, s_pd, s_str, spans, w5, fit_profile

def aug_spd(g, sig, fit, sp=None):
    """single pass: rival best response in the augmented game minus the teacher's rival best response"""
    sp = spans(g) if sp is None else sp
    tv = {k: .5 * np.abs(np.asarray(sig[(P, k)]) - np.asarray(fit[(P, k)])).sum() for k in g.infosets(P)}
    # pre-walk: rival infosets -> list of (node, state), node depth for ordering
    occ, depth = {}, {}
    def pre(n, st, dep):
        nd = g.nodes[n]
        if nd[0] == 't': return
        if nd[0] == 'c':
            for p, c in nd[1]: pre(c, (st[0] * p,) + st[1:], dep + 1)
            return
        _, pl, key, ch = nd
        if pl == R:
            occ.setdefault(key, []).append((n, st)); depth[key] = dep
            for c in ch: pre(c, st, dep + 1)
        else:
            rc, rp, dp, dec = st; s0 = np.asarray(sig[(P, key)]); d = np.asarray(fit[(P, key)]) - s0
            for a, c in enumerate(ch): pre(c, (rc, rp * s0[a], dp * s0[a] + rp * d[a], dec + rp * tv[key]), dep + 1)
    pre(g.root, (1., 1., 0., 0.), 0)
    def solve(aug):
        choice = {}
        def contrib(n, st):
            nd = g.nodes[n]; rc, rp, dp, dec = st
            if nd[0] == 't': return rc * (rp + (dp if aug else 0.)) * -nd[1]
            if nd[0] == 'c': return sum(contrib(c, (rc * p, rp, dp, dec)) for p, c in nd[1])
            _, pl, key, ch = nd
            if pl == R: return contrib(ch[choice[key]], st)
            s0 = np.asarray(sig[(P, key)]); d = np.asarray(fit[(P, key)]) - s0
            bonus = rc * sp[n] * tv[key] * dec if aug else 0.
            return bonus + sum(contrib(c, (rc, rp * s0[a], dp * s0[a] + rp * d[a], dec + rp * tv[key])) for a, c in enumerate(ch))
        for key in sorted(occ, key=lambda k: -depth[k]):
            nA = g.info[(R, key)]
            vals = [sum(contrib(g.nodes[n][3][a], st) for n, st in occ[key]) for a in range(nA)]
            choice[key] = int(np.argmax(vals))
        return contrib(g.root, (1., 1., 0., 0.))
    return solve(True) - solve(False)

def dbr(g, sig, fit):
    return g.br_value(fit, R) - g.br_value(sig, R)

def boundary(rng, s):
    out = {}
    for k, v in s.items():
        u = rng.uniform()
        if u < .3: e = np.zeros(len(v)); e[rng.integers(len(v))] = 1.; out[k] = e
        elif u < .4: e = np.full(len(v), 1e-12); e[rng.integers(len(v))] = 1 - 1e-12 * (len(v) - 1); out[k] = e
        else: out[k] = np.asarray(v)
    return out

def part1_2(rng):
    rows = []
    g = kuhn(); sp = spans(g)
    cases = []
    for _ in range(150):
        s = random_profile(g, rng); s2 = dict(s)
        for k in g.infosets(P):
            if rng.uniform() < .7: s2[(P, k)] = rng.dirichlet(np.ones(2))
        cases.append(('kuhn', g, sp, s, s2))
        cases.append(('kuhn boundary', g, sp, boundary(rng, s), boundary(rng, s2)))
    g5, sig5, tgt5, tie5 = w5(); sp5 = spans(g5)
    for _ in range(100):
        th = tuple(rng.uniform(0, 1, 2)); cases.append(('w5 nested', g5, sp5, sig5, fit_profile(sig5, tie5, th)))
        s = boundary(rng, random_profile(g5, rng)); s2 = dict(s)
        for k in g5.infosets(P): s2[(P, k)] = rng.dirichlet(np.ones(2)) if rng.uniform() < .5 else s[(P, k)]
        cases.append(('w5 random teacher', g5, sp5, s, boundary(rng, s2)))
    stats = {}
    for name, gg, sp_, s, s2 in cases:
        a, e, ex, st = aug_spd(gg, s, s2, sp_), s_pd(gg, s, s2, sp_), dbr(gg, s, s2), s_str(gg, s, s2, sp_)
        d = stats.setdefault(name, dict(n=0, agree=0., sound=0, pd_gt_str=0, gap=[]))
        d['n'] += 1; d['agree'] = max(d['agree'], abs(a - e)); d['sound'] += a >= ex - 1e-12
        d['pd_gt_str'] += a > st + 1e-12; d['gap'].append(a - ex)
    print('1-2. augmented single pass vs enumeration; soundness; ordering against S_str')
    for name, d in stats.items():
        print(f'   {name:18s} n={d["n"]:3d}  max|aug - enum| = {d["agree"]:.1e}  sound {d["sound"]}/{d["n"]}'
              f'  S_pd > S_str in {d["pd_gt_str"]} cases  median gap {np.median(d["gap"]):.3f}')

def part3():
    from c5_incremental import T, scenario, verify
    g = T(4); tab = g.table(g.sig); rng = np.random.default_rng(7); bad = 0; n = 0
    for mag in (.3, .6, 1.):
        for _ in range(30):
            r = verify(g, tab, *scenario(g, 'B', rng, mag), eps=1e-3); n += 1; bad += not r['sound']
    print(f'3. screen (Lemma-1 decoupling with spans) on nested global changes up to TV 1: unsound in {bad}/{n} cases')

def joint_game(u):
    """P type X (1/2); row A_X: Check (payoff cX) or Bet; after Bet rival r1 (sees Bet): Fold (P +1) or Call;
    after Call P row B_X: U or D (rival does not see it); then rival r2 (sees only Call) guesses l / r."""
    g = Game(); kids = []
    for X in (0, 1):
        def leafs(b): return [g.term(u[X, b, 0]), g.term(u[X, b, 1])]
        BX = g.decide(P, f'B{X}', [g.decide(R, 'r2', leafs(0)), g.decide(R, 'r2', leafs(1))])
        r1 = g.decide(R, 'r1', [g.term(1.), BX])
        kids.append((.5, g.decide(P, f'A{X}', [g.term(u[X, 2, 0]), r1])))
    g.root = g.chance(kids); return g

def part4(rng):
    found = None
    for trial in range(20000):
        u = np.round(rng.uniform(-2, 2, (2, 3, 2)), 1); g = joint_game(u)
        sig = random_profile(g, rng)
        pre = {k: rng.dirichlet(np.ones(2)) for k in ('A0', 'A1')}; cont = {k: rng.dirichlet(np.ones(2)) for k in ('B0', 'B1')}
        def with_(s, d): t = dict(s); t.update({(P, k): v for k, v in d.items()}); return t
        n0 = g.nashconv(sig); nA = g.nashconv(with_(sig, pre)); nB = g.nashconv(with_(sig, cont)); nAB = g.nashconv(with_(with_(sig, pre), cont))
        if nA > n0 + .05 and nB > n0 + .05 and nAB < n0 - .05:
            found = (u, g, sig, pre, cont, n0, nA, nB, nAB); break
    if found is None: print('4. no joint-improvement instance found'); return
    u, g, sig, pre, cont, n0, nA, nB, nAB = found; sp = spans(g)
    def with_(s, d): t = dict(s); t.update({(P, k): v for k, v in d.items()}); return t
    fA, fB, fAB = with_(sig, pre), with_(sig, cont), with_(with_(sig, pre), cont)
    print(f'4. joint improvement instance (trial {trial}): NC teacher {n0:.3f}; prefix only {nA:.3f}; continuation only {nB:.3f}; joint {nAB:.3f}')
    for name, f in (('prefix only', fA), ('continuation only', fB), ('joint', fAB)):
        print(f'   {name:18s} exact dBR {dbr(g, sig, f):+.3f}  S_pd {aug_spd(g, sig, f, sp):+.3f}  S_str {s_str(g, sig, f, sp):+.3f}')
    # nested repair: after the prefix change, re-solve only the continuation rows (exact, grid over B0, B1)
    best = min(((g.nashconv(with_(fA, {'B0': np.array([p, 1 - p]), 'B1': np.array([q, 1 - q])})), p, q)
                for p in np.linspace(0, 1, 41) for q in np.linspace(0, 1, 41)))
    print(f'   nested repair (prefix fixed, continuation re-solved over a 41x41 grid): NC {best[0]:.3f} (teacher {n0:.3f}, joint candidate {nAB:.3f})')
    # sequential acceptance with a two-step certificate: S_pd(prefix; teacher) then S_pd(repair; prefix) telescopes
    rep = with_(fA, {'B0': np.array([best[1], 1 - best[1]]), 'B1': np.array([best[2], 1 - best[2]])})
    s1 = aug_spd(g, sig, fA, sp); s2 = aug_spd(g, fA, rep, sp)
    print(f'   telescoped certificate S_pd(prefix; teacher) + S_pd(repair; prefix) = {s1:+.3f} {s2:+.3f} = {s1 + s2:+.3f} (exact {g.nashconv(rep) - n0:+.3f})')

def part5(rng):
    g = kuhn(); sp = spans(g); worst = {1: 0., 2: 0., 'both': 0.}
    for _ in range(200):
        s = boundary(rng, random_profile(g, rng))
        for layer in (1, 2, 'both'):
            s2 = dict(s)
            for k in g.infosets(P):
                lk = 2 if 'cb' in k else 1
                if layer == 'both' or lk == layer: s2[(P, k)] = rng.dirichlet(np.ones(2))
            worst[layer] = max(worst[layer], aug_spd(g, s, s2, sp) - dbr(g, s, s2))
    print(f'5. single-layer exactness (Kuhn seat 0): max(S_pd - exact dBR) layer-1 only {worst[1]:.1e}, layer-2 only {worst[2]:.1e},'
          f' both layers {worst["both"]:.3f}')

if __name__ == '__main__':
    rng = np.random.default_rng(5)
    part1_2(rng); part3(); part4(rng); part5(rng)
