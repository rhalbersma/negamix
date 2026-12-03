# SPDX-License-Identifier: BSL-1.0
"""C5 trunk incentive caps (§2) and nested compositional caps (§3) of docs/c5-followups.md (research/c-series d6465c6,
PR #95), reimplemented independently and verified against an exhaustive exact best-response oracle.

Provenance. Ported from research/c_series/c5/c5_caps.py at d6465c6, only so that the numbers can be compared with
c5_caps_out.txt:
  * the S(k) generator `SGame.__init__` (draw order of u and sigma: rng = default_rng(seed), u over all leaves in
    itertools.product order, then sigma over solver nodes by length);
  * the random schedules of the F2/F3 checks (`f2_*`, `f3_*`: seeds and call order).
Everything else is written here from the spec:
  * the exact oracle (`best_response`: type reaches top down, max-sum bottom up, counted visits);
  * the trunk max-sum, margins and slacks;
  * the closed-form sublinear envelope (`envelope`; an LP form `envelope_lp` is kept only as a cross-check);
  * the nested decision procedure with explicit validity guards (`NestedCaps`).

Game S(k). Chance deals the solver (seat 0) a private type X in {0, 1} with prior c = (0.45, 0.55). There are k
streets; on each, the solver acts (2 actions, sees X), then the exploiter (seat 1) acts (2 actions, public actions
only). Leaves pay u[X, public] to the solver. Public node = tuple of actions; solver nodes have even length,
exploiter nodes odd length. The exploiter's information sets are the public nodes, so its counterfactual
best-response value at p with type reaches w (w_X = c_X * solver reach of X to p) is
    V(p, w) = sum_X w_X (-u[X, p])       at a leaf,
            = sum_a V(p.a, w * sigma_a)  at a solver node,
            = max_a V(p.a, w)            at an exploiter node.
NashConv changes under a solver-only change only through this value (Proposition 2.5).
"""

from argparse import ArgumentParser
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'c5-caps'


def pubs(n):
    return list(itertools.product((0, 1), repeat=n))


class SGame:
    """S(k) with the reference generator (ported; see module docstring)."""

    def __init__(self, streets=4, seed=7):
        self.k = streets
        self.L = 2*streets
        rng = np.random.default_rng(seed)
        self.c = np.array([.45, .55])
        self.u = {p: np.round(rng.uniform(-1, 1, 2), 3) for p in itertools.product((0, 1), repeat=self.L)}
        self.U = 1.
        self.sig = {p: rng.uniform(.1, .9, 2) for n in range(0, self.L, 2) for p in itertools.product((0, 1), repeat=n)}


# -------------------------------------------------------------------------------------------------- exact oracle
def reach(game, sig, p, w_root=None):
    """Type reaches w(p) = w_root * product of the solver's probabilities along p (solver nodes at even depth)."""
    w = (game.c if w_root is None else np.asarray(w_root, float)).copy()
    for i in range(0, len(p), 2):
        s0 = sig[p[:i]]
        w = w*(s0 if p[i] == 0 else 1. - s0)
    return w


def best_response(game, sig, p=(), w=None, leaf=None, stop=None):
    """Exploiter BR value at public node p for type reaches w (default: the reaches sig induces), computed
    level by level: reaches top down, values bottom up. leaf(q, w_q) replaces the subtree at nodes q where
    stop(q) is true (caps). Returns (value, visits, values by node)."""
    w = reach(game, sig, p) if w is None else np.asarray(w, float)
    levels = [[(p, w)]]
    frontier = []
    while True:
        nxt = []
        for q, wq in levels[-1]:
            if (stop is not None and stop(q)) or len(q) == game.L:
                frontier.append((q, wq))
                continue
            if len(q) % 2 == 0:
                s0 = sig[q]
                nxt += [(q + (0,), wq*s0), (q + (1,), wq*(1. - s0))]
            else:
                nxt += [(q + (0,), wq), (q + (1,), wq)]
        if not nxt:
            break
        levels.append(nxt)
    value = {}
    for q, wq in frontier:
        value[q] = leaf(q, wq) if (stop is not None and stop(q)) else float(wq @ -game.u[q])
    for level in reversed(levels):
        for q, _ in level:
            if q in value:
                continue
            a, b = value[q + (0,)], value[q + (1,)]
            value[q] = a + b if len(q) % 2 == 0 else max(a, b)
    visits = sum(len(level) for level in levels)
    return value[p], visits, value


# -------------------------------------------------------------------------------------------------- §2 trunk caps
def trunk(game, F, fv):
    """Max-sum over the trunk (public nodes shorter than F) with frontier values fv (counterfactual units)."""
    value = dict(fv)
    for n in range(F - 1, -1, -1):
        for q in pubs(n):
            a, b = value[q + (0,)], value[q + (1,)]
            value[q] = a + b if n % 2 == 0 else max(a, b)
    return value


def margins(value, F):
    """mu_p = sum over exploiter ancestors q of p (odd length) of gap_q(child) = V_q - V_{q.child}; top down."""
    mu = {(): 0.}
    for n in range(1, F + 1):
        for p in pubs(n):
            q = p[:-1]
            mu[p] = mu[q] + (value[q] - value[p] if len(q) % 2 == 1 else 0.)
    return {p: mu[p] for p in pubs(F)}


def slacks(value, F, eps, lam):
    """Theorem 2.4: s_root = eps; exploiter node: s + gap; solver node: lam_q(c) * s (lam >= 0, sum <= 1)."""
    s = {(): eps}
    for n in range(1, F + 1):
        for p in pubs(n):
            q = p[:-1]
            s[p] = s[q] + (value[q] - value[p]) if len(q) % 2 == 1 else lam[q][p[-1]]*s[q]
    return {p: s[p] for p in pubs(F)}


def frontier_values(game, sig, F):
    return {p: best_response(game, sig, p)[0] for p in pubs(F)}


# -------------------------------------------------------------------------------------------------- §3 envelope
def envelope(kappa, w0, v0, w):
    """Sublinear cap from per-type points (e_X, kappa_X) and the certification point (w0, v0):
    cap(w) = sum_X w_X kappa_X - lam*(w) (sum_X w0_X kappa_X - v0), lam* = min_{X: w0_X > 0} w_X / w0_X.
    Declines (returns the per-type cap, lam* = 0) if lam* is not a finite number, or if the certification
    point is not below the per-type plane (then the formula's premise fails). Returns (cap, lam*)."""
    kappa, w0, w = (np.asarray(x, float) for x in (kappa, w0, w))
    plane = float(w @ kappa)
    if v0 is None:
        return plane, 0.
    excess = float(w0 @ kappa) - v0
    pos = w0 > 0
    if not pos.any() or excess < 0:
        return plane, 0.
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        ratios = w[pos]/w0[pos]
    lam = float(ratios.min())
    if not np.isfinite(lam) or not np.isfinite(lam*excess):
        return plane, 0.
    return plane - lam*excess, lam


def envelope_lp(points, w):
    """The LP form min { sum_i l_i V_i : sum_i l_i w_i = w, l >= 0 } (cross-check only)."""
    from scipy.optimize import linprog
    W = np.array([q[0] for q in points]).T
    c = np.array([q[1] for q in points])
    r = linprog(c, A_eq=W, b_eq=w, bounds=[(0, None)]*len(points), method='highs')
    return float(r.fun)


class NestedCaps:
    """Certified caps for regions (public subtrees), composed bottom up (Lemma 3.1), with the validity conditions
    of §3.3 enforced: a cap is used only while the solver's strategy inside its region equals the strategy it was
    certified under (checked by value), and only at the reach where it is evaluated."""

    def __init__(self, game):
        self.game = game
        self.caps = {}            # root -> dict(kappa, w0, v0, inside)
        self.visits = 0

    def inside(self, sig, p):
        return {q: tuple(np.asarray(v).tolist()) for q, v in sig.items() if q[:len(p)] == p}

    def certify(self, sig, roots, with_w0=True):
        """Certify each root with the current caps of deeper regions as leaves."""
        g = self.game
        made = {}
        for p in roots:
            stop, leaf = self.stop_leaf(sig, exclude=p)
            kappa, n = [], 0
            for X in (0, 1):
                v, vis, _ = best_response(g, sig, p, np.eye(2)[X], leaf, stop)
                kappa.append(v)
                n += vis
            w0 = reach(g, sig, p)
            v0 = None
            if with_w0:
                v0, vis, _ = best_response(g, sig, p, w0, leaf, stop)
                n += vis
            self.visits += n
            made[p] = dict(kappa=np.array(kappa), w0=w0, v0=v0, inside=self.inside(sig, p))
        self.caps.update(made)
        return made

    def valid(self, sig, p):
        return self.caps[p]['inside'] == self.inside(sig, p)

    def stop_leaf(self, sig, exclude=None):
        caps = {p: c for p, c in self.caps.items() if p != exclude}

        def stop(q):
            return q in caps and q != exclude

        def leaf(q, w):
            if not self.valid(sig, q):
                raise ValueError(f'cap at {q} is stale: the solver strategy inside it changed')
            c = caps[q]
            return envelope(c['kappa'], c['w0'], c['v0'], w)[0]
        return stop, leaf

    def bytes(self):
        """Stored floats per cap: kappa (2), w0 (2), v0 (1); float64."""
        return sum(8*(2 + (3 if c['v0'] is not None else 0)) for c in self.caps.values())


def decide(game, sig_new, sig_old, region, caps, stored, v_old, eps, sibling_caps=None):
    """Cap-based decision for a solver change confined to `region`'s own decisions above certified regions:
    best response over the region down to certified roots (caps evaluated at the NEW reach), then recombination
    up the root path with stored sibling values, used only if the sibling's reach is unchanged. Otherwise the
    stored value is declined and the sibling is recomputed: through `sibling_caps` (valid certified caps below it,
    evaluated at its new reach) if given, else exactly; both are counted. Returns (V_hat, visits, recomputed)."""
    stop, leaf = caps.stop_leaf(sig_new)
    v, visits, _ = best_response(game, sig_new, region, reach(game, sig_new, region), leaf, stop)
    p, recomputed = region, 0
    while p:
        q = p[:-1]
        sib = q + (1 - p[-1],)
        if np.array_equal(reach(game, sig_new, sib), reach(game, sig_old, sib)):
            s = stored[sib]
            visits += 1
        else:                                   # validity condition violated for the stored value: recompute
            if sibling_caps is not None:
                st, lf = sibling_caps.stop_leaf(sig_new)
                s, n, _ = best_response(game, sig_new, sib, reach(game, sig_new, sib), lf, st)
            else:
                s, n, _ = best_response(game, sig_new, sib)
            visits += n
            recomputed += 1
        v = v + s if len(q) % 2 == 0 else max(v, s)
        p = q
    return v, visits, recomputed


# -------------------------------------------------------------------------------------------------- fixtures
def f2(game):
    """Fixture F2: frontier at public length 4 (16 regions), trunk = 2 streets."""
    F = 4
    t0 = perf_counter()
    fv = frontier_values(game, game.sig, F)
    st = trunk(game, F, fv)
    V0 = st[()]
    mu = margins(st, F)
    cost = perf_counter() - t0
    fr = pubs(F)
    out = dict(V=V0, margins=sorted(mu.values()), margin_seconds=cost)
    # (a) Proposition 2.2 (schedule ported: rng 1, per region 20 increases then 20 decreases)
    rng = np.random.default_rng(1)
    worst, bad = 0., 0
    for p in fr:
        for d in rng.uniform(0, 1.5, 20):
            f = dict(fv)
            f[p] += d
            worst = max(worst, abs(trunk(game, F, f)[()] - V0 - max(0., d - mu[p])))
        for d in rng.uniform(-1.5, 0, 20):
            f = dict(fv)
            f[p] += d
            got = trunk(game, F, f)[()] - V0
            bad += not (d - 1e-12 <= got <= 1e-12)
    out['prop22'] = dict(increase_max_error=worst, decrease_outside_bracket=bad, cases=320)
    # (b) super-additivity: the pair split at a solver node with the largest joint increase at 0.6 mu each
    best = None
    for i, p in enumerate(fr):
        for p2 in fr[i + 1:]:
            if mu[p] > 1e-3 and mu[p2] > 1e-3:
                j = next(j for j in range(F) if p[j] != p2[j])
                if j % 2 == 0:
                    f = dict(fv)
                    f[p] += .6*mu[p]
                    f[p2] += .6*mu[p2]
                    alone = [trunk(game, F, {**fv, r: fv[r] + .6*mu[r]})[()] - V0 for r in (p, p2)]
                    inc = trunk(game, F, f)[()] - V0
                    if best is None or inc > best['joint']:
                        best = dict(regions=[p, p2], alone=alone, joint=inc)
    out['superadditive'] = best
    # (c) Theorem 2.4 (schedule ported: the same rng continues)
    worst = -np.inf
    for _ in range(2000):
        eps = rng.uniform(0, .05)
        lam = {q: (lambda a: (a, 1 - a))(rng.uniform()) for n in range(0, F, 2) for q in pubs(n)}
        s = slacks(st, F, eps, lam)
        f = {p: fv[p] + rng.uniform(-.3, 1.)*s[p] if rng.uniform() < .2 else fv[p] + s[p] for p in fr}
        worst = max(worst, trunk(game, F, f)[()] - V0 - eps)
    out['thm24_max_excess'] = worst
    # (d) Proposition 2.6 drift (schedule ported)
    ratio, flips = 0., 0
    for _ in range(300):
        eta = rng.uniform(0, .2)
        sig2 = dict(game.sig)
        for q in [q for n in (0, 2) for q in pubs(n)]:
            sig2[q] = np.clip(game.sig[q] + rng.uniform(-eta, eta, 2), .01, .99)
        mu2 = margins(trunk(game, F, frontier_values(game, sig2, F)), F)
        for p in fr:
            dw = sum(np.abs(reach(game, sig2, r) - reach(game, game.sig, r)).sum() for r in fr if r[:1] == p[:1])
            bound = 2*game.U*dw
            if bound > 0:
                ratio = max(ratio, abs(mu2[p] - mu[p])/bound)
            flips += (mu[p] > .05) and (mu2[p] < .5*mu[p])
    out['drift'] = dict(max_ratio=ratio, halved=flips)
    out['visits'] = dict(trunk=sum(2**n for n in range(F + 1)), full=best_response(game, game.sig)[1])
    return out, fv, st, mu


def f3_certify(game, with_w0=True):
    caps = NestedCaps(game)
    caps.certify(game.sig, pubs(6), with_w0)     # R3
    caps.certify(game.sig, pubs(4), with_w0)     # R2 from R3 caps (Lemma 3.1)
    return caps


def f3(game, eps=.002, n=400):
    R1 = (0, 1)
    out = {}
    t0 = perf_counter()
    env = f3_certify(game, True)
    out['certification'] = dict(visits=env.visits, seconds=perf_counter() - t0, bytes=env.bytes())
    typ = f3_certify(game, False)
    # soundness of the nested R2 envelope against the exact BR at random reaches (schedule ported: rng 9)
    rng = np.random.default_rng(9)
    lo, hi = np.inf, 0.
    stop, leaf = env.stop_leaf(game.sig)
    for p in pubs(4):
        for _ in range(20):
            w = rng.uniform(0, 1, 2)*game.c
            c = env.caps[p]
            d = envelope(c['kappa'], c['w0'], c['v0'], w)[0] - best_response(game, game.sig, p, w)[0]
            lo, hi = min(lo, d), max(hi, d)
    out['r2_soundness'] = [lo, hi]
    v_old, full_visits, stored = best_response(game, game.sig)
    out['V_old'] = v_old
    for label, caps in (('per-type', typ), ('envelope', env)):
        keep = NestedCaps(game)
        keep.caps = {p: c for p, c in caps.caps.items() if len(p) == 4 and p[:2] == R1}
        rng = np.random.default_rng(5)
        res = dict(accept=0, reject_unsafe=0, reject_conservative=0, unsafe_accepted=0, soundness_violations=0)
        visits, full, seconds, rec = 0, 0, 0., []
        for _ in range(n):
            sig2 = dict(game.sig)
            t = rng.uniform(0, 1)
            tgt = rng.uniform(0, 1, 2)
            sig2[R1] = (1 - t)*game.sig[R1] + t*tgt
            v_true, fv_, _ = best_response(game, sig2)
            full += fv_
            t1 = perf_counter()
            v_hat, vis, _ = decide(game, sig2, game.sig, R1, keep, stored, v_old, eps)
            seconds += perf_counter() - t1
            visits += vis
            res['soundness_violations'] += v_true > v_hat + 1e-12
            if v_hat <= v_old + eps:
                res['accept'] += 1
                res['unsafe_accepted'] += v_true > v_old + eps
            elif v_true > v_old + eps:
                res['reject_unsafe'] += 1
            else:
                res['reject_conservative'] += 1
            rec.append((v_true - v_old, v_hat - v_old))
        res.update(visits_per_decision=visits/n, full_visits_per_decision=full/n, seconds_per_decision=seconds/n,
                   min_cap_minus_true=float(min(h - t for t, h in rec)))
        out[label] = res
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(OUT/'f2f3.json'))
    args = parser.parse_args()
    g = SGame()
    r2, *_ = f2(g)
    r3 = f3(g)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(dict(F2=r2, F3=r3), indent=1, default=lambda x: list(x) if isinstance(x, tuple) else float(x)) + '\n')
    print(json.dumps(dict(F2=r2, F3=r3), indent=1, default=lambda x: list(x) if isinstance(x, tuple) else float(x)))


if __name__ == '__main__':
    main()
