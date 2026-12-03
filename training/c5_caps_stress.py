# SPDX-License-Identifier: BSL-1.0
"""Stress tests of the C5 caps (docs/c5-caps-native.md §2), on small deterministic S(4) fixtures (seeds 7 and 11).

Every acceptance is verified against the exhaustive exact oracle (`best_response`: a full best-response traversal of
the changed game; for trunk-level claims, the trunk max-sum over exact frontier values). Where a stress case violates
a stated validity condition, the guarded procedure must decline (stale caps raise and are re-certified, moved
siblings are recomputed); the unguarded shortcut is run beside it only to measure what the condition protects.

  ST1 changing upstream ranges     the solver's root strategy and R1 change together: caps at the new reach, siblings
                                   with moved reach recomputed; against stale siblings and degree-1 (certification-
                                   reach typed) caps.
  ST2 zero and tiny reach          certification with a type at zero reach, at 1e-300 and at subnormal reach.
  ST3 interacting regions          simultaneous changes in several of the 16 length-4 regions (values capped by the
                                   R3 caps): joint incremental decision (Prop 2.1), independent acceptance by
                                   allocated slacks (Thm 2.4), and the per-region margin rule (unsound by Prop 2.3),
                                   with an adversarial search over pairs split at a solver node.
  ST4 nested replacement           the solver strategy changes inside an R2 or an R3 region: stale caps are refused,
                                   then re-certified bottom up (Lemma 3.1).
  ST5 repeated reuse               one certificate reused across a 300-step random walk; trunk margins reused across
                                   defender-trunk changes with and without the Prop 2.6 drift subtraction.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from c5_caps_native import (NestedCaps, SGame, best_response, decide, envelope, frontier_values, margins, pubs, reach,
                            slacks, trunk)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'c5-caps'
EPS = .002
R1 = (0, 1)


def certified(game, sig, with_w0=True):
    caps = NestedCaps(game)
    t0 = perf_counter()
    caps.certify(sig, pubs(6), with_w0)
    caps.certify(sig, pubs(4), with_w0)
    return caps, dict(visits=caps.visits, seconds=perf_counter() - t0, bytes=caps.bytes(), caps=len(caps.caps))


def restrict(game, caps, prefix):
    keep = NestedCaps(game)
    keep.caps = {p: c for p, c in caps.caps.items() if len(p) == 4 and p[:len(prefix)] == prefix}
    return keep


def mix(sig, node, rng, scale=1.):
    t = scale*rng.uniform(0, 1)
    return (1 - t)*sig[node] + t*rng.uniform(0, 1, 2)


class Tally:
    def __init__(self):
        self.n = self.accept = self.unsafe_accept = self.violations = 0
        self.visits = self.full = 0
        self.seconds = 0.
        self.min_margin = np.inf          # min (V_hat - V_true) over decisions

    def add(self, v_true, v_hat, v_ref, eps, visits, full, seconds):
        self.n += 1
        self.visits += visits
        self.full += full
        self.seconds += seconds
        self.violations += v_true > v_hat + 1e-12
        self.min_margin = min(self.min_margin, v_hat - v_true)
        if v_hat <= v_ref + eps:
            self.accept += 1
            self.unsafe_accept += v_true > v_ref + eps + 1e-12

    def out(self):
        return dict(decisions=self.n, accepted=self.accept, acceptance_rate=self.accept/max(self.n, 1),
                    unsafe_accepted=self.unsafe_accept, soundness_violations=self.violations,
                    min_cap_minus_true=float(self.min_margin), visits_per_decision=self.visits/max(self.n, 1),
                    full_visits_per_decision=self.full/max(self.n, 1),
                    avoided_visits_per_decision=(self.full - self.visits)/max(self.n, 1),
                    seconds_per_decision=self.seconds/max(self.n, 1))


def degree1_cap(game, sig, p, w0):
    """Class (b) cap: the typed BR values of the BR plan chosen at the certification reach, applied linearly at a new
    reach (valid only at w0; NOT range-robust)."""
    _, _, val = best_response(game, sig, p, w0)

    def typed(q, w):
        if len(q) == game.L:
            return float(w @ -game.u[q])
        if len(q) % 2 == 0:
            s0 = sig[q]
            return typed(q + (0,), w*s0) + typed(q + (1,), w*(1 - s0))
        a = 0 if val[q + (0,)] >= val[q + (1,)] else 1
        return typed(q + (a,), w)
    return np.array([typed(p, np.eye(2)[X]) for X in (0, 1)])


# ------------------------------------------------------------------------------------------------ ST1
def st1(game, n=300, seed=21):
    caps, cert = certified(game, game.sig)
    keep = restrict(game, caps, R1)
    v_old, _, stored = best_response(game, game.sig)
    d1 = {p: degree1_cap(game, game.sig, p, reach(game, game.sig, p)) for p in keep.caps}
    rng = np.random.default_rng(seed)
    r2 = restrict(game, caps, ())                       # every R2 cap: siblings re-evaluated through caps
    guarded, exact_sib, stale, degree1 = Tally(), Tally(), Tally(), Tally()
    recomputed = 0
    for _ in range(n):
        sig2 = dict(game.sig)
        sig2[()] = mix(game.sig, (), rng)
        sig2[R1] = mix(game.sig, R1, rng)
        v_true, full, _ = best_response(game, sig2)
        t0 = perf_counter()
        v_hat, visits, rec = decide(game, sig2, game.sig, R1, keep, stored, v_old, EPS, sibling_caps=r2)
        guarded.add(v_true, v_hat, v_old, EPS, visits, full, perf_counter() - t0)
        recomputed += rec
        t0 = perf_counter()
        v_hat, visits, _ = decide(game, sig2, game.sig, R1, keep, stored, v_old, EPS)
        exact_sib.add(v_true, v_hat, v_old, EPS, visits, full, perf_counter() - t0)
        # unguarded: the same caps, but stored sibling values reused although their reach moved
        stop, leaf = keep.stop_leaf(sig2)
        v, vis, _ = best_response(game, sig2, R1, reach(game, sig2, R1), leaf, stop)
        p = R1
        while p:
            q, sib = p[:-1], p[:-1] + (1 - p[-1],)
            v = v + stored[sib] if len(q) % 2 == 0 else max(v, stored[sib])
            p = q
        stale.add(v_true, v, v_old, EPS, vis + 2, full, 0.)
        # degree-1 caps at the R2 roots (siblings recomputed as in the guarded procedure)
        v, vis, _ = best_response(game, sig2, R1, reach(game, sig2, R1), lambda q, w: float(w @ d1[q]),
                                  lambda q: q in d1)
        p = R1
        while p:
            q, sib = p[:-1], p[:-1] + (1 - p[-1],)
            s = best_response(game, sig2, sib)[0]
            v = v + s if len(q) % 2 == 0 else max(v, s)
            p = q
        degree1.add(v_true, v, v_old, EPS, vis, full, 0.)
    return dict(certification=cert, guarded=guarded.out(), guarded_exact_siblings=exact_sib.out(),
                siblings_recomputed=recomputed,
                unguarded_stale_siblings=stale.out(), degree1_caps=degree1.out())


# ------------------------------------------------------------------------------------------------ ST2
def st2(game, n=200, seed=22):
    out = {}
    for label, edit in (('zero', {(): (1., None), R1: (None, 0.)}),
                        ('tiny-1e-300', {(): (1e-300, None)}),
                        ('subnormal', {(): (1e-300, None), R1: (1e-10, None)}),
                        ('subnormal-both', {(): (1e-300, 1e-300), R1: (1e-12, 1e-12)})):
        sig = dict(game.sig)
        for node, (a, b) in edit.items():
            v = np.array(sig[node], float)
            if a is not None:
                v[0] = a
            if b is not None:
                v[1] = b
            sig[node] = v
        base = SGame.__new__(SGame)
        base.__dict__.update(game.__dict__)
        base.sig = sig
        caps, cert = certified(base, sig)
        keep = restrict(base, caps, R1)
        w0s = np.array([c['w0'] for c in keep.caps.values()])
        v_old, _, stored = best_response(base, sig)
        rng = np.random.default_rng(seed)
        t, cap_check = Tally(), dict(evaluations=0, violations=0, per_type_fallback=0)
        for k in range(n):
            sig2 = dict(sig)
            sig2[R1] = mix(sig, R1, rng)
            if k % 4 == 0:            # also tiny and subnormal new reaches
                sig2[R1] = np.array([rng.choice([1e-300, 5e-324, 0.]), rng.uniform()])
            v_true, full, _ = best_response(base, sig2)
            t0 = perf_counter()
            v_hat, visits, _ = decide(base, sig2, sig, R1, keep, stored, v_old, EPS)
            t.add(v_true, v_hat, v_old, EPS, visits, full, perf_counter() - t0)
            for p, c in keep.caps.items():     # every cap evaluation against the exact value at the new reach
                w = reach(base, sig2, p)
                cap, lam = envelope(c['kappa'], c['w0'], c['v0'], w)
                cap_check['evaluations'] += 1
                cap_check['violations'] += cap < best_response(base, sig2, p, w)[0] - 1e-12
                cap_check['per_type_fallback'] += lam == 0.     # lam* = 0 or declined (non-finite)
        out[label] = dict(certification=cert, min_positive_w0=float(w0s[w0s > 0].min()),
                          zero_w0_entries=int((w0s == 0).sum()), subnormal_w0_entries=int(((w0s > 0) & (w0s < 2.2250738585072014e-308)).sum()),
                          decisions=t.out(), cap_evaluations=cap_check)
    return out


# ------------------------------------------------------------------------------------------------ ST3
def region_values(game, sig, r3, regions):
    """Cap-based values of the length-4 regions (R2 subtrees) down to the R3 caps, at the reach sig induces."""
    out, visits = {}, 0
    st, lf = r3.stop_leaf(sig)
    for r in regions:
        out[r], n, _ = best_response(game, sig, r, reach(game, sig, r), lf, st)
        visits += n
    return out, visits


def st3(game, n=300, seed=23):
    """Regions = the 16 length-4 subtrees (frontier F = 4); a change edits the solver strategy at region roots
    (their R3 caps stay valid). Rules: joint incremental (Prop 2.1), allocated slacks (Thm 2.4, random lambda at
    the trunk solver nodes), and the per-region margin rule delta_p <= mu_p + eps, unsound by Prop 2.3."""
    F = 4
    caps = NestedCaps(game)
    t0 = perf_counter()
    caps.certify(game.sig, pubs(6))
    cert = dict(visits=caps.visits, seconds=perf_counter() - t0, bytes=caps.bytes(), caps=len(caps.caps))
    regions = pubs(F)
    fv = frontier_values(game, game.sig, F)
    st = trunk(game, F, fv)
    v_old = st[()]
    mu = margins(st, F)
    rng = np.random.default_rng(seed)
    joint, alloc, naive = Tally(), Tally(), Tally()

    def judge(sig2, changed, lam):
        v_true, full, _ = best_response(game, sig2)
        hat, visits = region_values(game, sig2, caps, changed)
        hat = {**fv, **hat}
        joint.add(v_true, trunk(game, F, hat)[()], v_old, EPS, visits + 31, full, 0.)
        s = slacks(st, F, EPS, lam)
        alloc.add(v_true, v_old if all(hat[r] - fv[r] <= s[r] for r in regions) else np.inf, v_old, EPS, visits, full, 0.)
        ok = all(hat[r] - fv[r] <= mu[r] + EPS for r in regions)
        naive.add(v_true, v_old if ok else np.inf, v_old, EPS, visits, full, 0.)
        return ok and v_true > v_old + EPS

    def random_lambda():
        return {q: (lambda a: (a, 1 - a))(rng.uniform()) for k in range(0, F, 2) for q in pubs(k)}
    for _ in range(n):
        sig2 = dict(game.sig)
        changed = [r for r in regions if rng.uniform() < .25] or [regions[int(rng.integers(16))]]
        for r in changed:
            sig2[r] = mix(game.sig, r, rng)
        judge(sig2, changed, random_lambda())
    # adversarial: pairs split at a solver node, each region's change individually inside its margin
    pairs = [(p, q) for i, p in enumerate(regions) for q in regions[i + 1:]
             if mu[p] > 1e-3 and mu[q] > 1e-3 and next(j for j in range(F) if p[j] != q[j]) % 2 == 0]
    found = []
    grid = [np.array([a, b]) for a in np.linspace(0, 1, 11) for b in np.linspace(0, 1, 11)]
    for p, q in pairs:
        best = {}
        for r in (p, q):                       # the change of r that raises its value most while delta <= mu
            for target in grid:
                sig2 = {**game.sig, r: target}
                d = region_values(game, sig2, caps, [r])[0][r] - fv[r]
                exact = best_response(game, sig2, r)[0] - fv[r]
                if exact <= mu[r] and (r not in best or exact > best[r][0]):
                    best[r] = (exact, target)
        if p in best and q in best:
            sig2 = {**game.sig, p: best[p][1], q: best[q][1]}
            if judge(sig2, [p, q], random_lambda()):
                found.append(dict(regions=[p, q], deltas=[best[p][0], best[q][0]], margins=[mu[p], mu[q]],
                                  joint_dV=best_response(game, sig2)[0] - v_old))
    a, nv = alloc.out(), naive.out()
    for x in (a, nv):                   # for a rule, soundness = no unsafe acceptance (its claim is dV <= eps)
        x.pop('soundness_violations'), x.pop('min_cap_minus_true')
    return dict(certification=cert, superadditive_pairs_tried=len(pairs), joint_incremental=joint.out(),
                allocated_slacks=a, per_region_margins_unsound=nv, per_region_unsafe_examples=found[:5],
                per_region_unsafe_count=len(found))


# ------------------------------------------------------------------------------------------------ ST4
def st4(game, n=120, seed=24):
    out = {}
    rng = np.random.default_rng(seed)
    v_old, _, stored = best_response(game, game.sig)
    for label, depth in (('inside R2', 4), ('inside R3', 6)):
        caps, cert = certified(game, game.sig)
        keep = restrict(game, caps, R1)
        guarded, stale = Tally(), Tally()
        refused, recert_visits = 0, 0
        for _ in range(n):
            sig2 = dict(game.sig)
            sig2[R1] = mix(game.sig, R1, rng)
            inner = [p for p in pubs(depth) if p[:2] == R1][int(rng.integers(4 if depth == 4 else 16))]
            sig2[inner] = mix(game.sig, inner, rng)
            v_true, full, _ = best_response(game, sig2)
            # unguarded: stale caps used anyway (validity condition violated)
            stop, leaf = keep.stop_leaf(game.sig)                       # validity checked against the OLD strategy
            v, vis, _ = best_response(game, sig2, R1, reach(game, sig2, R1), leaf, stop)
            p = R1
            while p:
                q, sib = p[:-1], p[:-1] + (1 - p[-1],)
                v = v + stored[sib] if len(q) % 2 == 0 else max(v, stored[sib])
                p = q
            stale.add(v_true, v, v_old, EPS, vis + 2, full, 0.)
            # guarded: the stale cap is refused, then the region is re-certified bottom up
            fresh = NestedCaps(game)
            fresh.caps = dict(caps.caps)
            try:
                decide(game, sig2, game.sig, R1, restrict(game, fresh, R1), stored, v_old, EPS)
                raise AssertionError('a stale cap was used')
            except ValueError:
                refused += 1
            t0 = perf_counter()
            before = fresh.visits
            if depth == 6:
                fresh.certify(sig2, [inner])                            # R3, then the R2 containing it
            fresh.certify(sig2, [inner[:4]])
            recert_visits += fresh.visits - before
            v_hat, visits, _ = decide(game, sig2, game.sig, R1, restrict(game, fresh, R1), stored, v_old, EPS)
            guarded.add(v_true, v_hat, v_old, EPS, visits, full, perf_counter() - t0)
        out[label] = dict(certification=cert, refused_stale=refused, recertification_visits_per_change=recert_visits/n,
                          guarded=guarded.out(), unguarded_stale_caps=stale.out())
    return out


# ------------------------------------------------------------------------------------------------ ST5
def st5(game, steps=300, seed=25):
    caps, cert = certified(game, game.sig)
    keep = restrict(game, caps, R1)
    v0, _, stored = best_response(game, game.sig)
    rng = np.random.default_rng(seed)
    walk, current = Tally(), dict(game.sig)
    for _ in range(steps):
        sig2 = dict(current)
        sig2[R1] = np.clip(current[R1] + rng.normal(0, .08, 2), .01, .99)
        v_true, full, _ = best_response(game, sig2)
        t0 = perf_counter()
        v_hat, visits, _ = decide(game, sig2, game.sig, R1, keep, stored, v0, EPS)
        walk.add(v_true, v_hat, v0, EPS, visits, full, perf_counter() - t0)
        if v_hat <= v0 + EPS:
            current = sig2                                               # accepted changes become the baseline
    # trunk margins reused across defender (solver) trunk changes: Prop 2.2 at the new trunk is the oracle
    F = 4
    fv = frontier_values(game, game.sig, F)
    mu = margins(trunk(game, F, fv), F)
    drifted = dict(accept=0, unsafe=0)
    stale = dict(accept=0, unsafe=0)
    for _ in range(200):
        eta = rng.uniform(0, .2)
        sig2 = dict(game.sig)
        for q in [q for n in (0, 2) for q in pubs(n)]:
            sig2[q] = np.clip(game.sig[q] + rng.uniform(-eta, eta, 2), .01, .99)
        fv2 = frontier_values(game, sig2, F)
        base = trunk(game, F, fv2)[()]
        for p in pubs(F):
            dw = sum(np.abs(reach(game, sig2, r) - reach(game, game.sig, r)).sum() for r in pubs(F) if r[:1] == p[:1])
            delta = rng.uniform(0, 1)*mu[p]
            gain = trunk(game, F, {**fv2, p: fv2[p] + delta})[()] - base     # exact dV at the new trunk
            if delta <= mu[p] - 2*game.U*dw:
                drifted['accept'] += 1
                drifted['unsafe'] += gain > 1e-12
            if delta <= mu[p]:
                stale['accept'] += 1
                stale['unsafe'] += gain > 1e-12
    return dict(certification=cert, walk=walk.out(), caps_recertified=0, margins_with_drift=drifted,
                margins_stale_unsound=stale)


def run(seeds=(7, 11)):
    out = {}
    for seed in seeds:
        g = SGame(seed=seed)
        out[f'seed {seed}'] = dict(ST1=st1(g), ST2=st2(g), ST3=st3(g), ST4=st4(g), ST5=st5(g))
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(OUT/'stress.json'))
    args = parser.parse_args()
    out = run()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=1, default=float) + '\n')
    print(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
