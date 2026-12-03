# SPDX-License-Identifier: BSL-1.0
"""Nested envelope composition (docs/c5-followups.md section 3, Lemma 3.1) on native search: outer regions are the
subtrees below an outer cut (LD6 d2), inner regions the subtrees below an inner cut (d4). An outer cap (per exploiter
type, per defender type at the outer state) is DERIVED from the inner caps: its per-history points kappa[t, h] and
its certification value V(w0) are max-sums over the exploiter's information sets in the middle zone (outer state to
inner cut), whose leaves are the inner caps evaluated at the propagated defender reach plus the middle-zone
terminals. The inner caps are upper bounds, the max-sum is monotone in its leaves, and the envelope is monotone in
its points, so the derived outer cap is an upper bound (T, Lemma 3.1); it is exact when the inner leaves are exact
(tested against Local.check at the outer cut).

Validity conditions of the nested certificate (all enforced by `NestedStore`, conservative rule):
  N1  an inner cap is used only while the defender's continuation inside its region is unchanged (inner V1);
  N2  inner caps are evaluated at the reach propagated from the outer state through the CURRENT middle-zone defender
      policy (inner V2);
  N3  an outer cap is reused only while the defender's middle-zone policy is unchanged and every inner cap it was
      derived from is still the current, valid one (outer V1 for the composite region; no stored derived value is
      reused after either changes: V3).
A refused outer cap is re-derived from the inner caps that are still valid; only invalid inner caps are re-certified
with checks. Where C6 would plug in: `NestedStore.valid_outer` / `valid_inner`.
"""

import time

import numpy as np

from envelope_native import CapStore, Setting, envelope


class Nested:
    """Middle-zone structure between an outer and an inner cut of one native game."""

    def __init__(self, module, game, outer='d2', inner='d4'):
        self.o = o = Setting(module, game, outer)
        self.i = i = Setting(module, game, inner)
        self.module, self.game = module, game
        trunk4 = set(np.flatnonzero(i.trunk).tolist())
        self.kids, self.middle, self.roots, self.children, self.terminals = [], [], [], [], []
        for k2 in range(len(o.boundary)):
            p2 = o.paths[o.obs[k2]]
            kids = [k for k in range(len(i.boundary)) if i.paths[i.obs[k]][:len(p2)] == p2]
            middle = set(o.rows[k2].tolist()) & trunk4
            assert middle | {r for k in kids for r in i.rows[k].tolist()} == set(o.rows[k2].tolist())
            self.kids.append(kids)
            self.middle.append(middle)
            roots, children = [{}, {}], [{}, {}]
            for r in sorted(middle):
                seat = int(o.seats[r])
                par = tuple(int(v) for v in o.parents[r])
                if par[0] in middle:
                    children[seat].setdefault(par, []).append(r)
                else:
                    roots[seat].setdefault(self.type_of(k2, seat, r), []).append(r)
            self.roots.append(roots)
            self.children.append(children)
            terms = []
            for cu, chains in i.terminals:
                if not any(r in middle for chain in chains for r, _ in chain):
                    continue
                types = [self.type_of(k2, s, chains[s][0][0]) if chains[s] else None for s in (0, 1)]
                for s in (0, 1):
                    if types[s] is None:
                        assert len(o.boundary[k2][f'channels{s}']) == 1, 'untyped middle terminal'
                        types[s] = 0
                terms.append((cu, chains, types))
            self.terminals.append(terms)

    def coarse(self, k2, seat, channel, nchannels):
        """Type index at outer state k2 of a seat channel among `nchannels` (a refinement: mixed-radix prefix)."""
        fine = self.o.boundary[k2][f'channels{seat}']
        n2 = len(fine)
        if nchannels % n2:
            return None
        return list(fine).index(int(channel)//(nchannels//n2))

    def type_of(self, k2, seat, row):
        o = self.o
        obs, ch = (int(v) for v in o.groups[row])
        return self.coarse(k2, seat, ch, o.nchan[obs])

    def propagate(self, k2, d, P, w):
        """Defender reach at every inner state below k2 for defender reach w at k2 (per defender type)."""
        i, middle, df = self.i, self.middle[k2], 1 - d
        out = {}
        for k4 in self.kids[k2]:
            fine = i.boundary[k4][f'channels{df}']
            w4 = np.zeros(len(fine))
            for h4, e in enumerate(i.entries[k4][df]):
                h = self.coarse(k2, df, fine[h4], len(fine))
                x = w[h]
                row, a = e if e is not None else (-1, -1)
                while row >= 0 and row in middle:
                    x *= P[row, a]
                    row, a = (int(v) for v in i.parents[row])
                w4[h4] = x
            out[k4] = w4
        return out

    def derive(self, k2, d, P, w, inner_value):
        """Exploiter-type values at outer state k2 for defender reach w: the middle max-sum with leaves
        inner_value(k4, w4) (exploiter-type values at inner state k4) and the middle terminals. Returns (values,
        visits)."""
        i, o, middle, df = self.i, self.o, self.middle[k2], 1 - d
        nt = o.boundary[k2]['types'][d]
        seq = {}
        for k4, w4 in self.propagate(k2, d, P, w).items():
            vals = inner_value(k4, w4)
            fine = i.boundary[k4][f'channels{d}']
            for t4, e in enumerate(i.entries[k4][d]):
                key = e if e is not None and e[0] in middle else ('root', self.coarse(k2, d, fine[t4], len(fine)))
                seq[key] = seq.get(key, 0.) + vals[t4]
        sign = 1. if d == 0 else -1.
        for cu, chains, types in self.terminals[k2]:
            x = cu*sign*w[types[df]]
            for row, a in chains[df]:
                if row not in middle:
                    break
                x *= P[row, a]
            e = chains[d][0] if chains[d] else None
            key = e if e is not None and e[0] in middle else ('root', types[d])
            seq[key] = seq.get(key, 0.) + x
        visits = [0]
        memo = {}
        children = self.children[k2][d]
        counts = o.counts

        def value(r):
            if r not in memo:
                visits[0] += 1
                memo[r] = max(seq.get((r, a), 0.) + sum(value(c) for c in children.get((r, a), ()))
                              for a in range(counts[r]))
            return memo[r]
        out = np.array([seq.get(('root', t), 0.) + sum(value(r) for r in self.roots[k2][d].get(t, ()))
                        for t in range(nt)])
        return out, visits[0] + len(self.terminals[k2])


class NestedStore:
    """Outer caps derived from inner caps (Lemma 3.1) with the N1-N3 validity conditions."""

    VARIANTS = ('guarded',
                'stale-inner',       # N1 dropped: inner caps kept after their defender continuation changed
                'inner-old-reach',   # N2 dropped: inner caps evaluated at their certification reach
                'stale-middle')      # N3 dropped: outer cap kept after the middle-zone defender policy changed
    JOINT = 'stale-inner+inner-old-reach+stale-middle'

    def __init__(self, nested, variant='guarded'):
        self.n = nested
        self.inner = CapStore(nested.i)
        self.outer = {}
        self.variant = variant
        self.drops = set(variant.split('+')) - {'guarded'}
        assert self.drops <= set(self.VARIANTS), variant
        self.version = {}
        self.round = 0               # outer round of the current decision (one decision per round)
        self.stats = dict(inner_certifications=0, inner_refused=0, inner_visits=0, derivations=0,
                          derivation_visits=0, outer_reused=0, outer_refused=0, lifetimes=[])

    def middle_rows(self, k2, d, P):
        rows = sorted(r for r in self.n.middle[k2] if self.n.o.seats[r] == 1 - d)
        return np.ascontiguousarray(P[rows]).tobytes()

    def cont4(self, k4, P):
        return np.ascontiguousarray(P[self.n.i.rows[k4]])

    def valid_inner(self, k4, d, P):
        """N1 (C6 plug-in point for the inner level)."""
        if (k4, d) not in self.inner.caps:
            return False
        return 'stale-inner' in self.drops or self.inner.valid(k4, d, self.cont4(k4, P))

    def valid_outer(self, k2, d, P):
        """N3 (C6 plug-in point for the outer level)."""
        c = self.outer.get((k2, d))
        if c is None:
            return False
        if 'stale-middle' not in self.drops and c['middle'] != self.middle_rows(k2, d, P):
            return False
        return all(self.valid_inner(k4, d, P) and self.version[(k4, d)] == v for k4, v in c['inner'].items())

    def inner_value(self, d, P):
        def value(k4, w4):
            c = self.inner.caps[(k4, d)]
            if 'inner-old-reach' in self.drops:
                return c['v0'].copy()
            return np.array([envelope(c['kappa'][t], c['w0'], c['v0'][t], w4)[0] for t in range(len(c['v0']))])
        return value

    def certify_outer(self, k2, d, P, w0):
        """Re-certify the inner caps that are invalid, then derive the outer cap. Returns visits (checks, middle)."""
        i = self.n.i
        checks = 0
        for k4 in self.n.kids[k2]:
            if not self.valid_inner(k4, d, P):
                if (k4, d) in self.inner.caps:
                    self.stats['inner_refused'] += 1
                x0, x1 = i.ranges(P, k4)
                checks += self.inner.certify(k4, d, x0, x1, self.cont4(k4, P))
                self.version[(k4, d)] = self.version.get((k4, d), 0) + 1
                self.stats['inner_certifications'] += 1
        o = self.n.o
        nh = o.boundary[k2]['types'][1 - d]
        nd = o.boundary[k2]['types'][d]
        kappa = np.zeros((nd, nh))
        middle = 0
        value = self.inner_value(d, P)
        for h in range(nh):
            kappa[:, h], v = self.n.derive(k2, d, P, np.eye(nh)[h], value)
            middle += v
        v0, v = self.n.derive(k2, d, P, w0, value)
        middle += v
        self.outer[(k2, d)] = dict(kappa=kappa, w0=w0.copy(), v0=v0, middle=self.middle_rows(k2, d, P),
                                   inner={k4: self.version[(k4, d)] for k4 in self.n.kids[k2]}, decisions=0,
                                   born=self.round)
        self.stats['inner_visits'] += checks
        self.stats['derivations'] += 1
        self.stats['derivation_visits'] += middle
        return checks, middle

    def value(self, k2, d, w):
        c = self.outer[(k2, d)]
        return np.array([envelope(c['kappa'][t], c['w0'], c['v0'][t], w)[0] for t in range(len(c['v0']))])

    def leaves(self, d, P):
        """Outer cap values at the current outer reach for every outer state (refuse and re-derive when invalid).
        Returns (leaf dict, check visits, middle visits)."""
        o = self.n.o
        leaf, checks, middle = {}, 0, 0
        for k2 in range(len(o.boundary)):
            w = o.ranges(P, k2)[1 - d]
            if self.valid_outer(k2, d, P):
                self.stats['outer_reused'] += 1
                self.outer[(k2, d)]['decisions'] += 1
            else:
                if (k2, d) in self.outer:
                    self.stats['outer_refused'] += 1
                    old = self.outer[(k2, d)]
                    self.stats['lifetimes'].append((old['decisions'], self.round - old['born']))
                c, m = self.certify_outer(k2, d, P, w)
                checks += c
                middle += m
            for t, v in enumerate(self.value(k2, d, w)):
                leaf[(k2, t)] = v
        return leaf, checks, middle

    def bytes(self):
        return self.inner.bytes() + sum(8*(c['kappa'].size + c['w0'].size + c['v0'].size)
                                        for c in self.outer.values())


def decide(nested, store, P, v_ref, eps, ledger):
    """Arm (c-nested) for one decision: outer caps at the outer cut and the outer trunk max-sum. Arm (b) at the inner
    cut (checks + inner trunk max-sum, its cost recorded as the fallback price) and arm (a) are computed for the
    oracle comparison. `ledger` is a dict of running totals. Returns (full, exact, vhat, accepted, new v_ref)."""
    from envelope_native import ALLOC
    o, i = nested.o, nested.i
    store.round += 1
    br = nested.module.best_responses(nested.game, P)
    full = (float(br[0]), float(br[1]))
    vals4, exact_cost = [], sum(i.range_steps(k4) for k4 in range(len(i.boundary)))
    for k4 in range(len(i.boundary)):
        vals, n = i.exact(k4, *i.ranges(P, k4), np.ascontiguousarray(P[i.rows[k4]]))
        vals4.append(vals)
        exact_cost += n
    exact = []
    for d in (0, 1):
        v, n = i.trunk_value(d, P, {(k4, t): x for k4 in range(len(i.boundary)) for t, x in enumerate(vals4[k4][d])})
        exact.append(v)
        exact_cost += n
    ledger['exact'] += exact_cost
    vhat, accepted, new_ref = [], [], list(v_ref)
    t0 = time.perf_counter()
    mem = ALLOC.start()
    ranges = sum(o.range_steps(k2) for k2 in range(len(o.boundary)))
    ledger['ranges'] += ranges
    fallback = False
    for d in (0, 1):
        leaf, checks, middle = store.leaves(d, P)
        v, n = o.trunk_value(d, P, leaf)
        ledger['checks'] += checks
        ledger['middle'] += middle
        ledger['trunk'] += n
        vhat.append(v)
        ok = v_ref[d] is not None and v <= v_ref[d] + eps
        accepted.append(ok)
        if ok:
            ledger['accepted'] += 1
            if full[d] > v_ref[d] + eps + 1e-12:
                ledger['unsafe'] += 1
        else:
            ledger['rejected'] += 1
            new_ref[d] = exact[d]
            fallback = True
        if v < full[d] - 1e-12:
            ledger['violations'] += 1
        ledger['slack'].append(v - full[d])
    if fallback:
        ledger['fallback'] += exact_cost
    ledger['seconds'] += time.perf_counter() - t0
    if mem is not None:
        ledger['peak'] = max(ledger['peak'], ALLOC.stop(mem))
    return full, exact, vhat, accepted, new_ref


def new_ledger():
    return dict(exact=0, checks=0, middle=0, trunk=0, ranges=0, fallback=0, accepted=0, rejected=0, unsafe=0,
                violations=0, seconds=0., peak=0, slack=[])


def net(ledger):
    """Visits avoided against arm (b) at the inner cut, net of everything arm (c-nested) spends."""
    return ledger['exact'] - (ledger['checks'] + ledger['middle'] + ledger['trunk'] + ledger['ranges']
                              + ledger['fallback'])


# --------------------------------------------------------------------------------------------- regressions
def changes(n, P, rows):
    """Deterministic adversarial edits of the given defender rows: every row pure on action j (clipped), j = 0..,
    and uniform. Yields edited copies of P."""
    counts = n.o.counts
    for j in range(int(max(counts[r] for r in rows)) + 1):
        Q = P.copy()
        for r in rows:
            Q[r] = 0.
            if j < int(max(counts[r] for r in rows)):
                Q[r, min(j, counts[r] - 1)] = 1.
            else:
                Q[r, :counts[r]] = 1./counts[r]
        if not np.array_equal(Q, P):
            yield Q


def region_regressions(n, P, variant, states=None):
    """Outer caps certified at P, then used at every adversarial edit P2 of one zone (the middle-zone defender rows,
    or one inner region's defender rows): reused if the variant deems the cap valid, re-derived otherwise; compared
    with the exact typed BR values at the outer state under P2 (Local.check). `states` restricts the outer states.
    Returns counts."""
    import copy
    o = n.o
    out = dict(cases=0, violations=0, reused=0, worst=0.)
    for k2 in range(len(o.boundary)) if states is None else states:
        if not n.kids[k2]:
            continue
        for d in (0, 1):
            base = NestedStore(n, variant)
            base.certify_outer(k2, d, P, o.ranges(P, k2)[1 - d])
            zones = [sorted(r for r in n.middle[k2] if o.seats[r] == 1 - d)]
            zones += [[int(r) for r in n.i.rows[k4] if o.seats[r] == 1 - d] for k4 in n.kids[k2]]
            for zone in zones:
                if not zone:
                    continue
                for P2 in changes(n, P, zone):
                    store = NestedStore(n, variant)
                    store.inner.caps = copy.deepcopy(base.inner.caps)
                    store.outer, store.version = copy.deepcopy(base.outer), dict(base.version)
                    w2 = o.ranges(P2, k2)[1 - d]
                    if store.valid_outer(k2, d, P2):
                        out['reused'] += 1
                    else:
                        store.certify_outer(k2, d, P2, w2)
                    cap = store.value(k2, d, w2)
                    exact = o.exact(k2, *o.ranges(P2, k2), np.ascontiguousarray(P2[o.rows[k2]]))[0][d]
                    out['cases'] += 1
                    gap = float((exact - cap).max())
                    out['worst'] = max(out['worst'], gap)
                    out['violations'] += int(gap > 1e-12)
    return out
