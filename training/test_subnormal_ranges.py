# SPDX-License-Identifier: BSL-1.0
"""Engine 0.1.1: subnormal range maxima in the exact local check and solve, against an independent exact oracle.

Regression for the defect found by the adversarial tests of claude/native-adversarial (PR #109, head c9c22fe,
training/test_adversarial_oracles.py,
`ChangingRanges.test_a_subnormal_range_maximum_keeps_the_gap_and_the_opponent_values`, pinned there as an expected
failure): `ContinuationSolver::set_ranges` rescaled by 1 / top, which overflows for a positive maximum
top < 1 / DBL_MAX (about 5.56e-309), so the rival's masses became inf/NaN and the gap NaN.

`ExactContinuation`, `random_policy` and `close` below are copied unchanged from that file (BSL-1.0, same repository):
an oracle built from `ns.terminals` and `ns.game_info` only (no forest, no Local, no horizon code).

Tests (Kuhn d1, Kuhn13 d1, Leduc d2; deterministic, seconds):
  * every positive range maximum, ordinary to the smallest subnormal (4.9e-324), including just above and below
    1 / DBL_MAX, for either seat: the exact check equals the oracle (gap, typed values, masses, on-policy values);
  * a fixed-rule local solve at a subnormal range is finite, reaches its tolerance and equals the solve at the
    rescaled range;
  * zero versus positive subnormal, both directions: zero joint mass is unreached (NaN gap, zero rival masses and
    values); a positive subnormal range is reached and finite;
  * with NEGAMIX_REFERENCE_BUILD pointing at a 78c19ed build of negamix_search: on ordinary ranges (and normal tiny
    maxima) the check and the solve are bitwise identical to engine 0.1.0 (the reciprocal path is unchanged).
"""

import json
import os
import subprocess
import sys
import unittest

import numpy as np

from native_search import load

ns = load()


# ---- copied from claude/native-adversarial training/test_adversarial_oracles.py (c9c22fe), unchanged ----
class ExactContinuation:
    """The continuation game below one boundary public state, evaluated independently of the search code."""

    def __init__(self, game, horizon, observation):
        info = ns.game_info(game)
        self.A = int(info['width'])
        groups, parents, seats = np.asarray(info['groups']), np.asarray(info['parents']), np.asarray(info['seats'])
        self.counts_all, self.parents, self.groups = np.asarray(info['counts']), parents, groups
        local = ns.Local(game, horizon)
        rows = next(np.asarray(r['rows']) for r in local.rows() if int(r['observation']) == observation)
        b = next(b for b in ns.Search(game, 'procedural', horizon, 'profile').info()['boundary']
                 if int(b['observation']) == observation)
        self.types = tuple(int(t) for t in b['types'])
        channel_to_type = [{int(c): t for t, c in enumerate(b[f'channels{s}'])} for s in (0, 1)]
        self.rows, self.n = rows, len(rows)
        index = {int(r): j for j, r in enumerate(rows)}
        self.seats, self.counts = seats[rows], self.counts_all[rows]
        term = ns.terminals(game)
        seq = np.asarray(term['seq'])
        inside = np.isin(seq[:, :, 0], rows).any(1)
        H = np.flatnonzero(inside)
        self.chance, self.payoff = np.asarray(term['chance'])[H], np.asarray(term['payoff'])[H]
        L = 1
        chains, prefix_chains, typ, last = [[], []], [[], []], np.zeros((len(H), 2), int), np.full((len(H), 2), -1)
        for k, h in enumerate(H):
            for s in (0, 1):
                row, a = int(seq[h, s, 0]), int(seq[h, s, 1])
                if row < 0:
                    raise ValueError('a seat without an own sequence on a terminal below the boundary')
                chain, top = [], row
                while row >= 0 and row in index:
                    chain.append(index[row]*self.A + a)
                    top = row
                    row, a = int(parents[row, 0]), int(parents[row, 1])
                pre = []                                  # own sequence chain above the boundary (global flat)
                while row >= 0:
                    pre.append(row*self.A + a)
                    row, a = int(parents[row, 0]), int(parents[row, 1])
                typ[k, s] = channel_to_type[s][int(groups[top, 1])]
                last[k, s] = chain[0] if chain else -1
                chains[s].append(chain)
                prefix_chains[s].append(pre)
                L = max(L, len(chain), len(pre))
        pad = self.n*self.A
        self.idx = [np.array([c + [pad]*(L - len(c)) for c in chains[s]]) for s in (0, 1)]
        self.prefix_chains = prefix_chains
        self.type, self.last = typ, last
        depth = {}
        for j, r in enumerate(rows):
            d, g = 0, int(r)
            while int(parents[g, 0]) in index:
                g = int(parents[g, 0])
                d += 1
            depth[j] = d
        self.levels = []
        for s in (0, 1):
            mine = [j for j in range(self.n) if self.seats[j] == s]
            out = []
            for d in sorted({depth[j] for j in mine}, reverse=True):
                js = [j for j in mine if depth[j] == d]
                par = [index[int(parents[rows[j], 0])]*self.A + int(parents[rows[j], 1])
                       if int(parents[rows[j], 0]) in index else -1 for j in js]
                rt = [channel_to_type[s][int(groups[rows[j], 1])] for j in js]
                out.append((np.array(js), np.array(par), np.array(rt)))
            self.levels.append(out)
        legal = np.zeros((self.n, self.A), bool)
        for j, c in enumerate(self.counts):
            legal[j, :c] = True
        self.legal = legal

    def own(self, policy, s):
        flat = np.append(np.asarray(policy, float).reshape(-1), 1.)
        return flat[self.idx[s]].prod(1)

    def evaluate(self, policy, r0, r1):
        """Typed values (BR and on-policy, conditional), masses (at ranges rescaled to max 1) and the gap."""
        x = []
        for r in (r0, r1):
            r = np.asarray(r, float)
            m = r.max() if len(r) else 0.
            x.append(r/m if m > 0 else np.zeros_like(r))
        uni = self.legal/self.legal.sum(1, keepdims=True)
        out = {}
        reach = [x[s][self.type[:, s]]*self.own(policy, s) for s in (0, 1)]
        ureach = [x[s][self.type[:, s]]*self.own(uni, s) for s in (0, 1)]
        Z = float((self.chance*ureach[0]*ureach[1]).sum())
        total = 0.
        for s in (0, 1):
            sign = 1. if s == 0 else -1.
            opp = reach[1 - s]
            mass = np.bincount(self.type[:, s], self.chance*self.own(uni, s)*ureach[1 - s], minlength=self.types[s])
            on = np.bincount(self.type[:, s], self.chance*self.own(policy, s)*opp*sign*self.payoff, minlength=self.types[s])
            w = self.chance*opp*sign*self.payoff
            q = np.zeros(self.n*self.A + 1)
            inside = self.last[:, s] >= 0
            np.add.at(q, self.last[inside, s], w[inside])
            best = np.bincount(self.type[~inside, s], w[~inside], minlength=self.types[s]).astype(float)
            for js, par, rt in self.levels[s]:
                Q = np.where(self.legal[js], q[:-1].reshape(self.n, self.A)[js], -np.inf).max(1)
                nested = par >= 0
                np.add.at(q, par[nested], Q[nested])
                np.add.at(best, rt[~nested], Q[~nested])
            defined = mass > 0
            out[f'mass{s}'] = mass
            out[f'values{s}'] = np.where(defined, best/np.where(defined, mass, 1.), 0.)
            out[f'onpolicy{s}'] = np.where(defined, on/np.where(defined, mass, 1.), 0.)
            total += float(x[s] @ best)
        out['gap'] = total/Z if Z > 0 else float('nan')
        return out

    def gap_of_profile(self, p):
        """Gap of a complete profile's continuation at the entry reaches the profile itself induces (own sequence
        chains above the boundary walked from p directly)."""
        flat = np.asarray(p, float).reshape(-1)
        x = [np.zeros(self.types[s]) for s in (0, 1)]
        for s in (0, 1):
            for k, pre in enumerate(self.prefix_chains[s]):
                v = float(np.prod(flat[pre])) if pre else 1.
                t = self.type[k, s]
                if x[s][t] and abs(x[s][t] - v) > 1e-12*max(1., v):
                    raise AssertionError('entry reach of one type differs between its histories')
                x[s][t] = v
        return self.evaluate(p[self.rows], x[0], x[1])['gap'], x


def random_policy(counts, width, rng, zeros=0., tiny=0.):
    p = np.zeros((len(counts), width))
    for i, c in enumerate(counts):
        v = rng.dirichlet(np.ones(c))
        if c > 1 and rng.random() < zeros:
            v[rng.integers(c)] = 0.
        if c > 1 and rng.random() < tiny:
            v[rng.integers(c)] = 1e-15
        p[i, :c] = v/v.sum()
    return p



def close(a, b, rel=1e-10, abs_=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.all((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= abs_ + rel*np.abs(b)))
# ---- end of copy ----

CASES = (('kuhn', 'd1'), ('kuhn13', 'd1'), ('leduc', 'd2'))
TOPS = (1., .37, 2.2250738585072014e-308, 1e-300, 5.6e-309, 5.5e-309, 1e-310, 1e-320, 5e-324)


def boundary(game, horizon):
    return {int(b['observation']): b for b in ns.Search(game, 'procedural', horizon, 'profile').info()['boundary']}


class SubnormalRanges(unittest.TestCase):
    def test_every_positive_maximum_matches_the_oracle(self):
        with np.errstate(over="ignore"):
            self.assertTrue(np.isinf(np.float64(1.)/np.float64(5.5e-309)) and np.isfinite(1./5.6e-309))
        rng = np.random.default_rng(31)
        for game, horizon in CASES:
            local = ns.Local(game, horizon)
            for r in local.rows():
                o = int(r['observation'])
                ex = ExactContinuation(game, horizon, o)
                pol = random_policy(ex.counts, ex.A, rng, zeros=.3, tiny=.2)
                for top in TOPS:
                    for seat in (0, 1):
                        tiny = np.where(rng.random(ex.types[seat]) < .4, 0., rng.random(ex.types[seat]))
                        tiny[rng.integers(len(tiny))] = 1.
                        tiny = np.where(tiny == tiny.max(), top, tiny*top)          # maximum exactly top
                        other = rng.random(ex.types[1 - seat]) + .05
                        r0, r1 = (tiny, other) if seat == 0 else (other, tiny)
                        mine = ex.evaluate(pol, r0, r1)
                        chk = local.check(o, np.ascontiguousarray(r0), np.ascontiguousarray(r1), np.ascontiguousarray(pol))
                        label = (game, o, top, seat)
                        self.assertTrue(np.isfinite(chk['gap']), label)
                        self.assertTrue(close(chk['gap'], mine['gap'], rel=1e-9), (label, chk['gap'], mine['gap']))
                        for s in (0, 1):
                            m = mine[f'mass{s}'] > 0
                            self.assertTrue(np.all(np.isfinite(chk[f'mass{s}'])) and np.all(np.isfinite(chk[f'values{s}'])))
                            self.assertTrue(close(chk[f'mass{s}'], mine[f'mass{s}'], rel=1e-9), (label, s))
                            self.assertTrue(close(chk[f'values{s}'][m], mine[f'values{s}'][m], rel=1e-9), (label, s))
                            self.assertTrue(close(chk[f'onpolicy{s}'][m], mine[f'onpolicy{s}'][m], rel=1e-9), (label, s))

    def test_local_solve_at_a_subnormal_maximum(self):
        for game, horizon in CASES:
            local = ns.Local(game, horizon)
            for o, b in list(boundary(game, horizon).items())[:2]:
                x1 = np.linspace(1., .2, b['types'][1])
                sub = local.solve(o, np.full(b['types'][0], 1e-310), x1, 256, 1e-2, 16)
                ref = local.solve(o, np.ones(b['types'][0]), x1, 256, 1e-2, 16)
                self.assertTrue(np.isfinite(sub['gap']) and sub['gap'] <= 1e-2, (game, o, sub['gap']))
                for s in (0, 1):
                    self.assertTrue(np.all(np.isfinite(sub[f'values{s}'])))
                self.assertTrue(np.array_equal(sub['policy'], ref['policy']))     # {1e-310, ...} rescales to {1, ...}

    def test_zero_and_positive_subnormal_are_distinct_both_ways(self):
        for game, horizon in CASES:
            local = ns.Local(game, horizon)
            for o, b in boundary(game, horizon).items():
                ex = ExactContinuation(game, horizon, o)
                pol = random_policy(ex.counts, ex.A, np.random.default_rng(o))
                p = np.ascontiguousarray(pol)
                n0, n1 = b['types']
                for zero_seat in (0, 1):
                    x = [np.linspace(1., .3, n0), np.linspace(.4, 1., n1)]
                    x[zero_seat] = np.zeros(len(x[zero_seat]))
                    z = local.check(o, x[0], x[1], p)
                    self.assertTrue(np.isnan(z['gap']), (game, o, zero_seat))
                    rival = 1 - zero_seat
                    self.assertTrue(np.all(z[f'mass{rival}'] == 0) and np.all(z[f'values{rival}'] == 0))
                    x[zero_seat] = np.full(len(x[zero_seat]), 5e-324)      # the smallest positive double
                    sub = local.check(o, x[0], x[1], p)
                    self.assertTrue(np.isfinite(sub['gap']), (game, o, zero_seat))
                    self.assertTrue(close(sub['gap'], ex.evaluate(pol, x[0], x[1])['gap'], rel=1e-9))


REFERENCE = os.environ.get('NEGAMIX_REFERENCE_BUILD')
FIXTURE = """
import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import negamix_search as ns
out = []
rng = np.random.default_rng(7)
for game, horizon in (('kuhn', 'd1'), ('kuhn13', 'd1'), ('leduc', 'd2'), ('leduc', 'round'), ('ld6', 'd2')):
    local = ns.Local(game, horizon)
    info = ns.Search(game, 'procedural', horizon, 'profile').info()['boundary']
    for r, b in zip(local.rows(), info):
        o = int(r['observation'])
        counts = np.asarray(ns.game_info(game)['counts'])[np.asarray(r['rows'])]
        width = int(ns.game_info(game)['width'])
        p = np.zeros((len(counts), width))
        for i, c in enumerate(counts):
            p[i, :c] = rng.dirichlet(np.ones(c))
        for scale in (1., .37, 1e-300, 7e-301):
            x0 = scale*(rng.random(b['types'][0]) + .01)
            x1 = rng.random(b['types'][1]) + .01
            chk = local.check(o, x0, x1, p)
            row = [chk['gap']] + [float(v) for s in (0, 1) for k in ('values', 'mass', 'onpolicy') for v in chk[f'{k}{s}']]
            if game != 'ld6' or scale == 1.:
                sol = local.solve(o, x0, x1, 64, 1e-2, 16)
                row += [float(v) for v in np.asarray(sol['policy']).ravel()] + [sol['gap'], float(sol['iterations'])]
            out.append([float(v).hex() for v in row])
print(json.dumps(out))
"""


@unittest.skipUnless(REFERENCE, 'set NEGAMIX_REFERENCE_BUILD to the directory of a 78c19ed negamix_search build')
class ReferenceParity(unittest.TestCase):
    def test_ordinary_ranges_are_bitwise_unchanged(self):
        new_dir = os.path.dirname(ns.__file__)
        runs = [json.loads(subprocess.run([sys.executable, '-c', FIXTURE, d], capture_output=True, text=True,
                                          check=True).stdout) for d in (REFERENCE, new_dir)]
        self.assertGreater(len(runs[0]), 50)
        self.assertEqual(runs[0], runs[1])                     # every value, bit for bit (float.hex)


if __name__ == '__main__':
    unittest.main()
