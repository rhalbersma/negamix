# SPDX-License-Identifier: BSL-1.0
"""Adversarial exact-oracle tests for the native depth-limited search (tests only; the implementation is not touched).

An independent continuation-game oracle (`ExactContinuation`) is built from `ns.terminals` (absolute chance, player-0
payoff, each seat's last own sequence) and `ns.game_info` (parents, seats, counts, (observation, rank) groups) alone:
no forest, no `Local`, no horizon code. Typed best responses are computed by backward induction over the responding
seat's rows, masses and on-policy values by summing terminals; ranges are rescaled per seat by their maxima, as the
native local solver does. Against it:
  * changing ranges: `Local.check` at random, zero, tiny, underflow-scale and degenerate ranges and random policies
    with exact zeros and tiny probabilities (typed BR and on-policy values, masses, gap, NaN for zero joint mass);
  * frontier replacement: randomized unbalanced growth sequences (random state deepened at every step) and random
    profiles with exact zeros and tiny probabilities; prefix counterfactual values against brute force;
  * optimizer-state transport: the documented semantics of every `transfer` mode (cold, policy, compatible, all,
    average) after randomized expansions, row by row and bitwise;
  * selective re-search: `SelectiveSearch` differentially against an independent exhaustive frontier check (entry
    reaches walked from the profile along own sequence chains, gaps from `ExactContinuation`), on randomized
    deterministic fixtures.
Small games (Kuhn 3/13, Leduc), deterministic, seconds.
"""

import unittest

import numpy as np

from native_search import load

ns = load()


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


def cut_of(search):
    return [int(b['observation']) for b in search.info()['boundary']]


CASES = (('kuhn', 'd1'), ('kuhn13', 'd1'), ('kuhn13', 'd2'), ('leduc', 'd1'), ('leduc', 'd2'), ('leduc', 'round'))


def close(a, b, rel=1e-10, abs_=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.all((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= abs_ + rel*np.abs(b)))


class ChangingRanges(unittest.TestCase):
    def test_local_check_matches_the_independent_oracle(self):
        rng = np.random.default_rng(11)
        for game, horizon in CASES:
            local = ns.Local(game, horizon)
            for r in local.rows():
                o = int(r['observation'])
                ex = ExactContinuation(game, horizon, o)
                t0, t1 = ex.types
                cases = [(rng.random(t0), rng.random(t1)),
                         (np.where(rng.random(t0) < .4, 0., rng.random(t0)), np.where(rng.random(t1) < .4, 0., rng.random(t1))),
                         (np.r_[1e-12, rng.random(t0 - 1)], np.r_[rng.random(t1 - 1), 1e-300]),
                         (1e-200*rng.random(t0), 1e-200*rng.random(t1)),               # underflow scale, both seats
                         (np.r_[2.5e-308, np.zeros(t0 - 1)], rng.random(t1)),           # smallest safe maximum
                         (np.zeros(t0), rng.random(t1))]                                # zero joint mass
                for k, (r0, r1) in enumerate(cases):
                    pol = random_policy(ex.counts, ex.A, rng, zeros=.3, tiny=.2)
                    mine = ex.evaluate(pol, r0, r1)
                    chk = local.check(o, np.ascontiguousarray(r0), np.ascontiguousarray(r1), np.ascontiguousarray(pol))
                    label = (game, horizon, o, k)
                    self.assertTrue(close(chk['gap'], mine['gap']), (label, chk['gap'], mine['gap']))
                    for s in (0, 1):
                        m = mine[f'mass{s}'] > 0
                        self.assertTrue(close(chk[f'mass{s}'], mine[f'mass{s}']), label)
                        self.assertTrue(close(chk[f'values{s}'][m], mine[f'values{s}'][m]), (label, s))
                        self.assertTrue(close(chk[f'onpolicy{s}'][m], mine[f'onpolicy{s}'][m]), (label, s))
                        self.assertTrue(np.all(chk[f'values{s}'][~m] == 0) and np.all(chk[f'onpolicy{s}'][~m] == 0))

    @unittest.expectedFailure
    def test_a_subnormal_range_maximum_keeps_the_gap_and_the_opponent_values(self):
        # DEFECT (reported, not fixed here): `ContinuationSolver::set_ranges` (cpp/include/negamix/search/evaluators.hpp,
        # `scale = top > 0. ? 1. / top : 0.`) rescales by the reciprocal of the seat's range maximum. For a positive
        # maximum below 1/DBL_MAX (about 5.56e-309, i.e. subnormal) the reciprocal overflows to inf: the rescaled
        # range becomes inf/NaN, the OPPONENT's masses become inf/NaN, its typed values NaN, and the gap NaN although
        # every quantity is scale-invariant and defined. `Local.solve` returns NaN values the same way, so inside a
        # search such a boundary state would hand NaN typed values to the other seat's prefix update. Dividing
        # (x / top) instead of multiplying by 1 / top would be exact for every positive top.
        local = ns.Local('kuhn', 'd1')
        r = local.rows()[0]
        o = int(r['observation'])
        ex = ExactContinuation('kuhn', 'd1', o)
        pol = random_policy(ex.counts, ex.A, np.random.default_rng(13))
        r0, r1 = np.array([1e-310, 1e-310, 0.]), np.array([.3, 1., .5])
        mine = ex.evaluate(pol, r0, r1)
        chk = local.check(o, r0, r1, np.ascontiguousarray(pol))
        self.assertTrue(np.all(np.isfinite(chk['values1'])) and np.all(np.isfinite(chk['mass1'])))
        self.assertTrue(close(chk['gap'], mine['gap']))

    def test_gap_is_invariant_to_rescaling_down_to_underflow(self):
        rng = np.random.default_rng(12)
        for game, horizon in (('kuhn13', 'd2'), ('leduc', 'd2')):
            local = ns.Local(game, horizon)
            for r in local.rows():
                o = int(r['observation'])
                n = len(r['rows'])
                b = next(b for b in ns.Search(game, 'procedural', horizon, 'profile').info()['boundary']
                         if int(b['observation']) == o)
                r0, r1 = rng.random(b['types'][0]), rng.random(b['types'][1])
                pol = random_policy(np.asarray(ns.game_info(game)['counts'])[np.asarray(r['rows'])],
                                    int(ns.game_info(game)['width']), rng)
                ref = local.check(o, r0, r1, pol)['gap']
                for c0, c1 in ((1e-150, 1e-150), (1e-300, 1.), (1e300, 1e-300)):   # normal floats: no precision loss
                    g = local.check(o, np.ascontiguousarray(c0*r0), np.ascontiguousarray(c1*r1), pol)['gap']
                    self.assertTrue(close(g, ref, rel=1e-9), (game, o, c0, c1, g, ref, n))


class FrontierReplacement(unittest.TestCase):
    def test_random_unbalanced_growth_preserves_prefix_counterfactual_values(self):
        for game, start, seed in (('kuhn13', 'd1', 0), ('leduc', 'd1', 1), ('leduc', 'round', 2)):
            rng = np.random.default_rng(seed)
            info = ns.game_info(game)
            counts, width = np.asarray(info['counts']), int(info['width'])
            p = random_policy(counts, width, rng, zeros=.25, tiny=.25)
            brute = [ns.brute_counterfactual_values(game, p, s) for s in (0, 1)]
            roots = [ns.counterfactual_values(game, p, s)[0] for s in (0, 1)]
            horizon = cut_of(ns.Search(game, 'procedural', start, 'profile', blueprint=p))
            steps = 0
            while True:
                search = ns.Search(game, 'procedural', horizon if horizon else 'full', 'profile', blueprint=p)
                active = np.asarray(search.info()['active'], bool)
                for s in (0, 1):
                    root, q = search.seat_backup(p, s)
                    self.assertLess(np.abs(q[active] - brute[s][active]).max(), 1e-12, (game, horizon, s))
                    self.assertAlmostEqual(root, roots[s], delta=1e-12)
                if not horizon or steps >= 12:
                    break
                horizon = list(ns.deepen_at(game, horizon, horizon[int(rng.integers(len(horizon)))]))
                steps += 1
            self.assertGreater(steps, 2)


class Transport(unittest.TestCase):
    MODES = ('cold', 'policy', 'compatible', 'all', 'average')

    def setup(self, game, horizon, seed):
        old = ns.Search(game, 'procedural', horizon, 'nested', nested_iterations=32)
        old.advance(3 + seed)
        rng = np.random.default_rng(seed)
        grown = cut_of(old)
        for _ in range(1 + seed % 2):
            if grown:
                grown = list(ns.deepen_at(game, grown, grown[int(rng.integers(len(grown)))]))
        return old, grown

    def test_every_mode_carries_exactly_its_documented_state(self):
        for game, horizon, seed in (('kuhn13', 'd1', 0), ('kuhn13', 'd2', 1), ('leduc', 'd1', 2), ('leduc', 'round', 3)):
            old, grown = self.setup(game, horizon, seed)
            st = old.state()
            active = np.asarray(old.info()['active'], bool)
            compatible = np.asarray(old.info()['compatible'], bool)
            counts = np.asarray(ns.game_info(game)['counts'])
            for mode in self.MODES:
                new = ns.Search(game, 'procedural', grown if grown else 'full', 'nested', nested_iterations=32)
                fresh = new.state()
                carried = np.sort(np.asarray(new.transfer(old, mode), int))
                after = new.state()
                new_active = np.asarray(new.info()['active'], bool)
                label = (game, horizon, seed, mode)
                if mode == 'cold':
                    expect = np.zeros(0, int)
                elif mode == 'policy':
                    expect = np.zeros(0, int)
                elif mode == 'compatible':
                    expect = np.flatnonzero(active & compatible)
                elif mode == 'all':
                    expect = np.flatnonzero(active)
                else:
                    expect = np.flatnonzero(active | (np.asarray(st['continuation_mask'], bool) & new_active))
                self.assertTrue(np.array_equal(carried, expect), label)
                copy_current = active if mode != 'cold' else np.zeros_like(active)
                memory = np.zeros_like(active)
                memory[carried] = True
                for i in np.flatnonzero(new_active):
                    if mode == 'average' and memory[i] and not active[i]:
                        num = st['continuation_average'][i]
                        tot = num[:counts[i]].sum()
                        want = np.zeros_like(num)
                        want[:counts[i]] = num[:counts[i]]/tot if tot > 0 else 1./counts[i]
                        self.assertTrue(np.allclose(after['current'][i], want, atol=1e-15), (label, i))
                        self.assertTrue(np.array_equal(after['average'][i], num), (label, i))
                        self.assertEqual(after['clock'][i], st['rounds'], (label, i))
                        self.assertTrue(np.all(after['regret'][i] == 0) and np.all(after['innovation'][i] == 0))
                        continue
                    self.assertTrue(np.array_equal(after['current'][i], st['current'][i] if copy_current[i] else fresh['current'][i]),
                                    (label, i, 'current'))
                    if mode == 'average' and memory[i]:
                        self.assertTrue(np.array_equal(after['average'][i], st['average'][i]), (label, i))
                        self.assertEqual(after['clock'][i], st['clock'][i])
                        self.assertTrue(np.all(after['regret'][i] == 0) and np.all(after['innovation'][i] == 0))
                    elif memory[i]:
                        for key in ('regret', 'average', 'innovation'):
                            self.assertTrue(np.array_equal(after[key][i], st[key][i]), (label, i, key))
                        self.assertEqual(after['clock'][i], st['clock'][i])
                    else:
                        for key in ('regret', 'average', 'innovation', 'clock'):
                            self.assertTrue(np.array_equal(after[key][i], fresh[key][i]), (label, i, key))

    def test_transfer_is_deterministic_and_refuses_a_shrinking_prefix(self):
        old, grown = self.setup('leduc', 'd1', 2)
        runs = []
        for _ in range(2):
            new = ns.Search('leduc', 'procedural', grown, 'nested', nested_iterations=32)
            new.transfer(old, 'all')
            new.advance(3)
            runs.append(new.stitch_accumulated())
        self.assertTrue(np.array_equal(*runs))
        with self.assertRaises(ValueError):
            ns.Search('leduc', 'procedural', 'd1', 'nested', nested_iterations=32).transfer(
                ns.Search('leduc', 'procedural', 'd2', 'nested', nested_iterations=32), 'all')


class SelectiveDifferential(unittest.TestCase):
    """`SelectiveSearch` (the exhaustive frontier check, the documented correctness oracle) against an independent
    re-check of every certificate it issues: entry reaches walked from the deployed profile, gaps from
    `ExactContinuation`, never `Local` or `boundary_values`."""

    FIXTURES = [(g, h, sel, tau, rounds, budget) for g, h, sel, tau, rounds, budget in (
        ('kuhn13', 'd1', 'dfs', 1e-2, 4, 6), ('kuhn13', 'd2', 'largest-gap', 3e-2, 6, 6),
        ('leduc', 'd1', 'largest-gap', 1e-1, 4, 3), ('leduc', 'd2', 'dfs', 1e-2, 6, 3),
        ('leduc', 'round', 'dfs', 5e-2, 4, 2), ('kuhn', 'd1', 'dfs', 0., 3, 8))]

    def test_every_certificate_and_decision_agrees_with_the_independent_oracle(self):
        from selective_expansion import SelectiveSearch
        for game, horizon, select, tau, rounds, budget in self.FIXTURES:
            s = SelectiveSearch(game, horizon, tau=tau, select=select)
            calls = []
            certify = s.certify

            def spy(profile, certify=certify, s=s, calls=calls):
                out = certify(profile)
                calls.append((list(s.horizon), np.array(profile), out))
                return out
            s.certify = spy
            record = s.run(rounds=rounds, max_expansions=budget)
            self.assertEqual(len(calls), len(record['steps']))
            for (horizon_k, profile, cert), step in zip(calls, record['steps']):
                oracle = {}
                for o in horizon_k:
                    gap, _ = ExactContinuation(game, horizon_k, o).gap_of_profile(profile)
                    oracle[o] = ('unreached' if not np.isfinite(gap) else 'certified' if gap <= tau else 'uncertified', gap)
                label = (game, horizon, select, tau, horizon_k)
                self.assertEqual(sorted(oracle), sorted(cert), label)
                for o in oracle:
                    self.assertEqual(oracle[o][0], cert[o][0], (label, o, oracle[o], cert[o]))
                    self.assertTrue(close(cert[o][1], oracle[o][1], rel=1e-9), (label, o))
                bad = [o for o, (st, _) in oracle.items() if st == 'uncertified']
                if step['expanded'] is not None:
                    want = s.order(bad)[0] if select == 'dfs' else max(s.order(bad), key=lambda o: oracle[o][1])
                    self.assertEqual(step['expanded'], want, label)
            final = calls[-1][2]
            self.assertEqual(record['certified'], all(st != 'uncertified' for st, _ in final.values()))
            self.assertEqual(sorted(record['uncertified']), sorted(o for o, (st, _) in final.items() if st == 'uncertified'))


if __name__ == '__main__':
    unittest.main()
