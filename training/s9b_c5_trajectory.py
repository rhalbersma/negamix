# SPDX-License-Identifier: BSL-1.0
"""S9b: settle findings 2 and 3 with C5's recorded solver trajectories (read as data; no C5 code is imported or run).

Data: results/s9/s9b/c5-trajectory/ (c5_trajectory.json + <instance>__<algo>.npz), written by the separate provenance
extractor extract_c5_trajectory.py, which this module never imports or runs.

1. Key map: C5 infoset keys -> augmented-game rows of s9_augmented.
   * original (player, card, history) -> our 'pre' row (player, (public, card, own));
   * ('F', player, (card, fpub)) -> our 'own' row (player = searcher) or 'riv' row (rival);
   * the k / j action order inside frontier rows follows the manifest's member order: matched member by member
     against our portfolio / witnesses (exact equality on the type's continuation infosets).
   C5 keeps one-option frontier choices (width 1); our augmented game elides them. The map is a bijection between
   our rows and C5's width >= 2 keys, and every unmapped C5 key has width 1 (asserted).
2. First divergence: our engine (four_quadrant_cfr.procedural_round, unchanged) round by round against C5's state at
   t = 1..200: pol_pre, R, Z (PDCFR+), pol, avg_inc, avg. Our average is rescaled to C5's raw weights
   (ours_avg * t^gamma) and, for avg_inc / avg, multiplied by the constant per-infoset scale |I| (the number of
   histories of the row: C5's per-history count when nothing is pruned); R and Z are compared after one constant
   scale per instance (payoff units).
3. Mechanism: C5's average adds w_t * pi_own * sigma once per *visited history* of an infoset. Recomputed from our own
   iterates, a history is visited unless an action of the *other* seat on its path has probability exactly 0
   (C5 prunes those subtrees; own-zero paths are still walked). Counting histories this way must reproduce C5's
   acc_events, and the resulting average must reproduce C5's printed average metrics.
   The same pruning has a regret-side effect: an infoset none of whose histories is visited is not updated at all
   (R and Z frozen; checked on C5's data), whereas the repository engine applies the PDCFR+ discount with a zero
   gain. CFR+ has no discount, so there the two coincide.
Writes results/s9/s9b/c5_trajectory_compare.json.
"""

import json
import sys
from pathlib import Path

import numpy as np

from cfr_optimizer import SCHEDULES, discount
from four_quadrant_cfr import procedural_round
from s9_augmented import AugmentedGame, AugmentedRules, initial, normalized
from s9b_parity import Instance

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'results' / 's9' / 's9b' / 'c5-trajectory'
OUT = ROOT / 'results' / 's9' / 's9b' / 'c5_trajectory_compare.json'
GAME = {'KP3': 'kuhn', 'KP13': 'kuhn13'}
ITERATE = ('pol_pre', 'R', 'Z', 'pol')
AVERAGE = ('avg_inc', 'avg')


def manifest():
    return json.loads((DATA / 'c5_trajectory.json').read_text())


def hist(public):
    """Our public action tuple -> C5's history string (check/bet before a bet, fold/call after)."""
    out, prev = '', None
    for a in public:
        out += ('fc' if prev == 1 else 'cb')[a]
        prev = a
    return out


def c5_key(row):
    tag, p, (public, card, _) = row
    return [p, card, hist(public)] if tag == 'pre' else ['F', p, [card, hist(public)]]


def _member_match(ours, c5_members, convert, tol=1e-15):
    """Permutation perm[our member index] = C5 member index, matching on our member's infosets to `tol` (the
    blueprints agree to 2.2e-16: the mixing is the same formula, evaluated in a different operation order);
    duplicates are matched in order. Returns None when some member has no counterpart."""
    used, perm = set(), []
    for m in ours:
        hit = None
        for j, c in enumerate(c5_members):
            if j in used:
                continue
            if all(np.abs(np.asarray(v, float) - np.asarray(c[convert(k)], float)).max() <= tol
                   for k, v in m.items()):
                hit = j
                break
        if hit is None:
            return None
        used.add(hit)
        perm.append(hit)
    return perm


def c5_members(entry, inst, which_player):
    """Our portfolio / witness dict rebuilt from the manifest's member floats (C5's order, duplicates kept)."""
    plans = inst.portfolio if which_player == inst.s else inst.witnesses(entry['witnesses'])
    rows = entry['searcher_portfolio'] if which_player == inst.s else entry['rival_witnesses']
    c5 = {(r['type'][2], r['type'][1]): r for r in rows}
    convert = lambda k: json.dumps([k[0], k[1][1], hist(k[1][0])])
    out = {}
    for t, members in plans.items():
        r = c5.get((t[1], hist(t[0])))
        if r is None:
            out[t] = members
            continue
        keys = list(members[0])
        out[t] = [{k: np.asarray(m[convert(k)], float) for k in keys} for m in r['members']]
    return out


class Case:
    """One manifest instance: our Instance (C5's equilibrium vertex for KP13), the augmented game, and the key map."""

    def __init__(self, entry, portfolio=None, c5_floats=False):
        self.entry = entry
        label, s, eps = entry['game'], entry['searcher'], entry['eps']
        self.which = entry['witnesses']
        self.inst = Instance(label, GAME[label], s, eps, eq='c5' if label == 'KP13' else 'ours')
        self.s, self.o = s, 1 - s
        self.portfolio = self.inst.portfolio if portfolio is None else portfolio
        W = self.inst.witnesses(self.which)
        if c5_floats:                    # the manifest's member floats instead of ours (they differ by <= 2.2e-16)
            self.portfolio = c5_members(entry, self.inst, s)
            W = c5_members(entry, self.inst, 1 - s)
        self.W = W
        self.rules = AugmentedRules(self.inst.F, s, self.portfolio, W)
        self.game = AugmentedGame(self.rules)
        self.V_R = self.inst.V_R(self.which)[0]
        self.map_members()

    def map_members(self):
        """Per frontier type: our member order -> C5 member order (searcher portfolio, rival witnesses)."""
        convert = lambda k: json.dumps([k[0], k[1][1], hist(k[1][0])])
        self.perm = {}
        for who, plans, rows in ((self.s, self.portfolio, self.entry['searcher_portfolio']),
                                 (self.o, self.W, self.entry['rival_witnesses'])):
            c5 = {}
            for r in rows:
                fpub, card = r['type'][1], r['type'][2]
                c5[(card, fpub)] = r
            for t, members in plans.items():
                public, card, _ = t
                r = c5.get((card, hist(public)))
                if r is None:
                    if len(members) != 1:
                        raise AssertionError(f'type {t} of player {who} missing in C5')
                    continue
                if len(r['members']) != len(members):
                    raise AssertionError(f'type {t}: {len(members)} members, C5 {len(r["members"])}')
                perm = _member_match(members, r['members'], convert)
                if perm is None:
                    raise AssertionError(f'type {t}: members differ from C5')
                self.perm[(who, card, hist(public))] = perm

    def key_map(self, keys, offsets):
        """row_of[c5 index] = our row or -1, plus per-row column permutation (our action a -> C5 column)."""
        c5 = [json.loads(k) for k in keys]
        width = np.diff(offsets)
        index = {json.dumps(k): j for j, k in enumerate(c5)}
        row_of = np.full(len(c5), -1)
        cols = {}
        for i, row in self.game.rows.items():
            k = c5_key(row)
            j = index.get(json.dumps(k))
            if j is None:
                raise AssertionError(f'our row {row} has no C5 key {k}')
            if row_of[j] >= 0:
                raise AssertionError(f'C5 key {k} mapped twice')
            if width[j] != self.game.counts[i]:
                raise AssertionError(f'{k}: width {width[j]} vs ours {self.game.counts[i]}')
            row_of[j] = i
            if row[0] == 'pre':
                cols[i] = np.arange(self.game.counts[i])
            else:
                cols[i] = np.asarray(self.perm[(row[1], k[2][0], k[2][1])])
        unmapped = [c5[j] for j in range(len(c5)) if row_of[j] < 0]
        if any(width[j] != 1 for j in range(len(c5)) if row_of[j] < 0):
            raise AssertionError('an unmapped C5 key has more than one action')
        if sorted(row_of[row_of >= 0].tolist()) != list(range(len(self.game.counts))):
            raise AssertionError('not a bijection onto our rows')
        return c5, row_of, cols, unmapped

    def to_c5(self, arr, row_of, cols, offsets):
        """Our row array -> C5's flattened layout (width-1 keys: probability 1 / their own values left NaN)."""
        out = np.full(offsets[-1], np.nan)
        for j, i in enumerate(row_of):
            if i >= 0:
                out[offsets[j] + cols[i]] = arr[i, :len(cols[i])]
        return out


def visited_counts(game, p_by_seat, seat):
    """Per row of `seat`: the number of histories of the row that C5's walk for `seat` visits, i.e. no action of the
    other seat on the path has probability exactly 0 (policy p_by_seat as seen during that seat's walk)."""
    n = np.zeros(len(game.counts), np.int64)
    game.counting = False

    def visit(ctx):
        actor = ctx.state.actor
        if actor == -1:
            return
        info = game.info(ctx) if actor >= 0 else -1
        if actor == seat:
            n[info] += 1
        for a, child in enumerate(game.children(ctx)):
            if actor >= 0 and actor != seat and p_by_seat[info, a] == 0.:
                continue
            visit(child)
    visit(game.root)
    game.counting = True
    return n


def own_reach(game, p):
    own = np.ones(len(game.counts))
    for i, (parent, a) in enumerate(game.parent_seq):
        if parent >= 0:
            own[i] = own[parent] * p[parent, a]
    return own


def compare(entry, algo, rtol=1e-9, atol=1e-12, T_metrics=True, c5_floats=False, T=None):
    case = Case(entry, c5_floats=c5_floats)
    game, sch = case.game, SCHEDULES[algo]
    run_ = next(r for r in entry['runs'] if r['algo'] == algo)
    z = np.load(DATA / run_['file'])
    offsets = z['offsets']
    c5, row_of, cols, unmapped = case.key_map(z['keys'], offsets)
    seats = np.asarray(game.seats)
    rows_t = {int(t): r for r, t in enumerate(z['t']) if not z['checkpoint'][r]}
    state = initial(game)
    # constant per-infoset scale: the number of histories of each row (C5 counts once per history when none is pruned)
    H = np.zeros(len(game.counts), np.int64)
    ones = np.ones_like(state[0])
    for seat in (0, 1):
        H[seats == seat] = visited_counts(game, ones, seat)[seats == seat]
    gamma = sch.gamma
    scale = None
    by_field, maxdiff, pol_keys = {}, {}, {}
    c5rule = np.zeros_like(state[0])
    ev_ok, ev_bad, ev_n_bad = 0, [], 0
    freeze = [0, 0]
    ratio_ok, ratio_bad = 0, None
    T = run_['T'] if T is None else T
    metrics = {}
    for t in range(1, T + 1):
        pre = state[0].copy()
        # policies as seen in each seat's walk: seat 0 sees pre; seat 1 sees seat 0 updated
        seen = {}
        # seat 1's walk sees seat-0 rows after their update: recorded by an observer
        procedural_round(game, state, sch, t, observe=_Observe(seen, state))
        post = state[0]
        p_seen = {0: pre, 1: seen['p_after_seat0']}
        n_t = np.zeros(len(game.counts), np.int64)
        for seat in (0, 1):
            vc = visited_counts(game, p_seen[seat], seat)
            n_t[seats == seat] = vc[seats == seat]
        w = float(t) ** gamma
        inc_ours = w * pre * own_reach(game, pre)[:, None]       # own rows of either seat use their pre-update policy
        c5rule += n_t[:, None] * inc_ours
        if t in rows_t:
            r = rows_t[t]
            ours = {'pol_pre': pre, 'R': state[1], 'pol': post, 'avg_inc': H[:, None] * inc_ours,
                    'avg': H[:, None] * state[2] * float(t) ** gamma}
            if algo == 'pdcfr+':
                ours['Z'] = np.maximum(0., discount(t, sch.alpha, sch.damping) * state[1] + state[3])
            if scale is None:
                a, b = case.to_c5(state[1], row_of, cols, offsets), z['R'][r]
                m = np.isfinite(b) & (np.abs(a) > 1e-12)
                scale = float(np.median(b[m] / a[m])) if m.any() else 1.
            ev = z['acc_events'][r]
            # C5's regret-side convention: an infoset with no visited history is not updated (R, Z frozen)
            if t > 1:
                for j in range(len(c5)):
                    if ev[j] == 0:
                        sl = slice(offsets[j], offsets[j + 1])
                        same = all(np.array_equal(z[f][r, sl], z[f][r - 1, sl], equal_nan=True) for f in ('R', 'Z'))
                        freeze[0 if same else 1] += 1
            for j, i in enumerate(row_of):
                if i >= 0:
                    if ev[j] == n_t[i]:
                        ev_ok += 1
                    else:
                        if not ev_bad:
                            ev_bad.append(dict(t=t, key=c5[j], c5=int(ev[j]), ours=int(n_t[i])))
                        ev_n_bad += 1
            # per-history accumulation: C5 avg_inc == acc_events * our once-per-infoset increment
            a = case.to_c5(inc_ours * n_t[:, None], row_of, cols, offsets)
            b = z['avg_inc'][r]
            m = np.isfinite(a) & np.isfinite(b)
            if np.allclose(a[m], b[m], rtol=rtol, atol=atol * w):
                ratio_ok += 1
            elif ratio_bad is None:
                ratio_bad = t
            for f in ITERATE + AVERAGE:
                if f not in ours or f not in z.files:
                    continue
                a = case.to_c5(ours[f], row_of, cols, offsets) * (scale if f in ('R', 'Z') else 1.)
                b = z[f][r]
                m = np.isfinite(a) & np.isfinite(b)
                if f.startswith('pol') and m.any():
                    maxdiff[f] = max(maxdiff.get(f, 0.), float(np.abs(a[m] - b[m]).max()))
                    if f == 'pol':
                        for c in np.where(m & (np.abs(a - b) > 1e-9))[0]:
                            k = json.dumps(c5[int(np.searchsorted(offsets, c, side='right') - 1)])
                            pol_keys[k] = pol_keys.get(k, 0) + 1
                if f in by_field:
                    continue
                tol = atol * (w if f.startswith('avg') else 1.) * (abs(scale) if f in ('R', 'Z') else 1.)
                bad = np.where(m & ~np.isclose(a, b, rtol=rtol, atol=tol))[0]
                if len(bad):
                    c = int(bad[0])
                    j = int(np.searchsorted(offsets, c, side='right') - 1)
                    by_field[f] = dict(t=t, field=f, key=c5[j], c5_action=c - int(offsets[j]), ours=float(a[c]),
                                       c5=float(b[c]), c5_previous=float(z[f][r - 1][c]) if r > 0 else None,
                                       acc_events=int(z['acc_events'][r][j]),
                                       our_visited_histories=int(n_t[row_of[j]]) if row_of[j] >= 0 else None)
        if T_metrics and str(t) in run_['metrics']:
            avg_c5 = normalized(c5rule, game.counts)
            metrics[str(t)] = dict(
                c5=run_['metrics'][str(t)],
                ours_avg=float(game.best_responses(normalized(state[2], game.counts))[case.o] - case.V_R),
                ours_cur=float(game.best_responses(normalized(state[0], game.counts))[case.o] - case.V_R),
                c5_rule_avg=float(game.best_responses(avg_c5)[case.o] - case.V_R))
    earliest = lambda fs: min((by_field[f] for f in fs if f in by_field), key=lambda d: d['t'], default=None)
    first = {'iterate': earliest(ITERATE), 'average': earliest(AVERAGE)}
    return dict(instance=f"{entry['game']} s={entry['searcher']} eps={entry['eps']}", witnesses=case.which, algo=algo,
                V_R_ours=case.V_R, V_R_c5=entry['V_R*'], scale=scale, unmapped_width1_keys=len(unmapped),
                c5_floats=c5_floats, rows=len(game.counts), histories_per_row=H.tolist(), first_divergence=first,
                first_divergence_by_field=by_field, max_abs_policy_difference=maxdiff,
                policy_difference_keys=pol_keys,
                zero_event_rows_frozen=freeze[0], zero_event_rows_updated=freeze[1], acc_events_match=ev_ok, acc_events_mismatch=ev_n_bad, acc_events_first_mismatch=ev_bad,
                avg_inc_per_history_rule_iterations=ratio_ok, avg_inc_rule_first_failure=ratio_bad, metrics=metrics)


class _Observe:
    """procedural_round observer: records the policy after seat 0's update (what seat 1's walk sees)."""

    def __init__(self, seen, state):
        self.seen, self.state = seen, state

    def __call__(self, iteration, seat, root, q, weighted, state):
        if seat == 0:
            self.seen['p_after_seat0'] = state[0].copy()


def main():
    out = []
    for entry in manifest()['instances']:
        for algo in ('cfr+', 'pdcfr+'):
            for c5_floats in (False, True):
                rec = compare(entry, algo, c5_floats=c5_floats)
                out.append(rec)
                fd = rec['first_divergence']
                brief = lambda d: d and {k: d[k] for k in ('t', 'field', 'key', 'c5_action', 'ours', 'c5')}
                print(rec['instance'], rec['witnesses'], algo, 'c5 floats' if c5_floats else 'our floats',
                      '| first iterate divergence', brief(fd['iterate']), '| first average divergence',
                      brief(fd['average']), '| pol diffs', rec['max_abs_policy_difference'],
                      '| acc_events ok/bad', rec['acc_events_match'], rec['acc_events_mismatch'],
                      rec['acc_events_first_mismatch'], flush=True)
                for T, m in rec['metrics'].items():
                    print('   T=%s c5 avg %.6e cur %.6e | ours avg %.6e cur %.6e | c5-rule avg %.6e' % (
                        T, m['c5']['avg'], m['c5']['cur'], m['ours_avg'], m['ours_cur'], m['c5_rule_avg']))
    OUT.write_text(json.dumps(dict(description=__doc__, cases=out), indent=1) + '\n')


if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    main()
