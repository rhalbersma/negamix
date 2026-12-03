# SPDX-License-Identifier: BSL-1.0
"""S7 follow-up diagnostics (F1 here, F2-F3 follow; F4 is docs only). PDCFR+ (alpha 2.3, beta 0, gamma 5, alternating) is unchanged,
tau = 1e-2 throughout; every number is exact (native best responses, `Local.check`). No search run and no training
is done here: F1 reads the archived deployed profiles.

F1  static anatomy of the archived S7e in-search deployments (LD6, seed 0; `s7/s7c/profiles`, S6 cold from
    `s6/s6b/profiles`), to explain the 7.86-milli deployment of d2 mixed compat k = 4:
    * the exact performance-difference split of 2 x exploitability over prefix public states and boundary
      continuations, per seat (the exploiter's gain by public state; the parts sum to NashConv, checked);
    * per boundary state, the exact conditional saddle gap of the deployed continuation average at the deployed
      prefix ranges, and the exploitability after substituting a tight exact re-solve (fresh nested PDCFR+ to
      1e-7, at most 2,048 iterations) at those ranges: at one state at a time and at all states (hand-off control;
      d2 only, to keep the CPU cost to minutes);
    * cross-substitution: the compat-4 prefix with another run's continuation average, and vice versa;
    * the same anatomy for the other archived outliers (S7c values mode: weighted 9.0, search 2.2 milli at d2);
    * the fade weights of the complete-strategy average by round (how much early, warm-started solves can weigh).
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from decompose_deployed_loss import continuation_regions
from native_search import contiguous, load
from search_diagnostics import Diagnostics

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'native-search'/'s7-followup'
TAU = 1e-2
RESOLVE = dict(iterations=2048, tolerance=1e-7, check=64)
S7C = ROOT/'results'/'native-search'/'s7'/'s7c'/'profiles'
S6B = ROOT/'results'/'native-search'/'s6'/'s6b'/'profiles'


def fade_weights(rounds):
    """Weight of round t in the complete-strategy average after `rounds` rounds: prod_{s > t} ((s - 1)/s)^5."""
    w = np.array([np.prod([((s - 1)/s)**5 for s in range(t + 1, rounds + 1)]) for t in range(1, rounds + 1)])
    return w/w.sum()


def region_split(ns, game, diag, policy, active, regions):
    """Exact performance-difference split of NashConv: per seat, prefix gains by public state and continuation gains
    by boundary state (own reach under policy x (max_a Q^BR - sum_a sigma Q^BR), Q^BR counterfactual values with the
    exploiting seat's best-response continuation)."""
    own = ns.reach_statistics(game, contiguous(policy))['own']
    row_region = np.full(len(diag.counts), -1)
    for b, rows in regions.items():
        row_region[sorted(rows)] = b
    prefix = {}
    states = {b: [0., 0.] for b in regions}
    total = 0.
    for seat in (0, 1):
        _, q = diag.best_response(policy, seat)
        for i in np.flatnonzero(diag.seats == seat):
            n = diag.counts[i]
            gain = float(own[i]*(q[i, :n].max() - policy[i, :n] @ q[i, :n]))
            total += gain
            if active[i]:
                o = int(diag.groups[i, 0])
                prefix.setdefault(o, [0., 0.])[seat] += gain
            else:
                states[int(row_region[i])][seat] += gain
    br = ns.best_responses(game, contiguous(policy))
    return dict(prefix={int(o): v for o, v in prefix.items() if max(abs(v[0]), abs(v[1])) > 0},
                prefix_total=[sum(v[s] for v in prefix.values()) for s in (0, 1)],
                states={int(b): v for b, v in states.items()}, total=total,
                nashconv=float(br[0] + br[1]))


def anatomy(ns, game, horizon, policy, resolve=True):
    """Deployed-average anatomy: region split, per-state conditional gap at the deployed ranges, re-solve
    substitutions."""
    reference = np.load(ROOT/'results'/'native-search'/'reference'/f'{game}.npz')['policy']
    diag = Diagnostics(game, reference)
    info = ns.Search(game, 'procedural', horizon, 'profile').info()
    regions = continuation_regions(ns.game_info(game), info)
    split = region_split(ns, game, diag, policy, np.asarray(info['active']), regions)
    local = ns.Local(game, horizon)
    rows = {int(r['observation']): np.asarray(r['rows']) for r in local.rows()}
    ranged = ns.Search(game, 'procedural', horizon, 'profile').boundary_values(contiguous(policy), 0)
    base = ns.exploit(game, contiguous(policy))
    resolved = policy.copy()
    states = []
    for item in ranged:
        o = int(item['observation'])
        r0, r1 = np.ascontiguousarray(item['range0']), np.ascontiguousarray(item['range1'])
        pol = np.ascontiguousarray(policy[rows[o]])
        chk = local.check(o, r0, r1, pol)
        st = dict(observation=o, range_mass=[float(r0.sum()), float(r1.sum())], deployed_gap=float(chk['gap']),
                  continuation_gain=split['states'][o])
        if resolve:
            sol = local.solve(o, r0, r1, RESOLVE['iterations'], RESOLVE['tolerance'], RESOLVE['check'])
            one = policy.copy()
            one[rows[o]] = sol['policy']
            resolved[rows[o]] = sol['policy']
            st.update(resolve_gap=float(sol['gap']), resolve_iterations=int(sol['iterations']),
                      exploit_resolve_here=float(ns.exploit(game, contiguous(one))))
        states.append(st)
    return dict(exploit=float(base), exploit_resolve_all=float(ns.exploit(game, contiguous(resolved))) if resolve else None,
                split=split, states=states, rows=rows)


def archived(game, horizon):
    """Deployed complete-strategy averages after 32 rounds, seed-0 networks (S6 cold is network-independent)."""
    out = {'cold (S6)': np.load(S6B/f'{game}-{horizon}-ck0.npz')['cold']}
    for arm in ('original', 'mixed'):
        with np.load(S7C/f'{game}-{horizon}-0-{arm}.npz') as d:
            out[f'{arm} check'] = d['check']
        with np.load(S7C/f'{game}-{horizon}-0-{arm}-warm.npz') as d:
            for mode in ('init', 'compat4', 'compat16'):
                out[f'{arm} {mode}'] = d[mode]
    for arm in ('weighted', 'search'):   # the other two outliers of the archived LD6 deployments (S7c values mode)
        with np.load(S7C/f'{game}-{horizon}-0-{arm}.npz') as d:
            out[f'{arm} values'] = d['values']
    return out


def f1(args):
    ns = load()
    game = 'ld6'
    result = dict(game=game, rounds=32, tau=TAU, resolve=RESOLVE, fade_weights=fade_weights(32).tolist(), cuts={})
    for horizon in ('d2', 'd4'):
        profiles = archived(game, horizon)
        runs = {}
        for name, policy in profiles.items():
            a = anatomy(ns, game, horizon, policy, resolve=horizon == 'd2')   # d4: split and gaps only (CPU)
            rows = a.pop('rows')
            if not np.isclose(a['split']['total'], 2*a['exploit'], rtol=1e-9, atol=1e-13):
                raise RuntimeError('performance-difference split does not sum to NashConv')
            runs[name] = a
            print(horizon, name, f"{a['exploit']*1e3:.3f} milli, all states re-solved", a['exploit_resolve_all'],
                  'prefix', [round(x*1e3, 3) for x in a['split']['prefix_total']],
                  {s['observation']: (round(s['deployed_gap'], 4), [round(x*1e3, 3) for x in s['continuation_gain']])
                   for s in a['states']}, flush=True)
        # cross-substitution of continuation averages (rows below the horizon) between compat-4 and the others
        base = 'mixed compat4'
        cross = {}
        below = np.zeros(len(profiles[base]), bool)
        for r in rows.values():
            below[r] = True
        for other in profiles:
            if other == base:
                continue
            p = profiles[base].copy()
            p[below] = profiles[other][below]
            q = profiles[other].copy()
            q[below] = profiles[base][below]
            cross[other] = dict(compat4_prefix_other_continuation=float(ns.exploit(game, contiguous(p))),
                                other_prefix_compat4_continuation=float(ns.exploit(game, contiguous(q))))
        result['cuts'][horizon] = dict(runs=runs, cross=cross)
    w = np.array(result['fade_weights'])
    result['fade_share'] = dict(rounds_1_8=float(w[:8].sum()), rounds_1_16=float(w[:16].sum()), rounds_25_32=float(w[24:].sum()))
    out = OUT/'f1'
    out.mkdir(parents=True, exist_ok=True)
    (out/'f1.json').write_text(json.dumps(result, indent=1, default=float) + '\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('diagnostic', choices=('f1',))
    args = parser.parse_args()
    {'f1': f1}[args.diagnostic](args)


if __name__ == '__main__':
    main()
