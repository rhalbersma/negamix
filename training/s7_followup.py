# SPDX-License-Identifier: BSL-1.0
"""S7 follow-up diagnostics (F1-F2 here, F3 follows; F4 is docs only). PDCFR+ (alpha 2.3, beta 0, gamma 5, alternating) is unchanged,
tau = 1e-2 throughout; every number is exact (native best responses, `Local.check`). No search run and no training
is done here: F1 reads the archived deployed profiles, F2 uses a small fixed context subset.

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

F2  teacher-propagated against network-propagated beliefs. For a held-out S7a context the network's candidate
    continuation is read at every public state of the boundary state's subtree with own reaches propagated from the
    context's boundary ranges either (a) with the exact target continuation (the teacher; this is how the training
    rows were built, `search_training.context_rows`) or (b) with the network's own policy head (`reconstruct`, the
    deployed candidate). Policy rows are the network's in both; only the ranges fed to it below the boundary
    differ. Per context: the exact conditional saddle gap of each candidate (`Local.check`), acceptance at tau, the
    per-type error of the candidate's exact on-policy and best-response values against the target's, and the range
    drift (total variation between the per-seat normalized ranges of (a) and (b), mean over public states below the
    boundary). A small fixed subset (rng 17): LD6 d2 and d4 (16 contexts at obs 2 / obs 4 and 16 elsewhere per cut),
    Leduc 16 per cut; networks: original and mixed, seed 0.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from decompose_deployed_loss import continuation_regions
from native_search import contiguous, load
from neural_boundary import BASES, FrozenNetwork
from search_evaluation import Context
from search_training import CUTS, SPLITS, duplicates, load_contexts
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


def target_dense(net, rows, policy):
    """Target continuation as {public state: [T, A] acting-seat policy} (absent types: 0)."""
    g = net.game
    dense = {}
    for i, p in zip(rows, policy):
        dense.setdefault(int(g.row_obs[i]), np.zeros((net.T, net.A)))[int(g.row_rank[i])] = p
    return dense


def candidate(net, boundary, query, rows_of, propagate=None):
    """`FrozenNetwork.reconstruct` for one query, with own reaches below the boundary propagated by `propagate`
    ({public state: [T, A]}, e.g. the teacher) instead of the network's own policy when given. Returns the local
    policy, the boundary values and the per-state propagated ranges."""
    g = net.game
    o0 = query['observation']
    reach = {o0: net.channel_ranges(boundary[o0], query['range0'], query['range1'])}
    policy = {}
    values = None
    for level in net.subtree(o0):
        for o in level:
            if o == o0:
                continue
            prev, action = g.parent[o]
            r = np.empty((2, net.T))
            for s in (0, 1):
                r[s] = reach[prev][s, net.prefix[o, s]] if net.prefix is not None else reach[prev][s]
            actor = g.seat[prev]
            parent_type = net.prefix[o, actor] if net.prefix is not None else np.arange(net.T)
            step = (policy[prev] if propagate is None else propagate.get(prev, np.zeros((net.T, net.A))))
            r[actor] = r[actor]*step[parent_type, action]
            reach[o] = r
        out = net.forward(level, np.stack([reach[o]*net.type_mask[o] for o in level]))
        pol, val = out['policy'].numpy(), out['values'].numpy()
        for k, o in enumerate(level):
            policy[o] = pol[k, g.seat[o]]
            if o == o0:
                values = val[k]
    rows = rows_of[query['state']]
    local = np.zeros((len(rows), net.A))
    for j, i in enumerate(rows):
        local[j, :net.counts[i]] = policy[int(g.row_obs[i])][int(g.row_rank[i]), :net.counts[i]]
    b = boundary[o0]
    v = tuple(net.scale*values[s, np.asarray(b[f'channels{s}'])] for s in (0, 1))
    return local, v, reach


def drift(a, b, o0):
    """Mean over public states below the boundary of the per-seat total variation between normalized ranges."""
    tv = []
    for o in a:
        if o == o0:
            continue
        for s in (0, 1):
            x, y = a[o][s], b[o][s]
            if x.sum() > 0 and y.sum() > 0:
                tv.append(.5*np.abs(x/x.sum() - y/y.sum()).sum())
            elif x.sum() > 0 or y.sum() > 0:
                tv.append(1.)
    return float(np.mean(tv)) if tv else 0.


def f2_select(game, cut, d, per=16):
    rng = np.random.default_rng(17)
    ok = (d['split'] == SPLITS.index('heldout')) & np.isfinite(d['target_gap']) & ~duplicates(d)
    if game == 'ld6':
        key = {'d2': 2, 'd4': 4}[cut]
        at = np.flatnonzero(ok & (d['observation'] == key))
        off = np.flatnonzero(ok & (d['observation'] != key))
        return np.concatenate([rng.choice(at, per, replace=False), rng.choice(off, per, replace=False)])
    return rng.choice(np.flatnonzero(ok), per, replace=False)


def f2(args):
    ns = load()
    result = dict(tau=TAU, selection='held-out, reached, not coinciding with train; rng 17', games={})
    for game in ('leduc', 'ld6'):
        ctx = Context(ns, game)
        data = load_contexts(game)
        nets = {arm: FrozenNetwork(ROOT/BASES[(game, 0)], playing=None if arm == 'original' else
                                   ROOT/'results'/'native-search'/'s7'/'s7b'/f'{game}-0-{arm}.pt.gz')
                for arm in ('original', 'mixed')}
        records = []
        for cut in CUTS[game]:
            d = data[cut]
            for k in f2_select(game, cut, d):
                o = int(d['observation'][k])
                r0, r1 = ctx.native(cut, o, d['range'][k])
                state = list(ctx.boundary[cut]).index(o)
                query = dict(state=state, observation=o, range0=r0, range1=r1)
                off = d['policy_offset']
                b = ctx.boundary[cut][o]
                for arm, net in nets.items():
                    teacher = target_dense(net, d['policy_rows'][off[k]:off[k + 1]], d['policy'][off[k]:off[k + 1]].astype(float))
                    rec = dict(game=game, cut=cut, k=int(k), observation=o, arm=arm, target_gap=float(d['target_gap'][k]))
                    reaches = {}
                    for name, prop in (('teacher', teacher), ('network', None)):
                        local, v, reach = candidate(net, ctx.boundary[cut], query, ctx.rows[cut], prop)
                        reaches[name] = reach
                        chk = ctx.local[cut].check(o, r0, r1, np.ascontiguousarray(local))
                        err = {'onpolicy': [], 'br': []}
                        for s in (0, 1):
                            ch = np.asarray(b[f'channels{s}'])
                            m = d['mass'][k, s, ch] > 0
                            err['onpolicy'].extend(np.abs(chk[f'onpolicy{s}'] - d['onpolicy'][k, s, ch])[m].tolist())
                            err['br'].extend(np.abs(chk[f'values{s}'] - d['br'][k, s, ch])[m].tolist())
                        rec[name] = dict(gap=float(chk['gap']), accepted=bool(chk['gap'] <= TAU),
                                         onpolicy_error=float(np.mean(err['onpolicy'])) if err['onpolicy'] else None,
                                         br_error=float(np.mean(err['br'])) if err['br'] else None)
                    rec['range_drift'] = drift(reaches['teacher'], reaches['network'], o)
                    records.append(rec)
        result['games'][game] = records
    summary = {}
    for game, records in result['games'].items():
        for arm in ('original', 'mixed'):
            groups = {'all': [r for r in records if r['arm'] == arm]}
            if game == 'ld6':
                for o in (2, 4):
                    groups[f'obs {o}'] = [r for r in groups['all'] if r['observation'] == o]
                groups['other states'] = [r for r in groups['all'] if r['observation'] not in (2, 4)]
            for gname, rs in groups.items():
                row = dict(n=len(rs), range_drift_mean=float(np.mean([r['range_drift'] for r in rs])))
                for name in ('teacher', 'network'):
                    g = np.array([r[name]['gap'] for r in rs])
                    row[name] = dict(gap_q50=float(np.median(g)), gap_mean=float(g.mean()),
                                     accepted=float(np.mean([r[name]['accepted'] for r in rs])),
                                     onpolicy_error=float(np.nanmean([np.nan if r[name]['onpolicy_error'] is None else r[name]['onpolicy_error'] for r in rs])),
                                     br_error=float(np.nanmean([np.nan if r[name]['br_error'] is None else r[name]['br_error'] for r in rs])))
                row['teacher_lower_gap_share'] = float(np.mean([r['teacher']['gap'] < r['network']['gap'] for r in rs]))
                summary[f'{game} {arm} {gname}'] = row
                print(game, arm, gname, row['n'], f"drift {row['range_drift_mean']:.3f}",
                      {n: (round(row[n]['gap_q50'], 4), round(row[n]['accepted'], 3), round(row[n]['onpolicy_error'], 4))
                       for n in ('teacher', 'network')}, flush=True)
    result['summary'] = summary
    out = OUT/'f2'
    out.mkdir(parents=True, exist_ok=True)
    (out/'f2.json').write_text(json.dumps(result, indent=1, default=float) + '\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('diagnostic', choices=('f1', 'f2'))
    args = parser.parse_args()
    {'f1': f1, 'f2': f2}[args.diagnostic](args)


if __name__ == '__main__':
    main()
