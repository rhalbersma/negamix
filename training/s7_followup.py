# SPDX-License-Identifier: BSL-1.0
"""S7 follow-up diagnostics (F1-F3; F4 is docs only). PDCFR+ (alpha 2.3, beta 0, gamma 5, alternating) is unchanged,
tau = 1e-2 throughout; every number is exact (native best responses, `Local.check`). No search run and no training
is done here: F1 reads the archived deployed profiles, F2 and F3 use small fixed context subsets.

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

F3  is the S7b memorization failure a representation / objective problem or are the targets inconsistent? On S7b's
    40-context fixture (the first 40 train contexts of Leduc d2, `selection_diagnostic.memorize`), one free logit
    vector per (context, row) of the boundary state's continuation, no parameter sharing, optimized with Adam on
      imitation  the S7b policy loss: mean over the continuation rows of KL(target || softmax(logits));
      direct     the exact conditional saddle gap itself (`ContinuationGame`: an exact torch evaluation of the
                 continuation game at the context's ranges; its value is checked against `Local.check`, and against
                 brute force over pure strategies on Kuhn in `test_s7_followup`), minimized by its subgradient,
                 from uniform logits and from the imitation point at the S7b memorization KL (0.007).
    Reported along each path: mean KL, gap median and acceptance at tau. Target consistency for a shared
    representation is measured separately: rows of different contexts whose network inputs coincide (same public
    state and identical normalized ranges of both seats) and the total variation between their targets.

Continuation (PR #106):
F1b (f1trace)  the seed-0 LD6 d2 runs re-run one round at a time (bitwise equal to the archive), with an exact
               per-round attribution of the prefix average and prefix-row swaps between deployments.
F1c (f1seed42) the seed-42 replication of the S7e in-search runs (LD6 d2/d4, mixed seed-42 network), with the F1/F1b
               anatomy and root-average swaps.
F3b (f3b)      the contexts still rejected after F3's direct path, classified with exact certificates (0 <= min gap
               <= the native gap of a representable exact solve).
F3c (f3c)      objective mismatch, representation and optimization error, each against its own exact reference.
F3d (f3d)      optimization method only (cosine lr decay, exact-check stopping) from F3's start, same objective.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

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


class ContinuationGame:
    """The continuation game of one boundary state at fixed entry ranges, exact and differentiable in torch.

    Terminals below the boundary state come from `ns.terminals` (chance, player-0 payoff in rule units, each seat's
    last own sequence); a seat's realization weight of a terminal is its entry range of the type of its first row
    below the boundary (chart rank = channel; Leduc and Kuhn have no type-prefix map) times its own action
    probabilities along its sequence chain inside the subtree. Typed best responses are computed by backward
    induction over the best-responding seat's rows. gap = (BR_0 + BR_1) / sum_h c x_0 x_1, the S1-S7 acceptance
    quantity (`Local.check`)."""

    def __init__(self, ns, game, rows, ranges, rank):
        info = ns.game_info(game)
        term = ns.terminals(game)
        self.counts = np.asarray(info['counts'])[rows]
        self.seats = np.asarray(info['seats'])[rows]
        parents = np.asarray(info['parents'])
        self.A = int(info['width'])
        self.n = len(rows)
        local = {int(r): j for j, r in enumerate(rows)}
        self.local = local
        seq = term['seq']
        inside = np.isin(seq[:, :, 0], rows).any(1)
        H = np.flatnonzero(inside)
        x = np.asarray(ranges, float)
        chains, entry, last = [[], []], np.zeros((len(H), 2)), np.full((len(H), 2), -1)
        for k, h in enumerate(H):
            for s in (0, 1):
                row, a = int(seq[h, s, 0]), int(seq[h, s, 1])
                chain = []
                top = row
                while row >= 0 and row in local:
                    chain.append(local[row]*self.A + a)
                    top = row
                    row, a = int(parents[row, 0]), int(parents[row, 1])
                if row < 0 and not chain and top < 0:
                    raise ValueError('a seat without any own sequence on a terminal below the boundary')
                entry[k, s] = x[s, int(rank[top])]
                chains[s].append(chain)
                last[k, s] = chain[0] if chain else -1
        L = max(1, max(len(c) for cs in chains for c in cs))
        pad = self.n*self.A
        self.idx = [torch.tensor([c + [pad]*(L - len(c)) for c in chains[s]]) for s in (0, 1)]
        self.entry = torch.tensor(entry)
        self.last = torch.tensor(last)
        self.chance = torch.tensor(term['chance'][H])
        self.payoff = torch.tensor(term['payoff'][H])
        # rows of each seat by depth (deepest first) with their parent sequence inside the subtree (or -1: a root,
        # whose entry range multiplies its best value)
        depth = {}
        for r in rows:
            d, row = 0, int(r)
            while int(parents[row, 0]) in local:
                row = int(parents[row, 0])
                d += 1
            depth[local[int(r)]] = d
        self.levels = []
        for s in (0, 1):
            mine = [j for j in range(self.n) if self.seats[j] == s]
            out = []
            for d in sorted({depth[j] for j in mine}, reverse=True):
                js = [j for j in mine if depth[j] == d]
                par = []
                weight = []
                for j in js:
                    pr, pa = int(parents[rows[j], 0]), int(parents[rows[j], 1])
                    par.append(local[pr]*self.A + pa if pr in local else -1)
                    weight.append(0. if pr in local else x[s, int(rank[rows[j]])])
                out.append((torch.tensor(js), torch.tensor(par), torch.tensor(weight)))
            self.levels.append(out)
        legal = np.zeros((self.n, self.A), bool)
        for j, c in enumerate(self.counts):
            legal[j, :c] = True
        self.legal = torch.tensor(legal)
        # joint entry mass sum_h c(h) x_0 x_1 over the boundary state's hidden histories: the terminal sum of
        # c r_0 r_1 under any complete continuation profile (action probabilities sum to one below each history)
        u = torch.tensor(legal/legal.sum(1, keepdims=True))
        self.Z = float((self.chance*self.realization(u, 0)*self.realization(u, 1)).sum())

    def policy(self, logits):
        return torch.softmax(logits.masked_fill(~self.legal, -torch.inf), -1)

    def realization(self, policy, s):
        flat = torch.cat([policy.reshape(-1), torch.ones(1, dtype=policy.dtype)])
        return self.entry[:, s]*flat[self.idx[s]].prod(1)

    def best_response(self, policy, s):
        """Seat s's best-response counterfactual value sum_t x_s(t) B_s(t) (seat-s payoff) against policy."""
        sign = 1. if s == 0 else -1.
        opp = self.realization(policy, 1 - s)
        own = self.chance*opp*sign*self.payoff
        q = torch.zeros(self.n*self.A + 1, dtype=policy.dtype)
        last = self.last[:, s]
        inside = last >= 0
        q = q.index_add(0, last[inside], own[inside])
        total = (own[~inside]*self.entry[~inside, s]).sum()
        for js, par, w in self.levels[s]:
            Q = q[:-1].reshape(self.n, self.A)[js].masked_fill(~self.legal[js], -torch.inf)
            best = Q.max(1).values
            nested = par >= 0
            q = q.index_add(0, par[nested], best[nested])
            total = total + (w[~nested]*best[~nested]).sum()
        return total

    def gap(self, policy):
        return (self.best_response(policy, 0) + self.best_response(policy, 1))/self.Z


def fixture(ns):
    """S7b's memorization fixture: the first 40 train-split (non-equilibrium) contexts of Leduc d2."""
    from search_training import train_select
    d = load_contexts('leduc', ['d2'])['d2']
    keep = np.flatnonzero(train_select(d))[:40]
    net = FrozenNetwork(ROOT/BASES[('leduc', 0)])
    ctx = Context(ns, 'leduc')
    items = []
    for k in keep:
        o = int(d['observation'][k])
        state = list(ctx.boundary['d2']).index(o)
        rows = ctx.rows['d2'][state]
        off = d['policy_offset']
        trow = d['policy_rows'][off[k]:off[k + 1]]
        tpol = d['policy'][off[k]:off[k + 1]].astype(float)
        at = {int(r): j for j, r in enumerate(trow)}
        target = np.stack([tpol[at[int(r)]] for r in rows])
        target /= target.sum(1, keepdims=True)   # float32 storage; the native check normalizes rows the same way
        r0, r1 = ctx.native('d2', o, d['range'][k])
        items.append(dict(k=int(k), observation=o, rows=rows, target=target, native=(r0, r1),
                          range=d['range'][k], game=ContinuationGame(ns, 'leduc', rows, d['range'][k], net.game.row_rank)))
    return items, ctx, net, d


def kl(target, policy, legal):
    t = torch.as_tensor(target)
    return torch.where((t > 0) & legal, t*(torch.log(t.clamp_min(1e-300)) - torch.log(policy.clamp_min(1e-300))), 0.).sum(1).mean()


def collisions(items, net):
    """Rows of different contexts with identical network inputs (public state, normalized ranges of both seats, with
    ranges propagated by the exact targets as in the S7b training rows) and the TV between their targets."""
    from search_training import context_rows
    seen = {}
    for c, it in enumerate(items):
        rows = it['rows']
        dummy = np.zeros((2, net.T))
        for r in context_rows(net, it['observation'], it['range'], rows, it['target'], dummy, dummy):
            rr = r['ranges']
            tot = rr.sum(1, keepdims=True)
            norm = np.divide(rr, tot, out=np.zeros_like(rr), where=tot > 0)
            key = (r['obs'], np.round(norm, 12).tobytes())
            seen.setdefault(key, []).append((c, r['policy'], r['pweight'], rr))
    tv = []
    groups = 0
    for key, v in seen.items():
        cs = {c for c, *_ in v}
        if len(cs) < 2:
            continue
        groups += 1
        for a in range(len(v)):
            for b in range(a + 1, len(v)):
                if v[a][0] == v[b][0]:
                    continue
                actor = int(net.game.seat[key[0]])
                m = (v[a][2] > 0) & (v[a][3][actor] > 0)
                if m.any():
                    tv.append(float(.5*np.abs(v[a][1][m] - v[b][1][m]).sum(1).max()))
    return dict(input_groups_shared_by_contexts=groups, pairs=len(tv),
                tv_max=max(tv) if tv else None, tv_mean=float(np.mean(tv)) if tv else None)


def evaluate_items(items, logits, ctx):
    gaps, kls = [], []
    for it, lg in zip(items, logits):
        g = it['game']
        with torch.no_grad():
            pol = g.policy(lg)
            kls.append(float(kl(it['target'], pol, g.legal)))
        chk = ctx.local['d2'].check(it['observation'], *it['native'], np.ascontiguousarray(pol.numpy()))
        gaps.append(float(chk['gap']))
    gaps = np.array(gaps)
    return dict(kl=float(np.mean(kls)), gap_q50=float(np.median(gaps)), gap_q90=float(np.quantile(gaps, .9)),
                gap_max=float(gaps.max()), accepted=float(np.mean(gaps <= TAU)))


def optimize(items, ctx, logits, objective, steps, lr, record, stop_kl=None):
    logits = [lg.clone().requires_grad_(True) for lg in logits]
    opt = torch.optim.Adam(logits, lr=lr)
    path = []
    for step in range(1, steps + 1):
        opt.zero_grad()
        loss = 0.
        for it, lg in zip(items, logits):
            g = it['game']
            pol = g.policy(lg)
            loss = loss + (kl(it['target'], pol, g.legal) if objective == 'imitation' else g.gap(pol))
        (loss/len(items)).backward()
        opt.step()
        if step in record:
            path.append(dict(step=step, **evaluate_items(items, logits, ctx)))
            print(objective, path[-1], flush=True)
            if stop_kl is not None and path[-1]['kl'] <= stop_kl:
                break
    return [lg.detach() for lg in logits], path


def f3(args):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ns = load()
    items, ctx, net, d = fixture(ns)
    # the torch evaluation is exact: it equals Local.check on the targets and on random policies
    rng = np.random.default_rng(3)
    worst = 0.
    for it in items:
        g = it['game']
        for pol in (it['target'], None):
            if pol is None:
                pol = rng.dirichlet(np.ones(g.A), g.n)*g.legal.numpy()
                pol /= pol.sum(1, keepdims=True)
            ref = ctx.local['d2'].check(it['observation'], *it['native'], np.ascontiguousarray(pol))['gap']
            worst = max(worst, abs(float(g.gap(torch.tensor(pol))) - ref))
    result = dict(fixture=dict(game='leduc', cut='d2', contexts=[it['k'] for it in items]), tau=TAU,
                  torch_vs_check_max_abs=worst, collisions=collisions(items, net))
    tg = np.array([float(d['target_gap'][it['k']]) for it in items])
    result['targets'] = dict(gap_q50=float(np.median(tg)), gap_max=float(tg.max()), accepted=float(np.mean(tg <= TAU)))
    print('exactness', worst, result['collisions'], result['targets'], flush=True)
    uniform = [torch.zeros(it['game'].n, it['game'].A) for it in items]
    rec = {1, 10, 30, 100, 200, 300, 500, 700, 1000, 1500, 2000, 3000}
    imit, path_i = optimize(items, ctx, uniform, 'imitation', 3000, .05, rec | set(range(50, 3001, 50)), stop_kl=0.007)
    result['imitation_to_0.007'] = path_i
    deep, path_d = optimize(items, ctx, imit, 'imitation', 3000, .05, rec, stop_kl=1e-4)
    result['imitation_to_1e-4'] = path_d
    # direct steps cost ~0.6 s over the fixture (exact best responses of 40 continuation games): 300 steps per path
    _, path_g0 = optimize(items, ctx, uniform, 'direct', 300, .1, {1, 10, 30, 60, 100, 150, 200, 300})
    result['direct_from_uniform'] = path_g0
    _, path_g1 = optimize(items, ctx, imit, 'direct', 300, .1, {1, 10, 30, 60, 100, 150, 200, 300})
    result['direct_from_imitation_0.007'] = path_g1
    out = OUT/'f3'
    out.mkdir(parents=True, exist_ok=True)
    (out/'f3.json').write_text(json.dumps(result, indent=1, default=float) + '\n')


def logits_of(policy, floor=1e-300):
    """Logits whose masked softmax is `policy` (exact zeros become probabilities <= floor)."""
    return torch.log(torch.as_tensor(policy).clamp_min(floor))


def direct_tracked(items, logits, steps, lr):
    """F3's direct path (Adam on the mean exact gap), also tracking every context's exact gap at every iterate and
    the best iterate per context. Returns final logits, per-step gaps [steps + 1, contexts] and the best logits."""
    logits = [lg.clone().requires_grad_(True) for lg in logits]
    opt = torch.optim.Adam(logits, lr=lr)
    gaps = []
    best = [(np.inf, None, -1) for _ in items]
    for step in range(steps + 1):
        opt.zero_grad()
        per = [it['game'].gap(it['game'].policy(lg)) for it, lg in zip(items, logits)]
        gaps.append([float(g.detach()) for g in per])
        for c, g in enumerate(per):
            if float(g.detach()) < best[c][0]:
                best[c] = (float(g.detach()), logits[c].detach().clone(), step)
        if step == steps:
            break
        (sum(per)/len(items)).backward()
        opt.step()
    return [lg.detach() for lg in logits], np.array(gaps), best


def single_context(item, logits, steps, lr):
    """Continue the direct path on one context alone (its logits are its own: the mean objective is separable)."""
    lg = logits.clone().requires_grad_(True)
    opt = torch.optim.Adam([lg], lr=lr)
    g = item['game']
    best, trace = np.inf, []
    for step in range(steps + 1):
        opt.zero_grad()
        v = g.gap(g.policy(lg))
        best = min(best, float(v.detach()))
        trace.append(float(v.detach()))
        if step == steps:
            break
        v.backward()
        opt.step()
    return dict(final=trace[-1], best=best, first_below_tau=next((k for k, v in enumerate(trace) if v <= TAU), None))


def check_items(items, ctx, logits):
    with torch.no_grad():
        pols = [it['game'].policy(lg).numpy() for it, lg in zip(items, logits)]
    return np.array([ctx.local['d2'].check(it['observation'], *it['native'], np.ascontiguousarray(p))['gap']
                     for it, p in zip(items, pols)])


def stats(g):
    g = np.asarray(g)
    return dict(q50=float(np.median(g)), q90=float(np.quantile(g, .9)), max=float(g.max()), accepted=float(np.mean(g <= TAU)))


def f3b(args):
    """F3 follow-up: classify the contexts still rejected after F3's direct gap minimization as objective mismatch,
    optimization failure with a certified feasible point, no feasible point found (uncertified), or certified
    infeasible (only with an exact lower bound above tau). Per context: 0 <= min gap (exact) and a constructive
    upper bound, the gap of a fresh exact nested PDCFR+ solve whose policy is representable by the logits and is
    checked by the native exact check."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ns = load()
    items, ctx, net, d = fixture(ns)
    archived = json.loads((OUT/'f3'/'f3.json').read_text())
    uniform = [torch.zeros(it['game'].n, it['game'].A) for it in items]
    # 1. certified optimum per context: 0 <= min gap <= gap of a fresh exact nested PDCFR+ solve (<= 1e-10 or 8,192
    #    iterations); that solve's policy is representable by the logits (log policy), checked by the native check
    cert = []
    for it in items:
        sol = ctx.local['d2'].solve(it['observation'], *it['native'], 8192, 1e-10, 32)
        lg = logits_of(sol['policy'])
        with torch.no_grad():
            rep = float(it['game'].gap(it['game'].policy(lg)))
        native = ctx.local['d2'].check(it['observation'], *it['native'],
                                       np.ascontiguousarray(it['game'].policy(lg).numpy()))['gap']
        cert.append(dict(k=it['k'], upper=float(sol['gap']), iterations=int(sol['iterations']), representable_gap=rep,
                         representable_gap_native=float(native), target_gap=float(d['target_gap'][it['k']])))
    upper = np.array([c['upper'] for c in cert])
    print('certified optimum upper bounds: max', upper.max(), 'representable max',
          max(c['representable_gap_native'] for c in cert), flush=True)
    # 2. F3's imitation and direct paths, reproduced (same optimizer, steps and stopping point)
    imit, path_i = optimize(items, ctx, uniform, 'imitation', 200, .05, {200})
    final, gaps, best = direct_tracked(items, imit, 300, .1)
    end = check_items(items, ctx, final)
    repro = dict(imitation_kl=path_i[-1]['kl'], archived_imitation_kl=archived['imitation_to_0.007'][-1]['kl'],
                 direct_final=stats(end), archived_direct_final=archived['direct_from_imitation_0.007'][-1],
                 torch_vs_native_max=float(np.abs(gaps[-1] - end).max()))
    print('reproduction', repro, flush=True)
    rejected = []
    for c in np.flatnonzero(end > TAU):
        it = items[c]
        cont = single_context(it, final[c], 1000, .01)
        cont_best = single_context(it, best[c][1], 1000, .01)
        path = gaps[:, c]
        # objective mismatch: the optimized quantity differs from the acceptance test (torch gap against the native
        # check at the final iterate; the per-context logits make the mean objective separable). Feasibility is
        # certified only constructively (an exactly checked representable point with gap <= tau); infeasibility
        # only by an exact lower bound above tau. The only exact lower bound used here is 0 (gap >= 0 always), so
        # no context can be certified infeasible; without a certified feasible point the verdict is uncertified.
        mismatch = abs(path[-1] - end[c]) > 1e-12
        feasible = cert[c]['representable_gap_native'] <= TAU
        cls = ('objective mismatch' if mismatch else
               'optimization failure (feasible point certified by exact check)' if feasible else
               'no feasible point found (uncertified)')
        rejected.append(dict(context=int(c), k=it['k'], observation=it['observation'], rows=int(it['game'].n),
                             final_gap=float(end[c]), best_gap_on_path=float(path.min()), best_step=int(path.argmin()),
                             steps_below_tau=int((path <= TAU).sum()), path_last_50_min=float(path[-50:].min()),
                             path_last_50_max=float(path[-50:].max()), certified=cert[c],
                             continued_from_final=cont, continued_from_best=cont_best, classification=cls))
        print('rejected', rejected[-1], flush=True)
    result = dict(fixture=archived['fixture'], tau=TAU, certificates=cert, reproduction=repro, rejected=rejected,
                  direct_final=end.tolist(), direct_best_on_path=gaps.min(0).tolist(),
                  direct_gap_path=dict(q50=np.median(gaps, 1).tolist(), accepted=(gaps <= TAU).mean(1).tolist()),
                  imitation_kl_after_200=path_i[-1]['kl'])
    (OUT/'f3'/'f3b.json').write_text(json.dumps(result, indent=1, default=float) + '\n')


def f3c(args):
    """F3 follow-up: three separate error sources on the same fixture, each against an exact reference.
    objective mismatch  imitation (KL) optimized instead of the gap: the gap of the free-logit imitation optimum
                        (KL 0, the target) and of free-logit imitation iterates at fixed KL levels, against the
                        certified gap optimum (0 <= min <= the certified upper bound of `f3b`);
    representation      parameter sharing, at matched objective (imitation) and matched KL: shared networks (the
                        archived S7b memorization result and the frozen S7b networks, no training) against free
                        logits on the same imitation path at the same KL;
    optimization        attained values against the certified optima (direct path of `f3b`; imitation KL vs 0).
    Needs `f3b` (certificates and the direct path)."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ns = load()
    items, ctx, net, d = fixture(ns)
    f3b_result = json.loads((OUT/'f3'/'f3b.json').read_text())
    cert = f3b_result['certificates']
    uniform = [torch.zeros(it['game'].n, it['game'].A) for it in items]
    #    imitation path, continuous (one Adam run from uniform), KL and logits at every step
    lgs = [lg.clone().requires_grad_(True) for lg in uniform]
    opt = torch.optim.Adam(lgs, lr=.05)
    kls, snaps = [], []
    for step in range(601):
        opt.zero_grad()
        per = [kl(it['target'], it['game'].policy(lg), it['game'].legal) for it, lg in zip(items, lgs)]
        loss = sum(per)/len(items)
        kls.append(float(loss))
        snaps.append([lg.detach().clone() for lg in lgs])
        if step == 600:
            break
        loss.backward()
        opt.step()
    kls = np.array(kls)

    def at_kl(level):
        j = int(np.flatnonzero(kls <= level)[0]) if (kls <= level).any() else None
        if j is None:
            return None
        # matched only if the path passes through the level (it starts at the uniform policy's KL)
        return dict(step=j, kl=float(kls[j]), matched=bool(kls[0] >= level), **stats(check_items(items, ctx, snaps[j])))
    # shared networks without training: the frozen S7b networks (seed 0) read on the fixture, KL on the training rows
    # (teacher-propagated ranges) and the exact gap of the deployed candidate (own propagation)
    shared = {}
    for arm in ('original', 'mixed'):
        sn = FrozenNetwork(ROOT/BASES[('leduc', 0)], playing=None if arm == 'original' else
                           ROOT/'results'/'native-search'/'s7'/'s7b'/'leduc-0-mixed.pt.gz')
        kv, gv, gt = [], [], []
        for it in items:
            st = list(ctx.boundary['d2']).index(it['observation'])
            q = dict(state=st, observation=it['observation'], range0=it['native'][0], range1=it['native'][1])
            teach, _, _ = candidate(sn, ctx.boundary['d2'], q, ctx.rows['d2'], target_dense(sn, it['rows'], it['target']))
            own, _, _ = candidate(sn, ctx.boundary['d2'], q, ctx.rows['d2'])
            kv.append(float(kl(it['target'], torch.tensor(teach), it['game'].legal)))
            gv.append(ctx.local['d2'].check(it['observation'], *it['native'], np.ascontiguousarray(own))['gap'])
            gt.append(ctx.local['d2'].check(it['observation'], *it['native'], np.ascontiguousarray(teach))['gap'])
        shared[f'frozen S7b {arm}'] = dict(kl=float(np.mean(kv)), deployed=stats(gv), teacher_propagated=stats(gt),
                                           free_logits_at_kl=at_kl(float(np.mean(kv))))
    memo = json.loads((ROOT/'results'/'native-search'/'s7'/'s7b'/'memorize-leduc.json').read_text())['all rows'][-1]
    shared['S7b memorized shared NNUE (archived)'] = dict(kl=memo['policy_kl'], deployed=dict(q50=memo['gap_median'],
                                                         accepted=memo['accepted']), free_logits_at_kl=at_kl(memo['policy_kl']))
    for name, v in shared.items():
        print(name, v, flush=True)
    target_gaps = np.array([c['target_gap'] for c in cert])
    upper = np.array([c['upper'] for c in cert])
    end = np.array(f3b_result['direct_final'])
    sources = dict(
        objective_mismatch=dict(
            note='imitation (KL) as the objective instead of the gap: the free-logit imitation optimum (KL 0, the '
                 'target itself) against the certified gap optimum in [0, upper], and the gap at finite KL levels',
            optimum_gap=stats(target_gaps), certified_upper=stats(upper),
            at_kl={str(level): at_kl(level) for level in (0.03, 0.0071, 0.002, 5e-4, 1e-4)}),
        representation=dict(
            note='parameter sharing at matched objective (imitation) and matched KL: shared network against free logits',
            **shared),
        optimization=dict(
            note='attained gap minus the certified optimum, which lies in [0, upper]: the excess is in '
                 '[attained - upper, attained]; for imitation the attained KL is its excess over the optimum KL 0',
            direct_final_minus_upper=stats(end - upper), direct_best_on_path=stats(f3b_result['direct_best_on_path']),
            imitation_kl_after_200=f3b_result['imitation_kl_after_200'], imitation_kl_after_600=float(kls[-1])))
    result = dict(fixture=f3b_result['fixture'], tau=TAU, error_sources=sources, imitation_kl_path=kls.tolist())
    (OUT/'f3'/'f3c.json').write_text(json.dumps(result, indent=1, default=float) + '\n')


def direct_method(items, logits, steps, lr0, schedule='constant', stop_at_tau=False):
    """F3's direct objective (mean exact gap, Adam, separable per-context logits) with an optimizer method:
    schedule 'constant' (F3: lr0 throughout) or 'cosine' (lr0 -> lr0/100 over the steps); stop_at_tau freezes a
    context's logits at its first iterate whose exact gap is <= tau (the search's own acceptance rule used as the
    stopping rule; the objective is unchanged). Returns the final logits, per-step exact gaps and freeze steps."""
    from math import cos, pi
    logits = [lg.clone().requires_grad_(True) for lg in logits]
    opt = torch.optim.Adam(logits, lr=lr0)
    frozen = [None]*len(items)
    gaps = []
    for step in range(steps + 1):
        opt.zero_grad()
        per = [it['game'].gap(it['game'].policy(lg)) for it, lg in zip(items, logits)]
        gaps.append([float(g.detach()) for g in per])
        if stop_at_tau:
            for c, g in enumerate(per):
                if frozen[c] is None and float(g.detach()) <= TAU:
                    frozen[c] = step
        if step == steps:
            break
        live = [g for c, g in enumerate(per) if frozen[c] is None]
        if not live:
            break
        (sum(live)/len(items)).backward()
        for c, lg in enumerate(logits):
            if frozen[c] is not None:
                lg.grad = None          # Adam skips parameters without a gradient: the context stays as accepted
        lr = lr0 if schedule == 'constant' else lr0*(.01 + .99*.5*(1 + cos(pi*step/steps)))
        opt.param_groups[0]['lr'] = lr
        opt.step()
    return [lg.detach() for lg in logits], np.array(gaps), frozen


def f3d(args):
    """F3 follow-up, optimization method only: from F3's imitation point (the same start as F3/F3b), the same exact
    gap objective with (a) F3's constant lr 0.1, (b) a cosine-decayed lr 0.1 -> 0.001, (c) constant lr 0.1 with the
    exact acceptance check as a per-context stopping rule, (d) both. 300 steps each; final acceptance by the native
    exact check."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ns = load()
    items, ctx, net, d = fixture(ns)
    uniform = [torch.zeros(it['game'].n, it['game'].A) for it in items]
    imit, path_i = optimize(items, ctx, uniform, 'imitation', 200, .05, {200})
    out = dict(start=dict(imitation_kl=path_i[-1]['kl'], **stats(check_items(items, ctx, imit))), methods={})
    for name, schedule, stop in (('constant lr 0.1 (F3)', 'constant', False), ('cosine lr 0.1 -> 0.001', 'cosine', False),
                                 ('constant lr 0.1, exact-check stopping', 'constant', True),
                                 ('cosine lr 0.1 -> 0.001, exact-check stopping', 'cosine', True)):
        final, gaps, frozen = direct_method(items, imit, 300, .1, schedule, stop)
        end = check_items(items, ctx, final)
        with torch.no_grad():
            kls = [float(kl(it['target'], it['game'].policy(lg), it['game'].legal)) for it, lg in zip(items, final)]
        out['methods'][name] = dict(final=stats(end), final_gaps=end.tolist(), mean_kl=float(np.mean(kls)),
                                    accepted_contexts=int((end <= TAU).sum()),
                                    torch_vs_native_max=float(np.abs(gaps[-1] - end).max()) if len(gaps) == 301 else None,
                                    freeze_steps=frozen,
                                    path=dict(q50=np.median(gaps, 1).tolist(), accepted=(gaps <= TAU).mean(1).tolist()))
        print(name, out['methods'][name]['final'], 'KL', round(out['methods'][name]['mean_kl'], 4),
              'last freeze', max([f for f in frozen if f is not None], default=None), flush=True)
    (OUT/'f3'/'f3d.json').write_text(json.dumps(out, indent=1, default=float) + '\n')


def round_attribution(averages, fade_exponent=5):
    """Exact per-round decomposition of a running PDCFR+ average numerator: with A_t = f_t A_{t-1} + c_t and
    f_t = ((t - 1)/t)^5, A_T = sum_t (prod_{s > t} f_s) c_t. `averages` [T, rows, width] are the numerators after
    each round; returns the weighted contributions [T, rows, width] (summing to A_T exactly up to rounding)."""
    A = np.asarray(averages, float)
    T = len(A)
    f = np.array([((t - 1)/t)**fade_exponent for t in range(1, T + 1)])
    c = A.copy()
    c[1:] -= f[1:, None, None]*A[:-1]
    tail = np.array([np.prod(f[t + 1:]) for t in range(T)])
    return c*tail[:, None, None], c


def gain_by_round(contrib, policy, own, q, rows, counts):
    """Seat gain own(I) (max_a Q(I, a) - sigma_bar(I) . Q(I)) at prefix rows, split over rounds: sigma_bar(I) =
    A_T(I) / sum_a A_T(I, a) is linear in the per-round contributions, so the gain is a sum over rounds (exact)."""
    out = np.zeros(len(contrib))
    for i in rows:
        n = counts[i]
        total = contrib[:, i, :n].sum()
        if total <= 0:
            continue
        best = q[i, :n].max()
        out += own[i]*(contrib[:, i, :n].sum(1)*best - contrib[:, i, :n] @ q[i, :n])/total
    return out


def traced(ns, net, game, horizon, rounds, mode):
    """One deterministic S7e/S6b-configured run stepped one outer round at a time, with a per-round log."""
    from neural_boundary import Provider
    from neural_reconstruction import MODES, settings
    iterations, low = settings(game)
    adaptive = dict(rule=0, low=low, check=low, tolerance=TAU, commitments=True)
    adaptive.update(MODES[mode])
    search = ns.Search(game, 'materialized', horizon, 'nested', nested_iterations=iterations, adaptive=adaptive)
    if adaptive.get('neural'):
        search.set_neural(Provider(net, search))
    active = np.flatnonzero(np.asarray(search.info()['active']))
    log = []
    averages, currents = [], []
    seen = 0
    for t in range(1, rounds + 1):
        search.advance(1)
        st = search.state()
        averages.append(np.asarray(st['average'])[active])
        currents.append(np.asarray(st['current'])[active])
        ev = search.evaluation_log()
        new = slice(seen, len(ev['kind']))
        seen = len(ev['kind'])
        states = {}
        for o, k, g, it in zip(ev['observation'][new], ev['kind'][new], ev['gap'][new], ev['iterations'][new]):
            states.setdefault(int(o), []).append(dict(kind=int(k), gap=float(g), iterations=int(it)))
        last = {int(e['observation']): dict(mode=int(e['mode']), gap=float(e['gap']), joint=float(e['joint']),
                                            values0=e['values0'].tolist(), values1=e['values1'].tolist(),
                                            range0=e['range0'].tolist(), range1=e['range1'].tolist())
                for e in search.last_evaluations()}
        log.append(dict(round=t, exploit=float(ns.exploit(game, contiguous(search.stitch_accumulated()))),
                        evaluations=states, last_update=last))
    w = search.work()
    kinds = search.evaluation_log()['kind']
    return dict(policy=search.stitch_accumulated(), log=log, active=active, averages=np.stack(averages),
                currents=np.stack(currents), work=dict(w), outcomes=np.bincount(kinds, minlength=8).tolist(),
                total_histories=int(w['histories'] + w['nested_histories'] + w['provisional_histories']))


def root_round_swaps(ns, game, result, policies, base='compat4', other='init', observations=None):
    """Exact per-round attribution of the seat-0 root average: the base deployment with round t's (or a window's)
    weighted root contribution replaced by the other run's, renormalized; exploitability of each such profile.
    Root rows are seat 0's first decisions, so the average there is the fade-weighted mix of the round iterates."""
    meta = result['runs'][base]['prefix_rows']
    k = [j for j, s in enumerate(meta['seat']) if s == 0 and (observations is None or meta['observation'][j] in observations)]
    rows = [meta['rows'][j] for j in k]
    cb = np.asarray(result['runs'][base]['contribution'])[:, k]
    co = np.asarray(result['runs'][other]['contribution'])[:, k]
    T = len(cb)

    def exploit_with(mask):
        c = np.where(mask[:, None, None], co, cb).sum(0)
        p = policies[base].copy()
        p[rows] = c/c.sum(1, keepdims=True)
        return float(ns.exploit(game, contiguous(p)))
    single = [exploit_with(np.arange(T) == t) for t in range(T)]
    windows = {f'{a}-{b}': exploit_with((np.arange(T) >= a - 1) & (np.arange(T) <= b - 1))
               for a, b in ((1, 8), (9, 16), (17, 24), (25, 32), (1, 16), (17, 32), (1, 32))}
    cur_b = np.asarray(result['runs'][base]['current'])[:, k]
    cur_o = np.asarray(result['runs'][other]['current'])[:, k]
    tv = (.5*np.abs(cur_b - cur_o).sum(-1)).mean(-1)      # mean over root rows (types) of the iterate TV
    return dict(base=base, other=other, single_round=single, windows=windows, iterate_tv=tv.tolist(),
                base_exploit=exploit_with(np.zeros(T, bool)))


def f1trace(args):
    """F1 follow-up: the seed-0 LD6 d2 runs re-run deterministically with per-round, per-state logs (outside s7/);
    which rounds put seat 1's prefix gain at public states 73/85/91 (and seat 0's at the root)."""
    ns = load()
    game, horizon, rounds = 'ld6', 'd2', 32
    net = FrozenNetwork(ROOT/BASES[(game, 0)], playing=ROOT/'results'/'native-search'/'s7'/'s7b'/f'{game}-0-mixed.pt.gz')
    reference = np.load(ROOT/'results'/'native-search'/'reference'/f'{game}.npz')['policy']
    diag = Diagnostics(game, reference)
    archive = {'compat4': ('mixed-warm', 'compat4'), 'init': ('mixed-warm', 'init'), 'compat16': ('mixed-warm', 'compat16'),
               'check': ('mixed', 'check')}
    keys = {'seat 1 at 73/85/91': (1, (73, 85, 91)), 'seat 0 at the root': (0, (0,))}
    result = dict(game=game, horizon=horizon, rounds=rounds, network='ld6-0-mixed', runs={})
    policies = {}
    for mode in ('compat4', 'init', 'compat16', 'check'):
        run = traced(ns, net, game, horizon, rounds, mode)
        policy = run['policy']
        tag, key = archive[mode]
        with np.load(S7C/f'{game}-{horizon}-0-{tag}.npz') as d:
            stored = d[key]
        exploit = float(ns.exploit(game, contiguous(policy)))
        rec = dict(exploit=exploit, total_histories=run['total_histories'],
                   reproduces_archive=dict(bitwise=bool(np.array_equal(policy, stored)),
                                           max_abs=float(np.abs(policy - stored).max()),
                                           archived_exploit=float(ns.exploit(game, contiguous(stored)))))
        weighted, raw = round_attribution(run['averages'])
        rec['attribution_residual'] = float(np.abs(weighted.sum(0) - run['averages'][-1]).max())
        rec['negative_contribution_min'] = float(raw.min())
        own = ns.reach_statistics(game, contiguous(policy))['own']
        full = np.zeros((rounds,) + policy.shape)
        full[:, run['active']] = weighted
        gains = {}
        for name, (seat, observations) in keys.items():
            _, q = diag.best_response(policy, seat)
            rows = [i for i in run['active'] if diag.seats[i] == seat and int(diag.groups[i, 0]) in observations]
            g = gain_by_round(full, policy, own, q, rows, diag.counts)
            per_obs = {int(o): gain_by_round(full, policy, own, q, [i for i in rows if int(diag.groups[i, 0]) == o],
                                             diag.counts).tolist() for o in observations}
            gains[name] = dict(total=float(g.sum()), by_round=g.tolist(), by_observation=per_obs)
        rec['gains'] = gains
        split = region_split(ns, game, diag, policy, np.asarray(ns.Search(game, 'procedural', horizon, 'profile').info()['active']),
                             continuation_regions(ns.game_info(game), ns.Search(game, 'procedural', horizon, 'profile').info()))
        rec['split_check'] = dict(seat1_73_85_91=sum(split['prefix'].get(o, [0, 0])[1] for o in (73, 85, 91)),
                                  seat0_root=split['prefix'].get(0, [0, 0])[0])
        rec['log'] = run['log']
        rec['prefix_rows'] = dict(rows=run['active'].tolist(), observation=[int(diag.groups[i, 0]) for i in run['active']],
                                  seat=[int(diag.seats[i]) for i in run['active']])
        rec['current'] = run['currents'].tolist()            # [round, prefix row, action] after each round
        rec['contribution'] = weighted.tolist()              # weighted per-round average contributions
        result['runs'][mode] = rec
        policies[mode] = policy
        prefix_rows = run['active']
        print(mode, f"exploit {exploit*1e3:.4f} milli", rec['reproduces_archive'], 'residual', rec['attribution_residual'],
              {n: round(v['total']*1e3, 3) for n, v in gains.items()}, rec['split_check'], flush=True)
    # exact prefix-row swaps into the compat-4 deployment: which seat's prefix average carries the excess
    swaps = {}
    root = [i for i in prefix_rows if diag.seats[i] == 0]
    responses = [i for i in prefix_rows if diag.seats[i] == 1 and int(diag.groups[i, 0]) in (73, 85, 91)]
    seat1 = [i for i in prefix_rows if diag.seats[i] == 1]
    for other in ('init', 'compat16', 'check'):
        for name, rows in (('seat-0 root', root), ('seat-1 at 73/85/91', responses), ('all seat-1 prefix', seat1)):
            p = policies['compat4'].copy()
            p[rows] = policies[other][rows]
            q = policies[other].copy()
            q[rows] = policies['compat4'][rows]
            swaps[f'{name} from {other}'] = dict(compat4_with_other=float(ns.exploit(game, contiguous(p))),
                                                 other_with_compat4=float(ns.exploit(game, contiguous(q))))
    result['swaps'] = swaps
    result['root_rounds'] = {o: root_round_swaps(ns, game, result, policies, 'compat4', o) for o in ('init', 'check', 'compat16')}
    for k, v in swaps.items():
        print(k, {a: round(b*1e3, 3) for a, b in v.items()}, flush=True)
    out = OUT/'f1'
    (out/'trace-ld6-d2-0-mixed.json').write_text(json.dumps(result, default=float) + '\n')


def f1seed42(args):
    """F1 seed-42 replication of the S7e in-search runs: LD6 d2 and d4, 32 rounds, the mixed seed-42 network, modes
    cold (network-independent; checked bitwise against the archived S6 cold), check, policy init, compat-4 and
    compat-16, the S6b configurations and tau. Work is relative to cold; deployed exploitability with its exact F1
    anatomy (d2 with re-solves); does the seed-0 mechanism (seat 0's late root average) recur? Root-row swaps and
    round-window swaps of the root average against policy init and cold."""
    from neural_reconstruction import KINDS
    ns = load()
    game, rounds = 'ld6', 32
    net = FrozenNetwork(ROOT/BASES[(game, 42)], playing=ROOT/'results'/'native-search'/'s7'/'s7b'/f'{game}-42-mixed.pt.gz')
    reference = np.load(ROOT/'results'/'native-search'/'reference'/f'{game}.npz')['policy']
    diag = Diagnostics(game, reference)
    result = dict(game=game, rounds=rounds, network='ld6-42-mixed', tau=TAU, cuts={})
    for horizon in ('d2', 'd4'):
        cut = dict(runs={})
        policies = {}
        for mode in ('cold', 'check', 'init', 'compat4', 'compat16'):
            run = traced(ns, net, game, horizon, rounds, mode)
            policy = run['policy']
            policies[mode] = policy
            a = anatomy(ns, game, horizon, policy, resolve=horizon == 'd2')
            a.pop('rows')
            weighted, _ = round_attribution(run['averages'])
            rec = dict(exploit=a['exploit'], total_histories=run['total_histories'],
                       outcomes={k: int(v) for k, v in zip(KINDS, run['outcomes'])},
                       neural=dict(candidates=int(run['work'].get('neural_candidates', 0)),
                                   accepted=int(run['work'].get('neural_accepted', 0))),
                       exhausted_gaps=[x['gap'] for e in run['log'] for v in e['evaluations'].values() for x in v
                                       if x['kind'] == 3],
                       trace=[e['exploit'] for e in run['log']], anatomy=a,
                       prefix_rows=dict(rows=run['active'].tolist(),
                                        observation=[int(diag.groups[i, 0]) for i in run['active']],
                                        seat=[int(diag.seats[i]) for i in run['active']]),
                       current=run['currents'].tolist(), contribution=weighted.tolist())
            if mode == 'cold':
                with np.load(ROOT/'results'/'native-search'/'s6'/'s6b'/'profiles'/f'{game}-{horizon}-ck0.npz') as d:
                    rec['cold_equals_archived_s6'] = bool(np.array_equal(policy, d['cold']))
            cut['runs'][mode] = rec
            sp = a['split']
            print(horizon, mode, f"exploit {a['exploit']*1e3:.3f} milli, work/cold "
                  f"{run['total_histories']/cut['runs']['cold']['total_histories']:.3f}", rec['outcomes'],
                  'prefix', [round(x*1e3, 2) for x in sp['prefix_total']], 'root s0',
                  round(sp['prefix'].get(0, [0, 0])[0]*1e3, 2), rec.get('cold_equals_archived_s6', ''), flush=True)
        for mode, rec in cut['runs'].items():
            rec['work_vs_cold'] = rec['total_histories']/cut['runs']['cold']['total_histories']
        root = [i for i in cut['runs']['cold']['prefix_rows']['rows'] if diag.seats[i] == 0 and int(diag.groups[i, 0]) == 0]
        swaps = {}
        for base in ('compat4', 'compat16'):
            for other in ('init', 'cold'):
                p = policies[base].copy()
                p[root] = policies[other][root]
                q = policies[other].copy()
                q[root] = policies[base][root]
                r = root_round_swaps(ns, game, cut, policies, base, other, observations=(0,))
                swaps[f'{base} root from {other}'] = dict(base_with_other_root=float(ns.exploit(game, contiguous(p))),
                                                          other_with_base_root=float(ns.exploit(game, contiguous(q))),
                                                          windows=r['windows'],
                                                          iterate_tv=r['iterate_tv'])
                print(horizon, base, other, {k: round(v*1e3, 3) for k, v in r['windows'].items()},
                      round(swaps[f'{base} root from {other}']['other_with_base_root']*1e3, 3), flush=True)
        cut['root_swaps'] = swaps
        result['cuts'][horizon] = cut
    (OUT/'f1'/'seed42.json').write_text(json.dumps(result, default=float) + '\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('diagnostic', choices=('f1', 'f1trace', 'f1seed42', 'f2', 'f3', 'f3b', 'f3c', 'f3d'))
    args = parser.parse_args()
    {'f1': f1, 'f1trace': f1trace, 'f1seed42': f1seed42, 'f2': f2, 'f3': f3, 'f3b': f3b, 'f3c': f3c, 'f3d': f3d}[args.diagnostic](args)


if __name__ == '__main__':
    main()
