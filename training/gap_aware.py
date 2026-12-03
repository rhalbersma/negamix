# SPDX-License-Identifier: BSL-1.0
"""Gap-aware fitting: a 2 x 2 factorial (representation x objective) on S7 contexts, evaluated by one exact oracle.

Representation
  free     one free logit vector per (context, continuation row): no parameter sharing;
  shared   the existing three-headed NegamixNNUE (Leduc seed-0 E-quantal base, unchanged architecture); its policy
           head read at every public state of the context's subtree with the teacher-propagated ranges (the S7b
           training inputs) during fitting. Only the policy enters either loss.
Objective
  imitation  mean over continuation rows of KL(target || policy) (S7b's policy loss; identical for both
             representations), averaged over contexts;
  gap        the exact conditional saddle gap (BR_0 + BR_1) / joint mass of each context's continuation game
             (`ContinuationGame`, equal to the native check to 1e-15), averaged over contexts, in two variants:
               exact     its subgradient (the max at each best-responding row);
               smoothed  an entropic surrogate: each max replaced by tau log sum exp(Q / tau), with tau = rho * Z
                         (Z the context's joint mass, so rho is in conditional units), annealed geometrically from
                         rho = 0.05 to 1e-4. It is an upper bound on the exact gap at every tau.
Matching. Every arm starts from the same point (the base network's policy at these contexts: the free logits are its
log-probabilities) and runs the same number of full-batch Adam steps with a cosine-decayed learning rate (free 0.1 to
0.001, shared 1e-3 to 1e-5). Work is counted as gradient evaluations (steps x contexts) and best-response passes (two
per context per gap-loss step); evaluation passes are counted separately and excluded from the wall time.
Oracle. Every variant is evaluated by the same native exact check (`Local.check`) at tau = 1e-2: for free logits the
fitted policy; for the shared network both the fitted (teacher-propagated) candidate and the deployed candidate
(`FrozenNetwork.reconstruct`, own-policy propagation). Contexts: S7b's 40-context fixture (the first 40 train-split
contexts of Leduc d2) and the first 160; the shared fits are also evaluated on 40 held-out contexts (generalization,
not fitted). The teacher-propagated inputs are the S7b training rows, stored in float32 (2e-8 from float64).
"""

from argparse import ArgumentParser
import json
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from native_search import load
from neural_boundary import BASES, FrozenNetwork
from s7_followup import ContinuationGame, kl, logits_of
from search_evaluation import Context
from search_training import SPLITS, SearchRows, duplicates, load_contexts, train_select

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'gap-aware'
TAU = 1e-2


class SmoothedGame(ContinuationGame):
    """ContinuationGame with an entropic best response: max_a Q -> t log sum_a exp(Q / t), t = rho * Z."""

    rho = 0.

    def best_response(self, policy, s):
        if self.rho <= 0:
            return super().best_response(policy, s)
        t = self.rho*self.Z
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
            best = t*torch.logsumexp(Q/t, 1)
            nested = par >= 0
            q = q.index_add(0, par[nested], best[nested])
            total = total + (w[~nested]*best[~nested]).sum()
        return total


def contexts(ns, d, keep, net, ctx):
    items = []
    off = d['policy_offset']
    for k in keep:
        o = int(d['observation'][k])
        state = list(ctx.boundary['d2']).index(o)
        rows = ctx.rows['d2'][state]
        trow = d['policy_rows'][off[k]:off[k + 1]]
        tpol = d['policy'][off[k]:off[k + 1]].astype(float)
        at = {int(r): j for j, r in enumerate(trow)}
        target = np.stack([tpol[at[int(r)]] for r in rows])
        target /= target.sum(1, keepdims=True)
        r0, r1 = ctx.native('d2', o, d['range'][k])
        items.append(dict(k=int(k), observation=o, state=state, rows=rows, target=target, native=(r0, r1),
                          range=d['range'][k], game=SmoothedGame(ns, 'leduc', rows, d['range'][k], net.game.row_rank)))
    return items


class Shared:
    """The network's policy at every context row, from one batched forward over the teacher-propagated rows."""

    def __init__(self, frozen, d, items):
        self.frozen = frozen
        keep = [it['k'] for it in items]
        S = SearchRows(frozen, {'d2': d}, lambda dd: np.isin(np.arange(len(dd['split'])), keep))
        g = frozen.game
        self.obs = S.obs
        self.ranges = torch.from_numpy(S.ranges.astype(float))
        self.features = g.features.subset(torch.from_numpy(S.obs))
        self.compat = torch.from_numpy(g.chance[S.obs])
        self.mask = torch.from_numpy(frozen.type_mask[S.obs])
        self.legal = torch.from_numpy(g.legal[S.obs])
        self.seat = torch.from_numpy(np.asarray(g.seat[S.obs]))
        where = {(k, int(o)): b for b, ((_, k), o) in enumerate(zip(S.source, S.obs))}
        self.index = []
        for it in items:
            b = [where[(it['k'], int(g.row_obs[r]))] for r in it['rows']]
            self.index.append((torch.tensor(b), torch.tensor([int(g.row_rank[r]) for r in it['rows']])))
        self.rows = len(S.obs)

    def policies(self):
        out = self.frozen.net(self.features, self.compat, self.mask, self.legal, self.ranges, need_joint=False)
        pol = out['policy'][torch.arange(self.rows), self.seat]          # [rows, T, A] of the acting seat
        return [pol[b, r] for b, r in self.index]


def deployed(frozen, ctx, items):
    """The shared network's deployed candidates (own-policy propagation), as the search would query them."""
    out = []
    with torch.no_grad():
        for it in items:
            q = dict(state=it['state'], observation=it['observation'], range0=it['native'][0], range1=it['native'][1])
            out.append(frozen.reconstruct(ctx.boundary['d2'], [q], ctx.rows['d2'])[0][0])
    return out


def check(ctx, items, policies):
    return np.array([ctx.local['d2'].check(it['observation'], *it['native'], np.ascontiguousarray(np.asarray(p)))['gap']
                     for it, p in zip(items, policies)])


def summary(gaps, kls=None):
    g = np.asarray(gaps)
    out = dict(accepted=int((g <= TAU).sum()), contexts=int(len(g)), acceptance=float(np.mean(g <= TAU)),
               gap_median=float(np.median(g)), gap_worst=float(g.max()))
    if kls is not None:
        out['kl_mean'] = float(np.mean(kls))
    return out


def fit(representation, objective, items, ctx, frozen, shared, steps, record, mix=0.):
    """One arm. Returns its trace (exact evaluations at the record steps) and work. mix > 0 (diagnostic only)
    starts free logits from the base policy mixed with mix x uniform over legal actions."""
    if representation == 'free':
        with torch.no_grad():
            start = [logits_of((1 - mix)*p.detach() + mix*it['game'].legal/it['game'].legal.sum(1, keepdim=True))
                     for it, p in zip(items, shared.policies())]
        params = [x.clone().requires_grad_(True) for x in start]
        lr0, lr1 = .1, .001
    else:
        params = [p for p in frozen.net.parameters()]
        frozen.net.train()
        for p in params:
            p.requires_grad_(True)
        lr0, lr1 = 1e-3, 1e-5
    opt = torch.optim.Adam(params, lr=lr0)
    work = dict(steps=0, gradient_evaluations=0, best_response_passes=0, evaluation_checks=0, seconds=0.)
    trace = []

    def policies():
        if representation == 'free':
            return [it['game'].policy(x) for it, x in zip(items, params)]
        return shared.policies()

    def evaluate(step):
        with torch.no_grad():
            pols = policies()
            kls = [float(kl(it['target'], p, it['game'].legal)) for it, p in zip(items, pols)]
            fitted = check(ctx, items, [p.numpy() for p in pols])
        row = dict(step=step, fitted=summary(fitted, kls))
        if representation == 'shared':
            row['deployed'] = summary(check(ctx, items, deployed(frozen, ctx, items)))
        work['evaluation_checks'] += len(items)*(2 if representation == 'shared' else 1)
        trace.append(row)
        return row
    evaluate(0)
    for step in range(1, steps + 1):
        t0 = perf_counter()
        frac = (step - 1)/max(steps - 1, 1)
        opt.param_groups[0]['lr'] = lr1 + (lr0 - lr1)*.5*(1 + cos(pi*frac))
        rho = .05*(1e-4/.05)**frac if objective == 'gap-smoothed' else 0.
        opt.zero_grad()
        pols = policies()
        if objective == 'imitation':
            loss = sum(kl(it['target'], p, it['game'].legal) for it, p in zip(items, pols))/len(items)
        else:
            for it in items:
                it['game'].rho = rho
            loss = sum(it['game'].gap(p) for it, p in zip(items, pols))/len(items)
            work['best_response_passes'] += 2*len(items)
        loss.backward()
        opt.step()
        work['steps'] += 1
        work['gradient_evaluations'] += len(items)
        work['seconds'] += perf_counter() - t0
        if step in record:
            evaluate(step)
    for it in items:
        it['game'].rho = 0.
    if representation == 'shared':
        frozen.net.eval()
    return trace, work


def run(steps=1000, record=(25, 50, 100, 200, 400, 600, 800, 1000), sizes=(40, 160), heldout=40):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ns = load()
    d = load_contexts('leduc', ['d2'])['d2']
    ctx = Context(ns, 'leduc')
    base = ROOT/BASES[('leduc', 0)]
    probe = FrozenNetwork(base)
    reached = np.isfinite(d['target_gap'])
    held = np.flatnonzero((d['split'] == SPLITS.index('heldout')) & reached & ~duplicates(d))[:heldout]
    held_items = contexts(ns, d, held, probe, ctx)
    out = dict(design=dict(steps=steps, sizes=list(sizes), heldout=len(held_items), tau=TAU,
                           matching=('equal full-batch Adam steps from the same start (the base network policy); '
                                     'cosine lr: free 0.1 -> 0.001, shared 1e-3 -> 1e-5'),
                           fixture='the first n train-split contexts of Leduc d2 (n = 40: S7b memorization fixture)'),
               fixtures={})
    for size in sizes:
        fixture = contexts(ns, d, np.flatnonzero(train_select(d))[:size], probe, ctx)
        arms = {}
        for representation in ('free', 'shared'):
            for objective in ('imitation', 'gap-exact', 'gap-smoothed'):
                frozen = FrozenNetwork(base)                  # a fresh copy of the base for every arm
                shared = Shared(frozen, d, fixture)
                trace, work = fit(representation, objective, fixture, ctx, frozen, shared, steps, set(record))
                arm = dict(representation=representation, objective=objective, trace=trace, work=work,
                           final=trace[-1],
                           best_step=min(trace, key=lambda r: (-r['fitted']['accepted'], r['fitted']['gap_median']))['step'])
                if representation == 'shared':
                    arm['heldout_deployed'] = summary(check(ctx, held_items, deployed(frozen, ctx, held_items)))
                arms[f'{representation} x {objective}'] = arm
                print(size, representation, objective, trace[-1]['fitted'], trace[-1].get('deployed'),
                      arm.get('heldout_deployed'), {k: round(v, 1) if isinstance(v, float) else v for k, v in work.items()},
                      flush=True)
        out['fixtures'][str(size)] = arms
    return out


def diagnose(steps=1000):
    """Mechanism checks on the 40-context fixture (not part of the matched factorial):
    D1 saturation: for every context the free gap-exact arm leaves above tau, the base policy's smallest probability on
       the actions an exact solution uses, and the same arm restarted from a desaturated start (1% uniform mixed in);
    D2 convergence: the three shared arms with 4x the steps each (matched to each other, not to the 1x factorial);
    D3 the base network's own acceptance (fitted and deployed candidates, and on the held-out contexts)."""
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    ns = load()
    d = load_contexts('leduc', ['d2'])['d2']
    ctx = Context(ns, 'leduc')
    base = ROOT/BASES[('leduc', 0)]
    probe = FrozenNetwork(base)
    fixture = contexts(ns, d, np.flatnonzero(train_select(d))[:40], probe, ctx)
    reached = np.isfinite(d['target_gap'])
    held = np.flatnonzero((d['split'] == SPLITS.index('heldout')) & reached & ~duplicates(d))[:40]
    held_items = contexts(ns, d, held, probe, ctx)
    out = {}
    shared = Shared(probe, d, fixture)
    with torch.no_grad():
        base_pols = [p.detach().clone() for p in shared.policies()]
    out['D3_base'] = dict(fitted=summary(check(ctx, fixture, [p.numpy() for p in base_pols])),
                          deployed=summary(check(ctx, fixture, deployed(probe, ctx, fixture))),
                          heldout_deployed=summary(check(ctx, held_items, deployed(probe, ctx, held_items))))
    # D1
    frozen = FrozenNetwork(base)
    sh = Shared(frozen, d, fixture)
    trace, _ = fit('free', 'gap-exact', fixture, ctx, frozen, sh, steps, {steps})
    with torch.no_grad():
        start = [logits_of(p) for p in base_pols]
    # rerun to read the final policies (fit returns traces only): replay the identical deterministic arm
    params = [x.clone().requires_grad_(True) for x in start]
    opt = torch.optim.Adam(params, lr=.1)
    for step in range(1, steps + 1):
        frac = (step - 1)/max(steps - 1, 1)
        opt.param_groups[0]['lr'] = .001 + (.1 - .001)*.5*(1 + cos(pi*frac))
        opt.zero_grad()
        loss = sum(it['game'].gap(it['game'].policy(x)) for it, x in zip(fixture, params))/len(fixture)
        loss.backward()
        opt.step()
    final = [it['game'].policy(x).detach() for it, x in zip(fixture, params)]
    gaps = check(ctx, fixture, [p.numpy() for p in final])
    stuck = []
    for c in np.flatnonzero(gaps > TAU):
        it = fixture[c]
        sol = ctx.local['d2'].solve(it['observation'], *it['native'], 8192, 1e-9, 32)
        need = (sol['policy'] > 1e-3) & it['game'].legal.numpy()
        stuck.append(dict(context=int(c), k=it['k'], final_gap=float(gaps[c]), solution_gap=float(sol['gap']),
                          base_min_prob_on_needed=float(base_pols[c].numpy()[need].min()),
                          final_min_prob_on_needed=float(final[c].numpy()[need].min()),
                          final_legal_logit_spread=float(params[c].detach()[it['game'].legal].max()
                                                         - params[c].detach()[it['game'].legal].min())))
    frozen = FrozenNetwork(base)
    sh = Shared(frozen, d, fixture)
    mixed, _ = fit('free', 'gap-exact', fixture, ctx, frozen, sh, steps, {steps}, mix=.01)
    out['D1_saturation'] = dict(replay_matches_factorial=summary(gaps) == {k: v for k, v in trace[-1]['fitted'].items()
                                                                      if k != 'kl_mean'},
                                stuck=stuck, desaturated_start=mixed[-1]['fitted'], base_start=trace[-1]['fitted'])
    # D2: every shared arm at 4x the steps (the three are matched to each other at 4x)
    out['D2_shared_4x'] = {}
    for objective in ('imitation', 'gap-exact', 'gap-smoothed'):
        frozen = FrozenNetwork(base)
        sh = Shared(frozen, d, fixture)
        long, work = fit('shared', objective, fixture, ctx, frozen, sh, 4*steps, {steps, 2*steps, 4*steps})
        out['D2_shared_4x'][objective] = dict(trace=long, work=work, heldout_deployed=summary(
            check(ctx, held_items, deployed(frozen, ctx, held_items))))
    for k, v in out.items():
        print(k, json.dumps(v, default=float)[:800], flush=True)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--output', default=None)
    parser.add_argument('--diagnose', action='store_true')
    args = parser.parse_args()
    if args.diagnose:
        out = diagnose(args.steps)
        args.output = args.output or str(OUT/'diagnostics.json')
    else:
        out = run(args.steps)
        args.output = args.output or str(OUT/'factorial.json')
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
