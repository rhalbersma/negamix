# SPDX-License-Identifier: BSL-1.0
"""Selective counterfactual normalization of dilated MMD through the dilated mirror-map weights
(docs/mmd-offpath.md, "Selective normalization").

The utility gradient is never changed: normalization acts only through the per-information-set weights w_I of the
dilated regularizer psi_w(x) = sum_I w_I x_p(I) d(pi_I), i.e. through the metric (step geometry) and the regularized
objective's KL weights. With w_I = m_I (counterfactual mass, normalized per seat to max 1) the local step is in
conditional units; w_I = 1 is the unnormalized method.

Experiments (Leduc; suspect = obs 53 'krrc|K|k'):
 1. oracle localization: unnormalized / global / obs-53 rows only / obs-53 subtree rows (adaptive masses).
 2. partial normalization w_I = (m_I + delta)^beta, from FIXED masses (the PDCFR+ reference, or the run's own iterate
    frozen at t = 1,000) or ADAPTIVE masses (recomputed at every magnet epoch).
 3. game-independent selection (no observation numbers, no reference), adaptive per epoch, fixed rules:
    'low-reach':  select I if m_I < kappa (= 1e-4);
    'starved':    select I if m_I < tau * m^BR_I (tau = 1e-2), where m^BR_I is I's counterfactual mass when the
                  opponent plays its best response to the current strategy (how much the exploiter visits I);
    selected rows get w_I = max(m_I, 1e-12), all others w_I = 1. Diagnostics also rank every row by potential
    unilateral reach (opponent reach replaced by 1), the starvation ratio m_I / m^BR_I and the best-response weight
    x_own(I) m^BR_I (sensitivity of the opponent's best-response value to I's rows, up to the local value spread).
"""

from argparse import ArgumentParser
from dataclasses import asdict
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np

from cpp_backend import contiguous
from mmd import Config, Mmd, checkpoints, normalize, random_policy
from mmd_mechanisms import offpath_split, state_metrics
from tabular_offpath import Analysis

OUT = Path('results/mmd-offpath/selective')
FLOOR = 1e-12
CONFIGS = {   # the best existing copy-magnet configurations, unchanged
    'dil-ent': Config(eta=3., alpha=.01, magnet='copy', magnet_every=167),
    'dil-euc': Config(mirror='euclidean', eta=.3, alpha=.1, magnet='copy', magnet_every=167),
}


# ------------------------------------------------------------------------------------------- indicators
def masses(an, p):
    """Counterfactual mass of every row (its seat's opponent and chance reach), normalized per seat to max 1."""
    m = np.zeros(an.g.rows)
    for seat in (0, 1):
        ms = an.g.native.counterfactual_mass(contiguous(p), seat)
        rows = an.g.seats == seat
        m[rows] = ms[rows]/ms[rows].max()
    return m


def raw_masses(an, p):
    m = np.zeros(an.g.rows)
    for seat in (0, 1):
        ms = an.g.native.counterfactual_mass(contiguous(p), seat)
        rows = an.g.seats == seat
        m[rows] = ms[rows]
    return m


def potential_reach(an):
    """Counterfactual mass with the opponent's reach replaced by 1: chance mass of the row's histories, the largest
    reach any opponent strategy can put on the row (each history is reached by one pure opponent sequence)."""
    ones = np.where(an.g.legal, 1., 0.)
    return raw_masses(an, ones)


def br_masses(an, p):
    """m^BR_I: counterfactual mass of each row when the opponent plays its best response to p."""
    out = np.zeros(an.g.rows)
    for seat in (0, 1):
        prof, _, _ = an.best_response(p, 1 - seat)
        ms = an.g.native.counterfactual_mass(contiguous(prof), seat)
        rows = an.g.seats == seat
        out[rows] = ms[rows]
    return out


def own_reach(an, p):
    out = np.ones(an.g.rows)
    for i in range(an.g.rows):
        pi_, pa = an.g.parents[i]
        out[i] = 1. if pi_ < 0 else out[pi_]*p[pi_, pa]
    return out


def indicators(an, p):
    m = raw_masses(an, p)
    mbr = br_masses(an, p)
    pot = potential_reach(an)
    return dict(mass=m, br_mass=mbr, potential=pot,
                starvation=np.where(mbr > 0, m/np.where(mbr > 0, mbr, 1.), np.inf),
                br_weight=own_reach(an, p)*mbr, mass_normalized=masses(an, p))


def select(rule, ind, kappa=1e-4, tau=1e-2):
    if rule == 'low-reach':
        return ind['mass_normalized'] < kappa
    if rule == 'starved':
        return ind['mass'] < tau*ind['br_mass']
    raise ValueError(rule)


# ------------------------------------------------------------------------------------------- weight rules
class Weights:
    """Callable (solver, t) -> weights or None, evaluated at every magnet epoch start."""

    def __init__(self, kind, an, rows=None, beta=1., delta=FLOOR, source='adaptive', reference=None, rule=None,
                 freeze_at=1000):
        self.kind, self.an, self.rows, self.beta, self.delta = kind, an, rows, beta, delta
        self.source, self.reference, self.rule, self.freeze_at = source, reference, rule, freeze_at
        self.fixed = None
        self.selected_history = []
        if kind == 'partial' and source == 'fixed-ref':
            self.fixed = self.partial(masses(an, reference))

    def partial(self, m):
        return (m + self.delta)**self.beta

    def __call__(self, solver, t):
        an = self.an
        if self.kind == 'none':
            return None
        if self.kind in ('global', 'oracle'):
            m = np.maximum(masses(an, solver.played()), FLOOR)
            if self.kind == 'global':
                return m
            w = np.ones(an.g.rows)
            w[self.rows] = m[self.rows]
            return w
        if self.kind == 'partial':
            if self.source == 'fixed-ref':
                return self.fixed
            if self.source == 'fixed-early':
                if self.fixed is None and t >= self.freeze_at:
                    self.fixed = self.partial(masses(an, solver.played()))
                return self.fixed if self.fixed is not None else None
            return self.partial(masses(an, solver.played()))
        if self.kind == 'select':
            ind = indicators(an, solver.played())
            sel = select(self.rule, ind)
            self.selected_history.append((t, np.flatnonzero(sel)))
            w = np.ones(an.g.rows)
            w[sel] = np.maximum(ind['mass_normalized'][sel], FLOOR)
            return w
        raise ValueError(self.kind)


# ------------------------------------------------------------------------------------------- runner
def run(an, cfg, iterations, weights, ref, suspect, init=None, per_decade=4, extra_points=(20000,), label=''):
    solver = Mmd(an.g, cfg, init=init)
    fixed_cfg = Config(**{**cfg.__dict__, 'magnet': 'fixed'})
    solver.cfg = fixed_cfg
    K = cfg.magnet_every
    points = sorted(set(p for p in checkpoints(iterations, per_decade) + list(extra_points) if p <= iterations))
    tail_start = int(.9*iterations)
    rows, epoch_tail, pi = [], [], 0
    t = 0
    start = time.perf_counter()
    weight_seconds = 0.
    while t < iterations:
        w0 = time.perf_counter()
        w = weights(solver, t)
        weight_seconds += time.perf_counter() - w0
        solver.weights = None if w is None else contiguous(np.asarray(w, dtype=float))
        solver.magnet[:] = solver.policy
        solver.log_magnet[:] = solver.log_policy
        nxt = min(t + K, iterations)
        while pi < len(points) and points[pi] <= nxt:
            solver.advance(points[pi] - solver.t)
            rows.append(measure(an, solver, ref, suspect, label, weight_seconds))
            pi += 1
        solver.advance(nxt - solver.t)
        t = nxt
        if t >= tail_start:
            epoch_tail.append(an.exploit(solver.played()))
    tail = np.log10(np.maximum(epoch_tail, 1e-300))
    stability = dict(epochs=len(epoch_tail), log10_std=float(tail.std()), max_over_min=float(10**(tail.max() - tail.min())),
                     final_over_best=float(rows[-1]['exploit']/min(r['exploit'] for r in rows[1:])),
                     finite=bool(np.isfinite(solver.policy).all()))
    return solver, rows, stability, time.perf_counter() - start


def measure(an, solver, ref, suspect, label, weight_seconds):
    cand = solver.played()
    row = dict(label=label, t=solver.t, seconds=solver.seconds, weight_seconds=weight_seconds,
               traversals=solver.traversals, exploit_average=an.exploit(solver.average_policy()),
               **offpath_split(an, cand, ref))
    row.update({f'suspect_{k}': v for k, v in state_metrics(an, cand, ref, suspect).items()})
    r = solver.regularized()
    if r is not None:
        row['regularized_gap'] = r['gap']
    rows53 = an.rows_at[suspect]
    m = raw_masses(an, cand)[rows53]
    w = np.ones(len(rows53)) if solver.weights is None else solver.weights[rows53]
    row['suspect_weights'] = w.tolist()
    # effective local step in conditional units at the suspect rows: eta * cf mass / weight
    row['suspect_effective_signal'] = (solver.cfg.eta*m/w).tolist()
    return row


def summary(label, rows, stability, wall, extra=None):
    last = rows[-1]
    at20 = next((r for r in rows if r['t'] == 20000), None)
    adv = [x for x in last['suspect_advantage']['brcont'] if x is not None]
    out = dict(label=label, t=last['t'], exploit=last['exploit'], exploit_average=last['exploit_average'],
               exploit_20k=at20['exploit'] if at20 else None,
               exploit_average_20k=at20['exploit_average'] if at20 else None,
               regularized_gap=last.get('regularized_gap'), suspect_downstream=last['suspect_substitution_downstream'],
               suspect_share=last['suspect_substitution_downstream']/last['exploit'] if last['exploit'] > 0 else 0.,
               suspect_downstream_20k=at20['suspect_substitution_downstream'] if at20 else None,
               offpath_replaced=last['exploit_offpath_replaced'], onpath_replaced=last['exploit_onpath_replaced'],
               suspect_advantage_brcont=last['suspect_advantage']['brcont'], max_advantage=max(adv) if adv else None,
               suspect_mass=last['suspect_responder_cf_mass'], suspect_effective_signal=last['suspect_effective_signal'],
               stability=stability, wall_seconds=wall, mmd_seconds=last['seconds'], traversals=last['traversals'])
    if extra:
        out.update(extra)
    return out


def show(s):
    st = s['stability']
    print('%-46s E %.2e (20k %s) avg %.2e gap %s | obs53 down %.1e (%.0f%%) maxadv %s mass %.0e sig %.0e | '
          'off %.2e on %.2e | tail std %.2f max/min %.1f fin/best %.1f | %.0fs' % (
              s['label'], s['exploit'], '%.2e' % s['exploit_20k'] if s['exploit_20k'] else '-', s['exploit_average'],
              '%.0e' % s['regularized_gap'] if s['regularized_gap'] is not None else '-', s['suspect_downstream'],
              100*s['suspect_share'], '%.3f' % s['max_advantage'] if s['max_advantage'] is not None else '-',
              max(s['suspect_mass']), max(s['suspect_effective_signal']), s['offpath_replaced'], s['onpath_replaced'],
              st['log10_std'], st['max_over_min'], st['final_over_best'], s['wall_seconds']), flush=True)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + '\n')


def slug(label):
    return label.replace(' ', '_').replace('=', '').replace('/', '-').replace(',', '')


def go(an, label, cfg, weights, iterations, ref, suspect, init=None, extra=None, summaries=None):
    _, rows, stab, wall = run(an, cfg, iterations, weights, ref, suspect, init=init, label=label)
    write(OUT / 'traces' / f'{slug(label)}.jsonl.gz', rows)
    s = summary(label, rows, stab, wall, extra)
    if isinstance(weights, Weights) and weights.selected_history:
        s['selection'] = selection_summary(an, weights, suspect)
    show(s)
    summaries.append(s)
    return s


def selection_summary(an, weights, suspect):
    rows53 = set(an.rows_at[suspect].tolist())
    hist = weights.selected_history
    late = [sel for t, sel in hist if t >= .5*hist[-1][0]]
    hit = [bool(rows53 & set(sel.tolist())) for _, sel in hist]
    return dict(epochs=len(hist), fraction_epochs_selecting_obs53=float(np.mean(hit)),
                first_epoch_t_selecting_obs53=next((t for (t, _), h in zip(hist, hit) if h), None),
                late_fraction_selecting_obs53=float(np.mean([bool(rows53 & set(s.tolist())) for s in late])),
                mean_selected_rows=float(np.mean([len(s) for _, s in hist])),
                final_selected_states=sorted(set(int(an.b.row_obs[i]) for i in hist[-1][1])))


# ------------------------------------------------------------------------------------------- experiments
def experiment1(an, ref, args, summaries):
    s = args.suspect
    sub = an.rows(an.subtree(s))
    for name, cfg in CONFIGS.items():
        for init_name in ('uniform', 'random1'):
            init = None if init_name == 'uniform' else random_policy(an.g.counts, an.g.width, 1)
            for kind, rows in (('none', None), ('global', None), ('oracle', an.rows_at[s]), ('oracle', sub)):
                tag = {'none': 'unnormalized', 'global': 'global'}.get(kind) or (
                    'obs53 rows' if len(rows) == len(an.rows_at[s]) else 'obs53 subtree')
                go(an, f'E1 {name} {tag} {init_name}', cfg, Weights(kind, an, rows=rows), args.long, ref, s,
                   init=init, extra=dict(experiment=1, mirror=name, variant=tag, init=init_name), summaries=summaries)


def experiment2(an, ref, args, summaries):
    s = args.suspect
    for name, cfg in CONFIGS.items():
        for beta in (.25, .5, .75, 1.):
            for delta in (1e-12, 1e-6, 1e-3):
                for source in ('fixed-ref', 'fixed-early', 'adaptive'):
                    w = Weights('partial', an, beta=beta, delta=delta, source=source, reference=ref)
                    go(an, f'E2 {name} beta={beta:g} delta={delta:g} {source}', cfg, w, args.short, ref, s,
                       extra=dict(experiment=2, mirror=name, beta=beta, delta=delta, source=source),
                       summaries=summaries)


def experiment3(an, ref, args, summaries, iterations=None):
    s = args.suspect
    for name, cfg in CONFIGS.items():
        for rule in ('low-reach', 'starved'):
            go(an, f'E3 {name} select={rule}', cfg, Weights('select', an, rule=rule), iterations or args.long, ref, s,
               extra=dict(experiment=3, mirror=name, rule=rule), summaries=summaries)


def robustness(an, ref, args, summaries):
    """The beta = 0.25 dilated-Euclidean result from the seeded random start (no new parameters)."""
    s = args.suspect
    init = random_policy(an.g.counts, an.g.width, 1)
    for source in ('fixed-ref', 'fixed-early', 'adaptive'):
        w = Weights('partial', an, beta=.25, delta=1e-6, source=source, reference=ref)
        go(an, f'E2r dil-euc beta=0.25 delta=1e-06 {source} random1', CONFIGS['dil-euc'], w, args.long, ref, s, init=init,
           extra=dict(experiment='2r', mirror='dil-euc', beta=.25, delta=1e-6, source=source, init='random1'),
           summaries=summaries)


def control(an, ref, args, summaries):
    """Step-size controls for the partial-normalization result: weights w = (m + delta)^beta <= 1 also enlarge the
    local step everywhere, so the unweighted method is rerun with eta x2 and x4 (same alpha and magnet epoch), and
    the weight distribution of the beta = 0.25 rule is reported."""
    s = args.suspect
    base = CONFIGS['dil-euc']
    for factor in (2., 4.):
        cfg = Config(**{**base.__dict__, 'eta': base.eta*factor})
        go(an, f'C dil-euc unweighted eta x{factor:g}', cfg, Weights('none', an), args.long, ref, s,
           extra=dict(experiment='control', mirror='dil-euc', eta_factor=factor), summaries=summaries)
    data = np.load('results/mmd-offpath/checkpoints/leduc-long/dil-euc_copy_a.1_e.3.npz')
    m = masses(an, normalize(data['final_played'], an.g.counts))
    for beta in (.25, .5):
        w = (m + 1e-6)**beta
        q = np.quantile(w, [.1, .5, .9])
        print('beta %.2f: weight quantiles 10/50/90%% %s, min %.1e' % (beta, np.round(q, 3), w.min()), flush=True)
        summaries.append(dict(experiment='control', weight_quantiles_beta=beta, q10=q[0], q50=q[1], q90=q[2],
                              minimum=float(w.min())))


def indicator_ranks(an, p, suspect):
    """Rank (1 = most fragile) of the suspect's rows among all rows of the same seat under each indicator."""
    ind = indicators(an, p)
    rows = an.rows_at[suspect]
    seat = int(an.b.seat[suspect])
    same = np.flatnonzero(an.g.seats == seat)
    keys = dict(low_mass=ind['mass_normalized'], starvation_ratio=ind['starvation'],
                br_weight=-ind['br_weight'], potential_minus=-ind['potential'])
    out = {}
    for k, v in keys.items():
        order = same[np.argsort(v[same], kind='stable')]
        rank = {int(i): r + 1 for r, i in enumerate(order)}
        out[k] = [rank[int(i)] for i in rows]
    out['rows_of_seat'] = len(same)
    out['suspect_values'] = {k: ind[k][rows].tolist() for k in ('mass', 'br_mass', 'potential', 'starvation', 'br_weight')}
    out['selected_low_reach'] = sorted(set(int(an.b.row_obs[i]) for i in np.flatnonzero(select('low-reach', ind))))
    out['selected_starved'] = sorted(set(int(an.b.row_obs[i]) for i in np.flatnonzero(select('starved', ind))))
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('experiments', nargs='+', choices=('1', '2', '2r', '3', 'control', 'ranks', 'ld6', 'ld6-ranks'))
    parser.add_argument('--short', type=int, default=20000)
    parser.add_argument('--long', type=int, default=200000)
    parser.add_argument('--suspect', type=int, default=53)
    args = parser.parse_args()
    if 'ld6' in args.experiments:
        ld6(args)
        return
    if 'ld6-ranks' in args.experiments:
        ld6_ranks(args)
        return
    an = Analysis('leduc')
    ref = normalize(np.load('results/mmd-offpath/checkpoints/leduc/pdcfr+.npz')['average'], an.g.counts)
    print('PDCFR+ reference exploit %.2e, obs %d %s public reach %.1e' % (
        an.exploit(ref), args.suspect, an.labels[args.suspect], an.public_reach(ref)[args.suspect]), flush=True)
    for e in args.experiments:
        summaries = []
        if e == 'ranks':
            ranks = {}
            for path in ('leduc-long/dil-ent_copy_a.01_e3', 'leduc-long/dil-euc_copy_a.1_e.3'):
                data = np.load(f'results/mmd-offpath/checkpoints/{path}.npz')
                for key in ('best_played', 'final_played'):
                    r = indicator_ranks(an, normalize(data[key], an.g.counts), args.suspect)
                    ranks[f'{path} {key}'] = r
                    print(path, key, {k: v for k, v in r.items() if k != 'suspect_values'}, flush=True)
            (OUT / 'indicator-ranks.json').write_text(json.dumps(ranks, indent=1, default=float))
            continue
        {'1': experiment1, '2': experiment2, '2r': robustness, '3': experiment3, 'control': control}[e](an, ref, args, summaries)
        write(OUT / f'experiment{e}.jsonl.gz', summaries)


def ld6_ranks(args):
    """Do the game-independent indicators single out LD6 obs 2? Indicator ranks of obs 2's rows on the 20k final
    iterates (results/mmd-offpath/ld6/finals.npz) and on transient iterates (t = 737), where obs 2 still carried
    exploitability. No training beyond the 737-iteration transients."""
    from tabular_offpath import reference_policy
    an = Analysis('ld6')
    s = 2
    out = {}
    finals = np.load('results/mmd-offpath/ld6/finals.npz')
    pols = {f'final {k}': normalize(finals[k], an.g.counts) for k in finals.files}
    for name, cfg in CONFIGS.items():
        solver = Mmd(an.g, cfg)
        solver.advance(737)
        pols[f'transient t=737 {name}'] = solver.played().copy()
    for label, p in pols.items():
        r = indicator_ranks(an, p, s)
        out[label] = r
        print('%-40s E %.2e ranks %s | starved selects %d states (obs 2: %s), low-reach %d (obs 2: %s)' % (
            label, an.exploit(p), {k: r[k] for k in ('low_mass', 'starvation_ratio', 'br_weight')},
            len(r['selected_starved']), 2 in r['selected_starved'], len(r['selected_low_reach']),
            2 in r['selected_low_reach']), flush=True)
    (OUT / 'ld6-indicator-ranks.json').write_text(json.dumps(out, indent=1, default=float))


def ld6(args):
    """The game-independent rules only, on LD6 (suspect obs 2), against the Q1 PDCFR+ reference."""
    from tabular_offpath import reference_policy
    an = Analysis('ld6')
    ref = reference_policy('ld6')
    s = 2 if args.suspect == 53 else args.suspect
    summaries = []
    for name, cfg in CONFIGS.items():
        for rule in ('starved', 'low-reach'):
            go(an, f'LD6 {name} select={rule}', cfg, Weights('select', an, rule=rule), args.short, ref, s,
               extra=dict(experiment='ld6', mirror=name, rule=rule), summaries=summaries)
    write(OUT / 'ld6.jsonl.gz', summaries)


if __name__ == '__main__':
    main()
