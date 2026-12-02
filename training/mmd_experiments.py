# SPDX-License-Identifier: BSL-1.0
"""MMD experiments on the native backend (docs/mmd-offpath.md): small-game controls, the Leduc reproduction grid
and the matched-cost perturbation comparison. Traces go to results/mmd-offpath/ as gzipped JSON lines, policy
checkpoints as compressed npz.

    python training/mmd_experiments.py controls  --output results/mmd-offpath
    python training/mmd_experiments.py leduc     --output results/mmd-offpath
    python training/mmd_experiments.py long --iterations 200000 --configs 'label:{json}' ...
    python training/mmd_experiments.py perturbed --output results/mmd-offpath
"""

from argparse import ArgumentParser
from dataclasses import asdict, replace
import gzip
import json
import math
from pathlib import Path

import numpy as np

from mmd import (Config, Game, Mmd, cfr_run, checkpoints, normalize, random_policy, snapshot, teacher_policy,
                 tremble_reference, uniform_policy)

CONTROL_GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13')


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def save_states(path, states, meta):
    arrays = {}
    for label, s in states.items():
        for k in ('policy', 'log_policy', 'magnet', 'average', 'played'):
            if k in s:
                arrays[f'{label}_{k}'] = s[k]
        arrays[f'{label}_t'] = np.array(s['t'])
    arrays['meta'] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)


def epoch(alpha, eta, lo=10, hi=5000):
    """Copy-magnet epoch long enough for a nominal inner contraction of e^-5: K = 5 / (alpha eta)."""
    return int(min(hi, max(lo, math.ceil(5./(alpha*eta)))))


def mmd_run(game, cfg, iterations, init=None, tremble=None, weights=None, per_decade=16, keep_early=100):
    """Run with log-spaced records; keep early, best-transient (lowest last-iterate exploitability) and final."""
    solver = Mmd(game, cfg, init=init, tremble=tremble, weights=weights)
    trace = [solver.record()]
    states, best = {}, (math.inf, None)
    for point in checkpoints(iterations, per_decade):
        solver.advance(point - solver.t)
        row = solver.record()
        trace.append(row)
        if point == keep_early:
            states['early'] = snapshot(solver)
        if row['exploit_current'] < best[0]:
            best = (row['exploit_current'], snapshot(solver))
    states['best'] = best[1]
    states['final'] = snapshot(solver)
    return solver, trace, states


def summary(label, cfg, trace, extra=None):
    final = trace[-1]
    best = min(trace[1:], key=lambda r: r['exploit_current'])
    out = dict(label=label, config=asdict(cfg) if cfg is not None else None, t=final['t'],
               exploit_current=final['exploit_current'], exploit_average=final['exploit_average'],
               best_current=best['exploit_current'], best_current_t=best['t'],
               min_average=min(r['exploit_average'] for r in trace[1:]),
               seconds=final['seconds'], traversals=final['traversals'], history_visits=final['history_visits'],
               finite=all(r.get('finite', True) for r in trace))
    for k in ('regularized_gap', 'alpha_t', 'local_fixed_point_residual', 'perturbed_exploit_current',
              'perturbed_exploit_average'):
        if k in final:
            out[k] = final[k]
    if extra:
        out.update(extra)
    return out


def control_configs(a=.05, e=.5):
    return {
        'dil-ent fixed': Config(eta=e, alpha=a),
        'dil-ent copy': Config(eta=e, alpha=a, magnet='copy', magnet_every=epoch(a, e)),
        'dil-ent anneal': Config(eta=e, alpha=a, alpha_power=.5),
        'dil-ent alt fixed': Config(eta=e, alpha=a, alternating=True),
        'dil-euc fixed': Config(mirror='euclidean', eta=e, alpha=a),
        'dil-euc copy': Config(mirror='euclidean', eta=e, alpha=a, magnet='copy', magnet_every=epoch(a, e)),
        'local-cf copy': Config(feedback='local-cf', eta=e, alpha=a, magnet='copy', magnet_every=epoch(a, e)),
        'local-cond copy': Config(feedback='local-cond', eta=e, alpha=a, magnet='copy', magnet_every=epoch(a, e)),
        'dil-ent copy K10': Config(eta=e, alpha=a, magnet='copy', magnet_every=10),
    }


def controls(args):
    rows = []
    for name in CONTROL_GAMES:
        g = Game(name)
        init = None if args.init_seed is None else random_policy(g.counts, g.width, args.init_seed)
        for label, cfg in control_configs(args.alpha, args.eta).items():
            _, trace, _ = mmd_run(g, cfg, args.iterations, init=init)
            rows.append(dict(game=name, **summary(label, cfg, trace)))
            tag = ('' if args.init_seed is None else f'--random{args.init_seed}') + suffix(args)
            write_jsonl(args.output / 'traces' / 'controls' / f'{name}--{label.replace(" ", "_")}{tag}.jsonl.gz', trace)
            print(name, '%-18s' % label, 'cur %.2e avg %.2e gap %s %.2fs' % (
                rows[-1]['exploit_current'], rows[-1]['exploit_average'],
                '%.1e' % rows[-1]['regularized_gap'] if 'regularized_gap' in rows[-1] else '-', rows[-1]['seconds']),
                flush=True)
        for sched in ('cfr+', 'pdcfr+') if args.init_seed is None else ():
            _, trace = cfr_run(g, sched, args.iterations, per_decade=16)
            rows.append(dict(game=name, **summary(sched, None, trace)))
            write_jsonl(args.output / 'traces' / 'controls' / f'{name}--{sched}.jsonl.gz', trace)
            print(name, '%-18s' % sched, 'cur %.2e avg %.2e' % (rows[-1]['exploit_current'], rows[-1]['exploit_average']),
                  flush=True)
    write_jsonl(args.output / (('controls' if args.init_seed is None else f'controls-random{args.init_seed}') +
                               suffix(args) + '.jsonl.gz'), rows)


def suffix(args):
    return '' if (args.alpha, args.eta) == (.05, .5) else f'-a{args.alpha:g}-e{args.eta:g}'


def leduc_configs():
    """Published-style settings plus a modest sensitivity grid."""
    cfgs = {
        # MMD paper (Sokota et al.), App. H.3, behavioural 'unweighted' Leduc schedule
        'pub H3 local-cond eta=1/sqrt(t) alpha=5/sqrt(t)': Config(feedback='local-cond', eta=1., alpha=5., eta_power=.5,
                                                                  alpha_power=.5),
        # App. H.5 moving magnet: alpha = 1, eta = 0.1, rho <- rho^(1-0.05) pi^0.05 (behavioural)
        'pub H5 local-cond alpha=1 eta=.1 mix=.05': Config(feedback='local-cond', eta=.1, alpha=1., magnet='mix',
                                                           magnet_rate=.05),
        'pub H5 dilated alpha=1 eta=.1 mix=.05': Config(eta=.1, alpha=1., magnet='mix', magnet_rate=.05),
        'pub H5 dil-euc alpha=1 eta=.1 mix=.05': Config(mirror='euclidean', eta=.1, alpha=1., magnet='mix',
                                                        magnet_rate=.05),
    }
    for mirror, tag in (('entropy', 'dil-ent'), ('euclidean', 'dil-euc')):
        for alpha in (1e-3, 1e-2, 1e-1):
            for eta in (.3, 3., 30.):
                cfgs[f'{tag} fixed a={alpha:g} e={eta:g}'] = Config(mirror=mirror, eta=eta, alpha=alpha)
                cfgs[f'{tag} copy a={alpha:g} e={eta:g}'] = Config(mirror=mirror, eta=eta, alpha=alpha, magnet='copy',
                                                                   magnet_every=epoch(alpha, eta))
    for fb in ('local-cf', 'local-cond'):
        for alpha, eta in ((1e-2, 3.), (1e-1, 3.)):
            cfgs[f'{fb} copy a={alpha:g} e={eta:g}'] = Config(feedback=fb, eta=eta, alpha=alpha, magnet='copy',
                                                              magnet_every=epoch(alpha, eta))
    cfgs['dil-ent unreg e=3'] = Config(eta=3., alpha=0.)
    cfgs['dil-ent anneal a=.1/sqrt(t) e=3'] = Config(eta=3., alpha=.1, alpha_power=.5)
    return cfgs


def leduc(args):
    g = Game('leduc')
    rows = []
    ckdir = args.output / 'checkpoints' / 'leduc'
    ckdir.mkdir(parents=True, exist_ok=True)
    for label, cfg in leduc_configs().items():
        _, trace, states = mmd_run(g, cfg, args.iterations)
        slug = label.replace(' ', '_').replace('/', '÷').replace('=', '')
        write_jsonl(args.output / 'traces' / 'leduc' / f'{slug}.jsonl.gz', trace)
        save_states(ckdir / f'{slug}.npz', states, dict(label=label, config=asdict(cfg)))
        rows.append(dict(game='leduc', **summary(label, cfg, trace)))
        r = rows[-1]
        print('%-48s cur %.2e avg %.2e best %.2e@%d gap %s %.2fs' % (
            label, r['exploit_current'], r['exploit_average'], r['best_current'], r['best_current_t'],
            '%.1e' % r['regularized_gap'] if 'regularized_gap' in r else '-', r['seconds']), flush=True)
    for sched in ('cfr+', 'pdcfr+'):
        state, trace = cfr_run(g, sched, args.iterations, per_decade=16)
        write_jsonl(args.output / 'traces' / 'leduc' / f'{sched}.jsonl.gz', trace)
        rows.append(dict(game='leduc', **summary(sched, None, trace)))
        print('%-48s cur %.2e avg %.2e' % (sched, rows[-1]['exploit_current'], rows[-1]['exploit_average']), flush=True)
        np.savez_compressed(ckdir / f'{sched}.npz', current=state[0], average=normalize(state[2], g.counts))
    write_jsonl(args.output / 'leduc.jsonl.gz', rows)


def perturbed(args):
    """(A) original, (B) uniform eps = 1e-4, (C) fixed quantal tau = 0.1, eps = 2.324e-4 (the #66 Leduc pair)."""
    g = Game('leduc')
    teacher, bench = teacher_policy()
    games = {'A-original': (0., None),
             'B-uniform': (1e-4, tremble_reference('uniform', teacher=teacher, bench=bench)),
             'C-quantal': (2.324e-4, tremble_reference('quantal', tau=.1, teacher=teacher, bench=bench))}
    rows = []
    ckdir = args.output / 'checkpoints' / 'perturbed'
    ckdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ckdir / 'tremble.npz', uniform=games['B-uniform'][1], quantal=games['C-quantal'][1],
                        teacher=teacher)
    teacher_e = g.exploit(teacher)
    refs = {}
    for gname, (eps, q) in games.items():
        cost = g.exploit(g.play(teacher, eps, q)) - teacher_e if eps else 0.
        state, trace = cfr_run(g, 'pdcfr+', args.reference_iterations, eps=eps, tremble=q, per_decade=4)
        ref = g.play(normalize(state[2], g.counts), 0, None)
        refs[gname] = ref
        np.savez_compressed(ckdir / f'reference-{gname}.npz', average=ref, current=state[0])
        write_jsonl(args.output / 'traces' / 'perturbed' / f'{gname}--pdcfr+.jsonl.gz', trace)
        rows.append(dict(game=gname, eps=eps, intrinsic_cost_teacher=cost,
                         **summary('pdcfr+ reference', None, trace)))
        print(gname, 'cost %.3e' % cost, 'pdcfr+ ref: original %.3e perturbed %.3e' % (
            trace[-1]['exploit_average'], trace[-1].get('perturbed_exploit_average', trace[-1]['exploit_average'])),
            flush=True)
    for label, cfg in perturbed_configs(args).items():
        for gname, (eps, q) in games.items():
            for init_name in ('uniform', 'random1'):
                init = None if init_name == 'uniform' else random_policy(g.counts, g.width, 1)
                c = replace(cfg, eps=eps)
                _, trace, states = mmd_run(g, c, args.iterations, init=init, tremble=q)
                slug = f'{gname}--{label}--{init_name}'.replace(' ', '_').replace('=', '')
                write_jsonl(args.output / 'traces' / 'perturbed' / f'{slug}.jsonl.gz', trace)
                save_states(ckdir / f'{slug}.npz', states, dict(label=label, game=gname, init=init_name,
                                                                 config=asdict(c)))
                ref_e = refs[gname]
                final = states['final']['played']
                extra = dict(eps=eps, init=init_name, perturbation=gname,
                             original_minus_reference_original=g.exploit(final) - g.exploit(ref_e),
                             reference_original_exploit=g.exploit(ref_e))
                rows.append(dict(game=gname, **summary(label, c, trace, extra)))
                r = rows[-1]
                print('%-10s %-34s %-7s orig cur %.2e avg %.2e | pert cur %s | gap %s %.1fs' % (
                    gname, label, init_name, r['exploit_current'], r['exploit_average'],
                    '%.2e' % r['perturbed_exploit_current'] if 'perturbed_exploit_current' in r else '-',
                    '%.1e' % r['regularized_gap'] if 'regularized_gap' in r else '-', r['seconds']), flush=True)
    write_jsonl(args.output / 'perturbed.jsonl.gz', rows)


def long_runs(args):
    """Selected Leduc configurations to --iterations (default for this stage: 200,000), with checkpoints."""
    g = Game('leduc')
    rows = []
    ckdir = args.output / 'checkpoints' / 'leduc-long'
    ckdir.mkdir(parents=True, exist_ok=True)
    for label, cfg in perturbed_configs(args).items():
        _, trace, states = mmd_run(g, cfg, args.iterations, per_decade=8)
        slug = label.replace(' ', '_').replace('=', '')
        write_jsonl(args.output / 'traces' / 'leduc-long' / f'{slug}.jsonl.gz', trace)
        save_states(ckdir / f'{slug}.npz', states, dict(label=label, config=asdict(cfg)))
        rows.append(dict(game='leduc', **summary(label, cfg, trace)))
        r = rows[-1]
        print('%-40s cur %.2e avg %.2e best %.2e@%d %.1fs' % (label, r['exploit_current'], r['exploit_average'],
                                                           r['best_current'], r['best_current_t'], r['seconds']),
              flush=True)
    write_jsonl(args.output / 'leduc-long.jsonl.gz', rows)


def perturbed_configs(args):
    cfgs = {}
    for spec in args.configs:
        label, _, rest = spec.partition(':')
        kw = json.loads(rest)
        cfgs[label] = Config(**kw)
    return cfgs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('controls', 'leduc', 'long', 'perturbed'))
    parser.add_argument('--output', type=Path, default=Path('results/mmd-offpath'))
    parser.add_argument('--iterations', type=int, default=20000)
    parser.add_argument('--reference-iterations', type=int, default=100000)
    parser.add_argument('--alpha', type=float, default=.05, help='controls: regularization')
    parser.add_argument('--eta', type=float, default=.5, help='controls: stepsize')
    parser.add_argument('--init-seed', type=int, help='controls: seeded random interior initial strategy')
    parser.add_argument('--configs', nargs='*', default=[], help='perturbed: label:{json Config kwargs}')
    args = parser.parse_args()
    {'controls': controls, 'leduc': leduc, 'long': long_runs, 'perturbed': perturbed}[args.stage](args)


if __name__ == '__main__':
    main()
