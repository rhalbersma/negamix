# SPDX-License-Identifier: BSL-1.0
"""Stage 4: mechanisms behind MMD's slow Leduc last-iterate convergence (docs/mmd-offpath.md).

H1 Bayesian amplification: leaked deviation probabilities -> posterior shift at an off-path state -> a response that is
   appropriate for the shifted posterior but exploitable.
H2 counterfactual reach starvation: the responder's learning signal at an off-path state is weighted by the
   deviator's (tiny) reach, so its rows stay under-optimized whatever the posterior.
H3 intrinsic optimization difficulty: regularization bias of the objective, magnet schedule, conditioning, numerics.

Measurements (all exact):
* trajectory: off-path / on-path split of exploitability (replace all candidate rows at states the reference reaches
  with public probability < threshold by the reference's rows, and vice versa), the suspect state's downstream
  substitution gain, the responder's counterfactual mass and row TV, the deviator's posterior TV and deterrence advantage;
* normalized feedback: dilated MMD whose dilated weights are the rows' counterfactual masses (refreshed at every magnet
  epoch), i.e. a sequence-form method stepping in conditional units, against the unweighted method;
* the regularized objective: fixed uniform magnet at small alpha (bias), and fixed magnet = the reference equilibrium
  (no bias: the saddle point is the reference), where any remaining slowness is dynamics, not objective;
* CFR+ current iterate as a scale-free regret-matching contrast.
"""

from argparse import ArgumentParser
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np

from cpp_backend import contiguous
from mmd import Config, Mmd, checkpoints, normalize, uniform_policy
from tabular_offpath import Analysis, reference_policy


def offpath_split(an, cand, ref, threshold=1e-6):
    reach_ref = an.public_reach(ref)
    off = [o for o in range(an.nobs) if reach_ref[o] < threshold]
    on = [o for o in range(an.nobs) if reach_ref[o] >= threshold]
    e = an.exploit(cand)
    e_off = an.exploit(an.patch(cand, ref, an.rows(off)))
    e_on = an.exploit(an.patch(cand, ref, an.rows(on)))
    return dict(exploit=e, exploit_offpath_replaced=e_off, exploit_onpath_replaced=e_on,
                offpath_states=len(off), offpath_rows=int(len(an.rows(off))))


def advantage(an, p, s):
    """Deviator's strict advantage of the deviation into s over its best alternative, per type, with the current
    continuation and with the deviator's best-response continuation (positive: the deviation is strictly better)."""
    d, par, a = an.deviation_of(s)
    cond, mass = an.conditional_values(p)
    _, qbr, _ = an.best_response(p, d)
    out = dict(current=[], brcont=[])
    for i in an.rows_at[par]:
        n = an.g.counts[i]
        others = [b for b in range(n) if b != a]
        if mass[i] > 0:
            out['current'].append(float(cond[i, a] - cond[i, others].max()))
            qb = qbr[i, :n]/mass[i]
            out['brcont'].append(float(qb[a] - qb[others].max()))
        else:
            out['current'].append(None)
            out['brcont'].append(None)
    return out


def state_metrics(an, cand, ref, s):
    d, par, a = an.deviation_of(s)
    e = an.exploit(cand)
    e_sub = an.exploit(an.patch(cand, ref, an.rows(an.subtree(s))))
    e_down = an.exploit(an.patch(cand, ref, an.rows_at[s]))
    _, mass = an.conditional_values(cand)
    m = an.mechanism(cand, ref, s)
    return dict(substitution_downstream=e - e_down, substitution_subtree=e - e_sub,
                responder_cf_mass=[float(mass[i]) for i in an.rows_at[s]], response_tv=m['response_tv'],
                posterior_tv=m['posterior_tv_deviator'], max_abs_log_reach_error=m['max_abs_log_reach_error'],
                deviation_probability=m['deviation_probability_candidate'], advantage=advantage(an, cand, s))


def trajectory(an, cfg, iterations, ref, suspect, per_decade=4, weights_fn=None, magnet=None, label=''):
    """Run MMD (optionally with refreshed cf-mass weights at each copy epoch) and analyse log-spaced iterates."""
    g = an.g
    solver = Mmd(g, cfg, magnet=magnet)
    rows = []
    points = checkpoints(iterations, per_decade)
    if weights_fn is not None:     # epochs are driven here: weights and magnet refreshed every magnet_every steps
        k = cfg.magnet_every
        fixed = Config(**{**cfg.__dict__, 'magnet': 'fixed'})
        solver.cfg = fixed
        t, pi = 0, 0
        while t < iterations:
            solver.weights = contiguous(weights_fn(solver.played()))
            solver.magnet[:] = solver.policy
            solver.log_magnet[:] = solver.log_policy
            nxt = min(t + k, iterations)
            while pi < len(points) and points[pi] <= nxt:
                solver.advance(points[pi] - solver.t)
                rows.append(record(an, solver, ref, suspect, label))
                pi += 1
            solver.advance(nxt - solver.t)
            t = nxt
        return solver, rows
    for point in points:
        solver.advance(point - solver.t)
        rows.append(record(an, solver, ref, suspect, label))
    return solver, rows


def record(an, solver, ref, suspect, label):
    cand = solver.played()
    row = dict(label=label, t=solver.t, seconds=solver.seconds, traversals=solver.traversals,
               **offpath_split(an, cand, ref))
    row.update({f'suspect_{k}': v for k, v in state_metrics(an, cand, ref, suspect).items()})
    r = solver.regularized()
    if r is not None:
        row['regularized_gap'] = r['gap']
    return row


def cf_mass_weights(an, floor):
    def weights(p):
        w = np.zeros(an.g.rows)
        for seat in (0, 1):
            m = an.g.native.counterfactual_mass(contiguous(p), seat)
            rows = an.g.seats == seat
            w[rows] = m[rows]/m[rows].max()
        return np.maximum(w, floor)
    return weights


def cfr_current_analysis(an, ref, suspect, iterations):
    g = an.g
    p = contiguous(uniform_policy(g.counts, g.width))
    state = [p, contiguous(np.zeros_like(p)), contiguous(np.zeros_like(p)), contiguous(np.zeros_like(p))]
    rows, t = [], 0
    for point in checkpoints(iterations, 4):
        g.native.advance(*state, t, point, 'cfr+')
        t = point
        cur = state[0].copy()
        row = dict(label='cfr+ current', t=t, **offpath_split(an, cur, ref))
        row.update({f'suspect_{k}': v for k, v in state_metrics(an, cur, ref, suspect).items()})
        rows.append(row)
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/mmd-offpath/mechanisms.jsonl.gz'))
    parser.add_argument('--iterations', type=int, default=200000)
    parser.add_argument('--suspect', type=int, default=53, help='suspect off-path public state (Leduc krrc|K|k)')
    parser.add_argument('--floor', type=float, default=1e-12)
    parser.add_argument('--game', choices=('leduc', 'ld6'), default='leduc')
    parser.add_argument('--transient', type=int, nargs='*', help='LD6: analyse the iterates at these iterations')
    parser.add_argument('--perturbed-analysis', action='store_true', help='only analyse the stage-5 checkpoints')
    args = parser.parse_args()
    if args.game == 'ld6':
        (ld6_transient if args.transient else ld6_main)(args)
        return
    if args.perturbed_analysis:
        perturbed_analysis(suspect=args.suspect)
        return
    an = Analysis('leduc')
    ref = reference_policy()
    s = args.suspect
    runs = []

    def go(label, cfg, **kw):
        start = time.perf_counter()
        solver, rows = trajectory(an, cfg, args.iterations, ref, s, label=label, **kw)
        runs.extend(rows)
        last = rows[-1]
        print('%-44s E %.2e | off-path replaced %.2e on-path replaced %.2e | suspect down %.2e sub %.2e '
              'mass %s respTV %s postTV %.2f adv(br) %s | %.0fs' % (
                  label, last['exploit'], last['exploit_offpath_replaced'], last['exploit_onpath_replaced'],
                  last['suspect_substitution_downstream'], last['suspect_substitution_subtree'],
                  ['%.0e' % x for x in last['suspect_responder_cf_mass']],
                  ['%.2f' % x for x in last['suspect_response_tv']], last['suspect_posterior_tv'],
                  ['-' if x is None else '%.3f' % x for x in last['suspect_advantage']['brcont']],
                  time.perf_counter() - start), flush=True)
        return solver

    K = 167
    go('dil-ent copy a=.01 e=3', Config(eta=3., alpha=.01, magnet='copy', magnet_every=K))
    go('dil-euc copy a=.1 e=.3', Config(mirror='euclidean', eta=.3, alpha=.1, magnet='copy', magnet_every=K))
    go('local-cond copy a=.1 e=.03', Config(feedback='local-cond', eta=.03, alpha=.1, magnet='copy',
                                            magnet_every=1667))
    go('local-cf copy a=.01 e=3', Config(feedback='local-cf', eta=3., alpha=.01, magnet='copy', magnet_every=K))
    # normalized (conditional-scale) feedback inside the sequence-form method: dilated weights = cf masses
    for alpha, eta in ((.01, 3.), (.1, .3), (.1, .03)):
        go(f'dil-ent cf-weighted copy a={alpha:g} e={eta:g}',
           Config(eta=eta, alpha=alpha, magnet='copy', magnet_every=epoch_len(alpha, eta)),
           weights_fn=cf_mass_weights(an, args.floor))
    # the regularized objective: fixed uniform magnet (bias) and fixed magnet at the reference equilibrium
    go('dil-ent fixed a=1e-3 e=.3', Config(eta=.3, alpha=1e-3))
    go('dil-ent fixed a=3e-3 e=1', Config(eta=1., alpha=3e-3))
    go('dil-ent magnet=reference a=.01 e=3', Config(eta=3., alpha=.01), magnet=ref)
    go('dil-ent magnet=reference a=.1 e=3', Config(eta=3., alpha=.1), magnet=ref)
    runs.extend(cfr_current_analysis(an, ref, s, min(args.iterations, 20000)))
    last = runs[-1]
    print('cfr+ current 20k E %.2e off-path replaced %.2e on-path replaced %.2e suspect down %.2e' % (
        last['exploit'], last['exploit_offpath_replaced'], last['exploit_onpath_replaced'],
        last['suspect_substitution_downstream']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, 'wt') as f:
        for r in runs:
            f.write(json.dumps(r) + '\n')


def epoch_len(alpha, eta):
    return int(min(5000, max(10, math.ceil(5./(alpha*eta)))))



def perturbed_analysis(directory=Path('results/mmd-offpath/checkpoints/perturbed'),
                       output=Path('results/mmd-offpath/perturbed-analysis.jsonl.gz'), suspect=53):
    """Stage 5 diagnostics of the final played strategies against the exact (PDCFR+) reference of the same game.
    Exploitability and deterrence are measured in the original game; the off-path split uses the perturbed
    reference's public reach (threshold 1e-6)."""
    an = Analysis('leduc')
    refs = {g: np.load(directory / f'reference-{g}.npz')['average'] for g in ('A-original', 'B-uniform', 'C-quantal')}
    q1 = reference_policy()
    rows = []
    for path in sorted(directory.glob('*--*.npz')):
        gname = path.name.split('--')[0]
        data = np.load(path)
        meta = json.loads(str(data['meta']))
        cand = normalize(data['final_played'], an.g.counts)
        ref = refs[gname]
        row = dict(file=path.name, game=gname, label=meta['label'], init=meta['init'],
                   **offpath_split(an, cand, ref))
        row.update({f'suspect_{k}': v for k, v in state_metrics(an, cand, ref, suspect).items()})
        row['suspect_vs_q1'] = {k: v for k, v in state_metrics(an, cand, q1, suspect).items()
                                if k in ('posterior_tv', 'response_tv', 'max_abs_log_reach_error')}
        row['reference_advantage'] = advantage(an, ref, suspect)
        rows.append(row)
        print('%-60s E %.2e off-repl %.2e on-repl %.2e | susp down %.1e mass %.0e postTV %.2f respTV %.2f '
              'logerr %.1f adv(br) %s ref adv %s' % (
                  path.name[:60], row['exploit'], row['exploit_offpath_replaced'], row['exploit_onpath_replaced'],
                  row['suspect_substitution_downstream'], max(row['suspect_responder_cf_mass']),
                  row['suspect_posterior_tv'], max(row['suspect_response_tv']),
                  row['suspect_max_abs_log_reach_error'] or float('nan'),
                  ['-' if x is None else '%.3f' % x for x in row['suspect_advantage']['brcont']],
                  ['-' if x is None else '%.3f' % x for x in row['reference_advantage']['brcont']]), flush=True)
    with gzip.open(output, 'wt') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def ld6_main(args):
    """LD6 H2 replication with the Leduc settings (no new grid), focused on obs 2 ('1a': seat 0 opens with the
    dominated claim 1, seat 1 accepts and claims). Writes trajectories and final-iterate diagnostics."""
    from tabular_offpath import Analysis
    out = Path('results/mmd-offpath/ld6')
    out.mkdir(parents=True, exist_ok=True)
    an = Analysis('ld6')
    ref = reference_policy('ld6')
    s = 2 if args.suspect == 53 else args.suspect
    print('reference exploit %.3e; suspect obs %d %s (seat %d)' % (an.exploit(ref), s, an.labels[s], an.b.seat[s]),
          flush=True)
    K = 167
    runs = {
        'dil-ent copy a=.01 e=3': (Config(eta=3., alpha=.01, magnet='copy', magnet_every=K), None),
        'dil-euc copy a=.1 e=.3': (Config(mirror='euclidean', eta=.3, alpha=.1, magnet='copy', magnet_every=K), None),
        'local-cond copy a=.1 e=.03': (Config(feedback='local-cond', eta=.03, alpha=.1, magnet='copy',
                                              magnet_every=1667), None),
        'dil-ent cf-weighted copy a=.1 e=.3': (Config(eta=.3, alpha=.1, magnet='copy', magnet_every=K),
                                               cf_mass_weights(an, args.floor)),
    }
    rows, finals = [], {}
    for label, (cfg, wfn) in runs.items():
        start = time.perf_counter()
        solver, traj = trajectory(an, cfg, args.iterations, ref, s, per_decade=3, weights_fn=wfn, label=label)
        rows.extend(traj)
        finals[label] = solver.played().copy()
        summarize(traj[-1], label, time.perf_counter() - start)
        flush(out / 'mechanisms.jsonl.gz', rows)
    start = time.perf_counter()
    g = an.g
    p = contiguous(uniform_policy(g.counts, g.width))
    state = [p, contiguous(np.zeros_like(p)), contiguous(np.zeros_like(p)), contiguous(np.zeros_like(p))]
    t = 0
    for point in checkpoints(args.iterations, 3):
        g.native.advance(*state, t, point, 'pdcfr+')
        t = point
        for kind, pol in (('current', state[0].copy()), ('average', normalize(state[2], g.counts))):
            row = dict(label=f'pdcfr+ {kind}', t=t, **offpath_split(an, pol, ref))
            row.update({f'suspect_{k}': v for k, v in state_metrics(an, pol, ref, s).items()})
            rows.append(row)
    finals['pdcfr+ current'] = state[0].copy()
    summarize(rows[-2], 'pdcfr+ current', time.perf_counter() - start)
    summarize(rows[-1], 'pdcfr+ average', 0.)
    flush(out / 'mechanisms.jsonl.gz', rows)
    np.savez_compressed(out / 'finals.npz', **{k.replace(' ', '_'): v for k, v in finals.items()})
    report = {}
    for label, pol in finals.items():
        rep = an.report(pol, ref, top=6)
        rep['mechanism'] = [an.mechanism(pol, ref, s)]
        rep['substitutions'] = [an.substitutions(pol, ref, s)]
        report[label] = rep
        sub = rep['substitutions'][0]
        print('%-36s E %.2e | obs %d down %.2e up %.2e both %.2e subtree %.2e | controls %s | sigma-reach top %s' % (
            label, rep['exploit'], s, sub['downstream (responder rows at s)']['reduction'],
            sub['upstream (deviator rows at p)']['reduction'], sub['both']['reduction'],
            sub['subtree (all rows at s and below)']['reduction'],
            ['%d:%.1e/%.1e' % (c['observation'], c['downstream_reduction'], c['subtree_reduction'])
             for c in sub['negative_controls']],
            [(x['observation'], x['label'], round(x['share'], 2)) for x in rep['deviation']['sigma-reach']['states'][:3]]),
            flush=True)
    (out / 'diagnostics.json').write_text(json.dumps(report, indent=1))


def ld6_transient(args):
    """LD6 obs-2 substitutions (downstream / upstream / both / subtree, matched controls) and mechanism at transient
    iterates, where obs 2 still carries exploitability."""
    from tabular_offpath import Analysis
    out = Path('results/mmd-offpath/ld6')
    an = Analysis('ld6')
    ref = reference_policy('ld6')
    s = 2
    cfgs = {
        'dil-ent copy a=.01 e=3': (Config(eta=3., alpha=.01, magnet='copy', magnet_every=167), None),
        'dil-euc copy a=.1 e=.3': (Config(mirror='euclidean', eta=.3, alpha=.1, magnet='copy', magnet_every=167), None),
        'local-cond copy a=.1 e=.03': (Config(feedback='local-cond', eta=.03, alpha=.1, magnet='copy',
                                              magnet_every=1667), None),
        'dil-ent cf-weighted copy a=.1 e=.3': (Config(eta=.3, alpha=.1, magnet='copy', magnet_every=167),
                                               cf_mass_weights(an, args.floor)),
    }
    report = {}
    for label, (cfg, wfn) in cfgs.items():
        for t in args.transient:
            solver, _ = trajectory(an, cfg, t, ref, s, per_decade=1, weights_fn=wfn, label=label)
            pol = solver.played().copy()
            sub = an.substitutions(pol, ref, s)
            mech = an.mechanism(pol, ref, s)
            dev = {}
            for form in ('sigma-reach', 'br-reach'):
                dv = an.deviation_decomposition(pol, form)
                dob = np.zeros(an.nobs)
                np.add.at(dob, an.b.row_obs, dv)
                dev[form] = float(dob[s]/dv.sum())
            report[f'{label} @ {t}'] = dict(substitutions=sub, mechanism=mech, obs_share=dev, exploit=sub['exploit'])
            print('%-36s t %5d E %.2e | obs2 down %.2e up %.2e both %.2e subtree %.2e | controls %s | share sig %.2f '
                  'br %.2f | postTV %.2f respTV %.2f logerr %.1f | adv(br) %s ref %s | dev p %s' % (
                      label, t, sub['exploit'], sub['downstream (responder rows at s)']['reduction'],
                      sub['upstream (deviator rows at p)']['reduction'], sub['both']['reduction'],
                      sub['subtree (all rows at s and below)']['reduction'],
                      ['%d:%.1e/%.1e' % (c['observation'], c['downstream_reduction'], c['subtree_reduction'])
                       for c in sub['negative_controls']], dev['sigma-reach'], dev['br-reach'],
                      mech['posterior_tv_deviator'], max(mech['response_tv']), mech['max_abs_log_reach_error'] or 0.,
                      [round(x, 3) for x in mech['deterrence_margin_brcont_candidate'][:2]],
                      [round(x, 3) for x in mech['deterrence_margin_brcont_reference'][:2]],
                      ['%.0e' % x for x in mech['deviation_probability_candidate'][:3]]), flush=True)
    (out / 'transient.json').write_text(json.dumps(report, indent=1))


def summarize(last, label, seconds):
    adv = last['suspect_advantage']['brcont']
    print('%-36s t %d E %.2e | off-path replaced %.2e on-path replaced %.2e | obs down %.2e sub %.2e | responder '
          'mass max %.1e | respTV %.2f postTV %.3f | adv(br) max %s | %.0fs' % (
              label, last['t'], last['exploit'], last['exploit_offpath_replaced'], last['exploit_onpath_replaced'],
              last['suspect_substitution_downstream'], last['suspect_substitution_subtree'],
              max(last['suspect_responder_cf_mass']), max(last['suspect_response_tv']), last['suspect_posterior_tv'],
              '%.3f' % max(x for x in adv if x is not None) if any(x is not None for x in adv) else '-', seconds),
          flush=True)


def flush(path, rows):
    with gzip.open(path, 'wt') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


if __name__ == '__main__':
    main()
