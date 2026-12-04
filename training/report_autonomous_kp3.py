# SPDX-License-Identifier: BSL-1.0
"""Independent audit, diagnostics and plots for the autonomous KP3 runs (observer only).

    python training/report_autonomous_kp3.py results/calibration/autonomous-kp3

For every run: reload each archived deployment checkpoint of the final 32-checkpoint window from disk, rebuild the
deployed policies, and recompute half-NashConv with the independent compiled-tree best response
(`generic_neural_tree.best_responses`); compare with the in-run trace. For network runs also measure the value
head (vs exact conditional values under the played profile) and the belief head (vs the exact Bayes posterior of
the played profile) at every archived checkpoint. Writes audit.json, summary.json, summary.md and plots.
"""
import json
import sys
from pathlib import Path

import numpy as np

from autonomous_kp3 import (DEALS, OWNER, NNUEActor, audit_half_nashconv, half_nashconv, probabilities,
                            public_ranges, reference_equilibrium)

TEACHER = public_ranges(reference_equilibrium())


def exact_conditional_values(q):
    """E[u_owner | infoset] under profile q (observer)."""
    num, den = np.zeros((4, 3)), np.zeros((4, 3))
    for c0, c1 in DEALS:
        show = 1. if c0 > c1 else -1.
        v3 = q[3, c0] @ np.array([-1., 2 * show])
        v1 = q[1, c1] @ np.array([show, v3])
        v2 = q[2, c1] @ np.array([1., 2 * show])
        v0 = q[0, c0] @ np.array([v1, v2])
        for o, card, reach, val in ((0, c0, 1., v0), (1, c1, q[0, c0, 0], -v1), (2, c1, q[0, c0, 1], -v2),
                                    (3, c0, q[0, c0, 0] * q[1, c1, 1], v3)):
            num[o, card] += reach * val
            den[o, card] += reach
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def exact_posterior(q):
    r = public_ranges(q)
    C = (1 - np.eye(3)) / 6
    J = C[None] * r[:, 0, :, None] * r[:, 1, None, :]
    return J / J.sum((1, 2), keepdims=True)


def network_diagnostics(actor, eps=.02):
    import torch
    sigma = actor.current()
    q = (1 - eps) * sigma + eps / 2
    with torch.no_grad():
        r = public_ranges(sigma)
        out = actor.forward(actor.net, r)
        v = out['values'].numpy()[np.arange(4), OWNER]
        learned = actor.forward(actor.net, None)['joint'].numpy().reshape(4, 3, 3)
    V = exact_conditional_values(q)
    P = exact_posterior(q)
    tv = .5 * np.abs(learned - P).sum((1, 2))
    return dict(value_mae=float(np.abs(v - V).mean()), value_max=float(np.abs(v - V).max()),
                belief_tv_max=float(tv.max()), belief_tv_mean=float(tv.mean()))


def audit_run(js, folder):
    cfg = js['cfg']
    trace = {r['round']: r for r in js['trace']}
    ck = folder / f"{cfg['label']}.checkpoints"
    files = sorted(ck.glob('*.npz' if cfg['learner'] == 'tabular' else '*.pt'))
    window = files[-32:]
    rows, diag = [], []
    actor = None
    if cfg['learner'] != 'tabular':
        import torch
        actor = NNUEActor(cfg['seed'], mode='head' if cfg['learner'] == 'head' else 'full')
    for f in files:
        t = int(f.stem)
        rec = trace[t]
        if cfg['learner'] == 'tabular':
            with np.load(f) as d:
                pols = dict(average_own=d['average'], current_own=d['current'])
        else:
            import torch
            d = torch.load(f, weights_only=False)
            actor.net.load_state_dict(d['current'])
            actor.avg.load_state_dict(d['average'])
            pols = {}
            for ctx in ('own', 'learned', 'teacher'):
                kw = dict(context='given', ranges=TEACHER) if ctx == 'teacher' else dict(context=ctx)
                pols[f'average_{ctx}'] = actor.average(**kw)
                pols[f'current_{ctx}'] = actor.current(**kw)
            diag.append(dict(round=t, games=rec['games'], **network_diagnostics(actor)))
        if f in window:
            row = dict(round=t, games=rec['games'])
            for k, p in pols.items():
                a = audit_half_nashconv(p)
                field = ('deployed_average_' if k.startswith('average') else 'current_') + k.split('_')[1]
                field = {'deployed_average_own': 'deployed_average', 'current_own': 'current'}.get(field, field)
                row[k] = a
                row[k + '_trace_diff'] = abs(a - rec[field])
            rows.append(row)
    keys = [k for k in rows[0] if k not in ('round', 'games') and not k.endswith('diff')]
    res = dict(label=cfg['label'], checkpoints_in_window=len(rows),
               window_rounds=[rows[0]['round'], rows[-1]['round']],
               window_max={k: max(r[k] for r in rows) for k in keys},
               passed={k: bool(len(rows) == 32 and max(r[k] for r in rows) < 1e-3) for k in keys},
               max_trace_diff=max(r[k] for r in rows for k in r if k.endswith('diff')), rows=rows,
               diagnostics=diag)
    return res


def mean_of(trace, key, start=0.5):
    vals = [r[key] for r in trace if key in r and r['round'] >= start * trace[-1]['round']]
    return float(np.mean(vals)) if vals else None


def main(root, pattern='k*/*.json'):
    root = Path(root)
    runs = sorted(root.glob(pattern))
    audits, summary = {}, []
    for p in runs:
        js = json.loads(p.read_text())
        a = audit_run(js, p.parent)
        audits[js['cfg']['label']] = a
        fin = js['final']
        g = js['gates']
        row = dict(label=js['cfg']['label'], arm=js['cfg']['arm'], seed=js['cfg']['seed'], games=js['games'],
                   train_seconds=js['train_seconds'], observer_seconds=js['observer_seconds'],
                   parameters=fin.get('parameters'), trainable=fin.get('trainable', fin.get('parameters')),
                   forward=fin.get('forward'), backward=fin.get('backward'),
                   optimizer_updates=fin.get('optimizer_updates'),
                   gates={k: v for k, v in g.items()}, audit_passed=a['passed'], audit_window_max=a['window_max'],
                   audit_trace_diff=a['max_trace_diff'],
                   ess_fraction_mean=mean_of(js['trace'], 'ess_fraction'),
                   weight_max_max=max(r['weight_max'] for r in js['trace']),
                   weight_mean_mean=mean_of(js['trace'], 'weight_mean'),
                   projection_rmse_mean=mean_of(js['trace'], 'projection_rmse'),
                   projection_max_mean=mean_of(js['trace'], 'projection_max'),
                   realization_kl_mean=mean_of(js['trace'], 'realization_kl'),
                   avg_projection_max_mean=mean_of(js['trace'], 'avg_projection_max'))
        if a['diagnostics']:
            d = a['diagnostics']
            half = [x for x in d if x['round'] >= d[-1]['round'] / 2]
            row.update({k + '_late_mean': float(np.mean([x[k] for x in half]))
                        for k in ('value_mae', 'belief_tv_max')})
            row.update({k + '_final': d[-1][k] for k in ('value_mae', 'belief_tv_max')})
        summary.append(row)
        print(row['label'], {k: v['final_window_max'] for k, v in g.items()}, a['passed'], flush=True)
    (root / 'audit.json').write_text(json.dumps(audits, indent=1, default=float))
    (root / 'summary.json').write_text(json.dumps(summary, indent=1, default=float))
    plots(root, runs)
    table(root, summary)


def plots(root, runs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arms = sorted({json.loads(p.read_text())['cfg']['arm'] for p in runs})
    fig, axes = plt.subplots(len(arms), 1, figsize=(8, 2.6 * len(arms)), sharex=True)
    for ax, arm in zip(np.atleast_1d(axes), arms):
        for p in runs:
            js = json.loads(p.read_text())
            if js['cfg']['arm'] != arm:
                continue
            T = js['trace']
            x = [r['games'] for r in T]
            s = js['cfg']['seed']
            ls = '-' if s in (0, 42) else ':'
            ax.plot(x, [max(r['deployed_average'], 1e-7) for r in T], ls, label=f'average s{s}', lw=1.2)
            ax.plot(x, [max(r['current'], 1e-7) for r in T], ls, label=f'current s{s}', lw=.7, alpha=.6)
            if 'deployed_average_learned' in T[-1]:
                ax.plot(x, [max(r['deployed_average_learned'], 1e-7) for r in T], '--',
                        label=f'average learned-belief s{s}', lw=.8)
        ax.axhline(1e-3, color='k', lw=.6)
        ax.set_yscale('log'); ax.set_xscale('log')
        ax.set_title(arm, fontsize=9)
        ax.set_ylabel('half-NashConv')
        ax.legend(fontsize=6, ncol=3)
    np.atleast_1d(axes)[-1].set_xlabel('cumulative sampled games')
    fig.tight_layout()
    fig.savefig(root / 'convergence.png', dpi=110)


def table(root, summary):
    lines = ['| run | games | avg own window max | first sustained (games) | current own window max | '
             'learned window max | teacher window max | audit | train s | fwd/bwd | updates |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in summary:
        g = r['gates']
        av = g.get('deployed_average') or g.get('deployed_average_own')
        cur = g.get('current') or g.get('current_own')
        lw = g.get('deployed_average_learned', {}).get('final_window_max')
        tw = g.get('deployed_average_teacher', {}).get('final_window_max')
        lines.append(f"| {r['label']} | {r['games']} | {av['final_window_max']:.2e} | {av['first_sustained_games']} "
                     f"| {cur['final_window_max']:.2e} | {'' if lw is None else f'{lw:.2e}'} | "
                     f"{'' if tw is None else f'{tw:.2e}'} | {r['audit_passed'].get('average_own')} | "
                     f"{r['train_seconds']:.0f} | {r['forward']}/{r['backward']} | {r['optimizer_updates']} |")
    (root / 'summary.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
