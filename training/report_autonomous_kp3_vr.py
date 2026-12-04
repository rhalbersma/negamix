# SPDX-License-Identifier: BSL-1.0
"""Report for the KP3 variance-reduction campaign: gates, exact estimator variance, temporal noise of the
optimistic predictor, independent audit of reloaded checkpoints, curves.

Usage: python training/report_autonomous_kp3_vr.py results/calibration/autonomous-kp3-vr [--audit]"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autonomous_kp3 import audit_half_nashconv  # noqa: E402

FIELDS = ('reference_average', 'deployed_average_own', 'deployed_average_learned', 'deployed_average',
          'current_own', 'current')


def load_runs(root):
    runs = {}
    for f in sorted(Path(root).glob('*/*.json')):
        d = json.loads(f.read_text())
        if 'gates' in d:
            runs[d['cfg']['label']] = (f, d)
    return runs


def design_of(cfg):
    if cfg.get('estimator') == 'fullwidth':
        return 'fullwidth'
    return f"{cfg.get('chance', 'iid')}/{'none' if cfg.get('estimator', 'os') == 'os' else cfg.get('baseline')}"


def estimator_summary(path, cfg):
    """Median over checkpoints (second half) of the exact gradient variance of each design at the run's own
    frozen profiles, as a ratio to the baseline estimator (os, iid) at the same profile."""
    f = Path(str(path).replace('.json', '.estimators.json.gz'))
    if not f.exists():
        return {}
    diag = json.load(gzip.open(f, 'rt'))
    diag = [d for d in diag if d['round'] > cfg['rounds'] // 2]
    if not diag:
        return {}
    out = {}
    for k in diag[0]:
        if isinstance(diag[0][k], dict) and 'grad_var' in diag[0][k]:
            r = [d[k]['grad_var'] / d['os_iid']['grad_var'] for d in diag]
            out[k] = dict(ratio_median=float(np.median(r)), grad_var_median=float(np.median([d[k]['grad_var'] for d in diag])),
                          snr_median=float(np.median([d[k]['snr'] for d in diag])))
    if 'baseline_rmse' in diag[0]:
        out['baseline_rmse_median'] = float(np.median([d['baseline_rmse'] for d in diag]))
    ess = np.array([d['ess'] for d in diag], dtype=float)
    out['ess_per_infoset_action_median'] = np.nanmedian(ess, 0).round(4).tolist()
    return out


def temporal(path):
    """Noise of the sampled centered signal e_t = g_t - E[g_t | sigma_t] (exact mean from the observer log) over
    the second half of the run: lag-1 autocorrelation, and the variance of the optimistic predictor
    2 e_t - e_{t-1} relative to Var(e_t) (5 under independence)."""
    f = Path(str(path).replace('.json', '.signals.npz'))
    if not f.exists():
        return {}
    z = np.load(f)
    g, m = z['g'].astype(float), z['mean'].astype(float)
    e = (g - m)[len(g) // 2:, ..., 0].reshape(-1, 12)        # centered: action 1 = -action 0
    v = e.var(0)
    ok = v > 1e-20
    if not ok.any():
        return dict(noise_var_total=float(v.sum()))
    lag = ((e[1:] * e[:-1]).mean(0) - e[1:].mean(0) * e[:-1].mean(0))[ok] / v[ok]
    opt = (2 * e[1:] - e[:-1]).var(0)[ok] / v[ok]
    sig = m[len(m) // 2:, ..., 0].reshape(-1, 12)
    dsig = np.abs(np.diff(sig, axis=0)).mean(0)[ok]
    return dict(noise_var_total=float(v.sum()), lag1_autocorr_median=float(np.median(lag)),
                lag1_autocorr_range=[float(lag.min()), float(lag.max())],
                optimistic_var_ratio_median=float(np.median(opt)),
                optimistic_var_ratio_range=[float(opt.min()), float(opt.max())],
                signal_drift_per_round_median=float(np.median(dsig)),
                noise_sd_median=float(np.median(np.sqrt(v[ok]))))


def matched_wall(d, seconds):
    """Reference / deployed average at the last checkpoint with train_seconds <= seconds."""
    rows = [r for r in d['trace'] if r['train_seconds'] <= seconds]
    r = rows[-1] if rows else d['trace'][0]
    return {k: r[k] for k in ('reference_average', 'deployed_average', 'games') if k in r}


def audit(path, d, window=32):
    """Rebuild the deployed average network of the final window from the archived compressed checkpoints and
    re-evaluate with the independent compiled-tree best response, own and learned-belief contexts."""
    import torch
    from autonomous_kp3 import make_learner
    from autonomous_kp3_vr import trunk_hash
    cfg = d['cfg']
    ck = sorted(Path(str(path).replace('.json', '.checkpoints')).glob('*'))
    ck = ck[-window:]
    if cfg['learner'] == 'tabular':
        res = []
        for c in ck:
            z = np.load(c)
            res.append(audit_half_nashconv(z['average']))
        trace = [r['deployed_average'] for r in d['trace'] if r['round'] > 1][-window:]
        return dict(audit_max=max(res), trace_max=max(trace), max_abs_diff=float(np.max(np.abs(np.array(res) - trace))))
    L = make_learner(cfg)
    sha0 = trunk_hash(L.avg)
    own, learned = [], []
    for c in ck:
        with gzip.open(c, 'rb') as f:
            st = torch.load(f, weights_only=False)
        if st['avg_trunk_sha'] != sha0:
            raise ValueError('average trunk changed: ' + str(c))
        L.avg.policy.load_state_dict(st['avg_head'])
        own.append(audit_half_nashconv(L.average('own')))
        learned.append(audit_half_nashconv(L.average('learned')))
    tr = [r for r in d['trace'] if r['round'] > 1][-window:]
    t_own = [r['deployed_average_own'] for r in tr]
    t_l = [r['deployed_average_learned'] for r in tr]
    return dict(audit_own_max=max(own), audit_learned_max=max(learned), trace_own_max=max(t_own),
                own_max_abs_diff=float(np.max(np.abs(np.array(own) - t_own))),
                learned_max_abs_diff=float(np.max(np.abs(np.array(learned) - t_l))), checkpoints=len(ck))


def plot(runs, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = sorted({(d['cfg']['arm'], d['cfg']['seed']) for _, d in runs.values()})
    fig, axes = plt.subplots(len(groups), 1, figsize=(8, 2.6 * len(groups)), squeeze=False)
    for ax, (arm, seed) in zip(axes[:, 0], groups):
        for lab, (_, d) in sorted(runs.items()):
            if (d['cfg']['arm'], d['cfg']['seed']) != (arm, seed):
                continue
            tr = [r for r in d['trace'] if r['round'] > 1]
            ax.loglog([r['games'] for r in tr], [max(r['reference_average'], 1e-6) for r in tr],
                      label=design_of(d['cfg']) + ('' if d['cfg'].get('optimism', 'optimistic') == 'optimistic' else ' plain'), lw=1)
        ax.axhline(1e-3, color='k', ls=':', lw=.8)
        ax.set_title(f'{arm} seed {seed}: reference average', fontsize=9)
        ax.set_xlabel('cumulative sampled games'); ax.set_ylabel('half-NashConv')
        ax.legend(fontsize=6, ncol=3)
    fig.tight_layout(); fig.savefig(out, dpi=110)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--audit', action='store_true')
    a = p.parse_args()
    runs = load_runs(a.root)
    rows = []
    for lab, (path, d) in sorted(runs.items()):
        cfg = d['cfg']
        gt = d['gates']
        row = dict(label=lab, arm=cfg['arm'], seed=cfg['seed'], design=design_of(cfg),
                   optimism=cfg.get('optimism', 'optimistic'), train_seconds=d['train_seconds'], games=d['games'])
        for f in FIELDS:
            if f in gt:
                row[f + '_max'] = gt[f]['final_window_max']
                row[f + '_first'] = gt[f]['first_sustained_games']
        row['estimators'] = estimator_summary(path, cfg)
        row['temporal'] = temporal(path)
        last = d['trace'][-1]
        row.update({k: last.get(k) for k in ('projection_rmse', 'projection_max', 'avg_projection_max', 'ess_fraction',
                                             'iw_p99', 'iw_max', 'forward', 'backward', 'optimizer_updates')})
        if a.audit:
            row['audit'] = audit(path, d)
        rows.append(row)
    # matched wall time within (arm, seed)
    for r in rows:
        peers = [x for x in rows if x['arm'] == r['arm'] and x['seed'] == r['seed']]
        tmin = min(x['train_seconds'] for x in peers)
        r['at_matched_wall'] = matched_wall(runs[r['label']][1], tmin)
        r['matched_wall_seconds'] = tmin
    (a.root / 'summary.json').write_text(json.dumps(rows, indent=1, default=float))
    lines = ['| arm | seed | design | opt | ref max | own max | learned max | ref first sustained | own first sustained | grad var / os-iid | train s |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        dsg = r['design']
        key = None
        if dsg != 'fullwidth':
            ch, bl = dsg.split('/')
            key = f'os_{ch}' if bl == 'none' else (f'vr_{ch}' if f'vr_{ch}' in r['estimators'] else f'vr0_{ch}')
        ratio = r['estimators'].get(key, {}).get('ratio_median') if key else None
        own = r.get('deployed_average_own_max', r.get('deployed_average_max'))
        ownf = r.get('deployed_average_own_first', r.get('deployed_average_first'))
        fmt = lambda x: '—' if x is None else (f'{x:.2e}' if isinstance(x, float) else f'{x:,}')
        lines.append(f"| {r['arm']} | {r['seed']} | {dsg} | {r['optimism'][:4]} | {fmt(r.get('reference_average_max'))} | "
                     f"{fmt(own)} | {fmt(r.get('deployed_average_learned_max'))} | {fmt(r.get('reference_average_first'))} | "
                     f"{fmt(ownf)} | {'—' if ratio is None else f'{ratio:.2f}'} | {r['train_seconds']:.0f} |")
    (a.root / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    try:
        plot(runs, a.root / 'convergence.png')
    except Exception as e:                                          # plotting is optional
        print('plot skipped:', e)


if __name__ == '__main__':
    main()
