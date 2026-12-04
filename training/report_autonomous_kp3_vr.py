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


def projection_diag(path):
    """Causal diagnostics from the per-round logs (runs launched after the logging change): signed projection
    residual r_t = realised - intended centered logit change (action-1 coordinate, 12 infosets), its mean (bias),
    sd, lag-1 autocorrelation; the residual and the sampling noise projected on the KP3 equilibrium constraint
    c = beta_K - 3 alpha_J (P0 opening bet probabilities with K and J), to first order dc = sum_I dp/dy * dy."""
    f = Path(str(path).replace('.json', '.signals.npz'))
    if not f.exists():
        return {}
    z = np.load(f)
    if 'realised' not in z.files:
        return {}
    i, r, sg = z['intended'][..., 1].astype(float), z['realised'][..., 1].astype(float), z['sigma'].astype(float)
    g, m = z['g'][..., 1].astype(float), z['mean'][..., 1].astype(float)
    res = (r - i).reshape(len(r), 12)
    h = len(res) // 2
    rr = res[h:]
    sd = rr.std(0)
    ok = sd > 1e-15
    lag = np.full(12, np.nan)
    lag[ok] = [np.corrcoef(rr[1:, k], rr[:-1, k])[0, 1] for k in np.flatnonzero(ok)]
    # first-order constraint sensitivity: d p_bet / d (centered logit of bet) = 2 p (1 - p)
    pK, pJ = sg[:, 0, 2, 1], sg[:, 0, 0, 1]
    wK, wJ = 2 * pK * (1 - pK), 2 * pJ * (1 - pJ)
    dc_res = wK * (r - i)[:, 0, 2] - 3 * wJ * (r - i)[:, 0, 0]
    dc_noise = wK * (g - m)[:, 0, 2] - 3 * wJ * (g - m)[:, 0, 0]      # eta = 1: sampled minus exact signal
    dc_int = wK * i[:, 0, 2] - 3 * wJ * i[:, 0, 0]
    c = pK - 3 * pJ
    cum = np.cumsum(dc_res[h:])
    return dict(residual_bias_abs_max=float(np.abs(rr.mean(0)).max()), residual_sd_median=float(np.median(sd[ok])) if ok.any() else 0.,
                residual_bias_over_sd_max=float(np.max(np.abs(rr.mean(0)[ok]) / sd[ok])) if ok.any() else 0.,
                residual_lag1_median=float(np.nanmedian(lag)) if ok.any() else 0.,
                residual_lag1_max=float(np.nanmax(lag)) if ok.any() else 0.,
                constraint_residual_mean=float(dc_res[h:].mean()), constraint_residual_sd=float(dc_res[h:].std()),
                constraint_residual_lag1=float(np.corrcoef(dc_res[h + 1:], dc_res[h:-1])[0, 1]) if dc_res[h:].std() > 0 else 0.,
                constraint_residual_cumsum_end=float(cum[-1]),
                constraint_noise_sd=float(dc_noise[h:].std()), constraint_intended_sd=float(dc_int[h:].std()),
                constraint_c_final=float(c[-1]), constraint_c_secondhalf_mean=float(c[h:].mean()),
                constraint_c_secondhalf_sd=float(c[h:].std()),
                realised_over_intended=float((r[h:] * i[h:]).sum() / max((i[h:] ** 2).sum(), 1e-300)))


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
        row['projection'] = projection_diag(path)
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
