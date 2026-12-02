# SPDX-License-Identifier: BSL-1.0
"""S6 tables: frozen-network parity (S6a), neural reconstruction (S6b), compact deployment (S6c), scaling (S6d).

Usage: python training/report_native_search_s6.py results/native-search
"""

from argparse import ArgumentParser
import json
from pathlib import Path

from report_native_search import fmt, size, table


def short(path):
    parts = path.split('/')
    return f"{parts[-3]}/{parts[-2]}"


def s6a(root):
    p = root / 's6' / 's6a' / 'parity.json'
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    body = []
    for r in rows:
        v = r['value_error']
        c, t = r['candidate_gap'], r['teacher_gap']

        def cls(k):
            x = v[k]
            return '-' if not x['n'] else f"{x['n']}: {x['mean']:.1e} / {x['max']:.1e}"
        body.append([r['game'], short(r['checkpoint']), r['phase'], f"{r['parameters']:,}", size(r['parameter_bytes']),
                     f"{max(r['forward_parity'].values()):.1e}", f"{r['unit_parity']['cut']}: {r['unit_parity']['max_abs']:.1e}",
                     cls('regular'), cls('tiny'), cls('zero'),
                     f"{c['below_tau']}/{c['reached']}: {c['gap_median']:.1e} / {c['gap_max']:.1e}",
                     f"{t['gap_median']:.1e} / {t['gap_max']:.1e}",
                     f"{r['inference']['seconds_per_forward_all']*1e3:.2f} ms ({r['public_states']} states)"])
    return ['## S6a: frozen-network parity', '',
            table(['Game', 'Checkpoint', 'Phase', 'Parameters', 'Bytes (float64)', 'Search vs training forward, max |Δ|',
                   'Native typed values vs procedural targets × scale, max |Δ|',
                   'Value error, regular types: n: mean / max', 'tiny own range', 'zero own range',
                   'Reconstructed continuation at teacher ranges: ≤ τ / reached: gap median / max',
                   'Snapshot continuation gap median / max', 'Forward, all public states'], body), '']


def s6b(root):
    d = root / 's6' / 's6b'
    files = sorted(d.glob('*.json')) if d.exists() else []
    if not files:
        return []
    body, neural = [], []
    for f in files:
        data = json.loads(f.read_text())
        runs = {r['mode']: r for r in data['runs']}
        w_all, w_cold, w_st = (runs[m]['total_histories'] for m in ('always', 'cold', 'stored'))
        tag = f"{data['game']} {data['horizon']} ({short(data['checkpoint'])})"
        for m, r in runs.items():
            o = r['outcomes']
            rec = '-' if m in ('always', 'stored', 'cold', 'cold-cache') or w_cold == w_st else f"{(w_cold - r['total_histories'])/(w_cold - w_st):+.2f}"
            ex = r['exhausted_residual']
            body.append([tag, m, fmt(r['exploit']*1e3), f"{r['total_histories']:.3g}", f"{r['total_histories']/w_all:.3f}",
                         f"{r['total_histories']/w_cold:.2f}", rec, o['neural_accepted'], o['reuse_accepted'],
                         o['early_accepted'], o['max_satisfied'],
                         f"{o['max_exhausted']}" + ('' if ex is None else f" ({ex['q50']:.3f} / {ex['max']:.3f})"),
                         f"{o['max_untested']} / {o['unreached']} / {o['cache']}", f"{r['seconds']:.1f}"])
            if 'neural' in r:
                n = r['neural']
                late = n['by_round'][-1]
                neural.append([tag, m, f"{r['work']['neural_candidates']}", f"{r['work']['neural_accepted']}",
                               f"{r['work']['neural_value_rejections']}", f"{late['accepted']:.2f}",
                               '-' if late['gap'] is None else ' / '.join(f'{x:.2g}' for x in late['gap']),
                               '-' if late['discrepancy'] is None else ' / '.join(f'{x:.2g}' for x in late['discrepancy']),
                               n['provider_calls'], n['forwards'], n['states_evaluated'],
                               f"{n['provider_seconds']:.1f} / {n['network_seconds']:.1f}", size(r['neural_peak_bytes'])])
    return ['## S6b: neural continuation reconstruction (fixed rule, τ = 1e-2)', '',
            table(['Run', 'Mode', 'Deployed (oracle) milli-units', 'Histories', '÷ always', '÷ cold',
                   'Reuse advantage recovered', 'Neural accepted', 'Reuse accepted', 'Early accepted', 'Max, gap ≤ τ',
                   'Max, exhausted (residual q50 / max)', 'Untested / unreached / cache', 'Seconds'], body), '',
            table(['Run', 'Mode', 'Candidates', 'Accepted', 'Value rejections', 'Acceptance, last half',
                   'Candidate gap q10 / q50 / q90, last half', 'Value discrepancy q10 / q50 / q90, last half',
                   'Provider calls', 'Forwards', 'States evaluated', 'Provider / network seconds',
                   'Peak reconstruction buffer'], neural), '']


def s6c(root):
    p = root / 's6' / 's6c' / 'deployment.json'
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    names = ('oracle', 'gadget-exact', 'gadget-run', 'neural', 'neural+LP')
    body, deter, err = [], [], []
    for r in rows:
        tag = f"{r['game']} {r['horizon']} ({short(r['checkpoint'])})"
        for d in r['deployments']:
            w = d['witnesses']
            body.append([tag, d['mode']] + [fmt(w[n]['exploit']*1e3) for n in names]
                        + [fmt(d['certificate']*1e3), f"{d['neural_kept']} / {d['neural_corrected']}",
                           ' / '.join(f"{w[n]['excess']:.0e}" for n in names[1:]),
                           f"{d['zero_mass']} / {d['tiny_mass']} / {d['pairs']}", size(d['commitment_bytes'])])
            for n in ('oracle', 'gadget-run', 'neural', 'neural+LP'):
                g = w[n]['diagnostics']
                if g:
                    deter.append([tag, d['mode'], n] + [f"{g[o]['margin_brcont']:+.3f} / {g[o]['forced_margin_brcont']:+.3f}"
                                                        for o in sorted(g, key=int)])
            v = d['value_error']
            err.append([tag, d['mode']] + ['-' if not v[c]['n'] else f"{v[c]['n']}: {v[c]['mean']:.3f} / {v[c]['max']:.3f}"
                                           for c in ('regular', 'tiny', 'zero')])
    return ['## S6c: compact deployment (deployed prefix fixed; milli-units)', '',
            table(['Run', 'Search mode', 'Oracle (diagnostic)', 'Gadget, exact CFVs', 'Gadget, running bound',
                   'Neural at deployed ranges', 'Neural + LP correction', 'Running certificate',
                   'Neural kept / corrected (state, seat)', 'Per-type excess: exact / run / neural / neural+LP',
                   'Zero / tiny mass / pairs', 'Commitment bytes'], body), '',
            table(['Run', 'Search mode', 'Deployment', 'obs 50 (LD6: 2): margin BR-cont / forced', 'obs 53'], deter), '',
            table(['Run', 'Search mode', 'Value head vs exact typed BR, regular: n: mean / max', 'tiny own range',
                   'zero own range'], err), '']


def s6d(root):
    p = root / 's6' / 's6d' / 'scaling.json'
    if not p.exists():
        return []
    rows = json.loads(p.read_text())
    perf, mem = [], []
    for r in rows:
        tag = f"{r['game']} {r['horizon']} ({short(r['checkpoint'])})"
        f = r['full_depth']
        perf.append([tag, 'full depth', fmt(f['exploit']*1e3), f"{f['histories']:.3g}", f"{f['seconds']:.2f}", '-', '-', '-', '-',
                     size(f['strategic'])])
        for m, v in r['modes'].items():
            pin = (r['pinned'] or {}).get(m)
            perf.append([tag, m, fmt(v['exploit']*1e3), f"{v['histories']:.3g}", f"{v['seconds']:.1f}",
                         f"{v['provider_seconds']:.1f}", f"{v['neural_calls']} / {v['neural_batch_max']} / {v['forwards']}",
                         '-' if v['corrective_frequency'] is None else f"{v['corrective_frequency']:.2f}",
                         '-' if pin is None else f"{pin['pinned_loss']*1e3:.3g}",
                         size(v['persistent_required']) + (f" + net {size(v['network_bytes'])}" if v['network_bytes'] else '')])
        mem.append([tag, f"{r['N']} / {r['P']} / {r['B']} / {r['max_state_rows']}", f"{r['states']} / {r['types']}",
                    size(f['strategic']), size(r['modes']['stored']['persistent_required']),
                    size(r['modes']['check']['persistent_required']), size(r['network_bytes']),
                    size(r['modes']['check']['persistent_implemented']), size(r['modes']['check']['transient_one_solver']),
                    f"{size(r['modes']['check']['reconstruction_buffer_batch'])} / {size(r['modes']['check']['reconstruction_buffer_one_state'])}",
                    f"{size(r['modes']['check']['inference_workspace'])} ({r['widest_forward']} states)"])
    return ['## S6d: scaling and performance', '',
            table(['Run', 'Mode', 'Exploitability (milli-units)', 'Histories', 'Seconds', 'Provider seconds',
                   'Neural calls / max batch / forwards', 'Corrective re-search frequency', 'Pinned-root certified loss (milli)',
                   'Persistent bytes required'], perf), '',
            table(['Run', 'N / P / B / max_b rows', 'States / types', 'Full depth strategic', 'Stored: 4Pw + Bw',
                   'Neural: 4Pw + 8(T + 2S)', 'Network (float64)', 'As implemented (all solvers)', 'Transient: one solver 5 max_b w',
                   'Reconstruction buffer: batch / one state', 'Inference workspace (widest forward)'], mem), '']


def report(root):
    root = Path(root)
    lines = ['# S6 results', '']
    lines += s6a(root)
    lines += s6b(root)
    lines += s6c(root)
    lines += s6d(root)
    for extra in ('s6b.md', 's6c.md', 's6d.md'):
        p = root / 's6' / extra
        if p.exists():
            lines += [p.read_text()]
    (root / 's6' / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', default='results/native-search')
    args = parser.parse_args()
    report(args.root)


if __name__ == '__main__':
    main()
