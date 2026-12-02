# SPDX-License-Identifier: BSL-1.0
"""S7 tables: search-context dataset (S7a), retraining (S7b), repeated S6 (S7c), recursive correction (S7d),
warm starts (S7e), typed best-response values (S7f).

Usage: python training/report_native_search_s7.py results/native-search
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from report_native_search import size, table

KINDS = ('equilibrium', 'search', 'rare-tiny', 'rare-zero', 'forced', 'perturbed', 'dirichlet')
SPLITS = ('train', 'heldout', 'test', 'benchmark')


def dataset_summary(root):
    rows = []
    for path in sorted((root/'s7'/'s7a').glob('*.npz')):
        meta = json.loads(path.with_suffix('.json').read_text())
        with np.load(path) as d:
            for sp in range(len(SPLITS)):
                for kd in range(len(KINDS)):
                    m = (d['split'] == sp) & (d['kind'] == kd)
                    if not m.any():
                        continue
                    g = d['target_gap'][m]
                    g = g[np.isfinite(g)]
                    rej = d['rejected'][m]
                    rows.append(dict(game=meta['game'], cut=meta['cut'], split=SPLITS[sp], kind=KINDS[kd], n=int(m.sum()),
                                     rejected=int((rej == 1).sum()), checked=int((rej >= 0).sum()),
                                     gap_max=float(g.max()) if len(g) else None,
                                     gap_q50=float(np.median(g)) if len(g) else None,
                                     unreached=int(np.sum(~np.isfinite(d['target_gap'][m]))),
                                     iterations_max=int(d['target_iterations'][m].max()),
                                     obs24=int(np.isin(d['observation'][m], (2, 4)).sum()) if meta['game'] == 'ld6' else 0,
                                     file_bytes=path.stat().st_size, seconds=meta['seconds']))
    return rows


def s7a(root):
    rows = dataset_summary(root)
    if not rows:
        return []
    body = [[r['game'], r['cut'], r['split'], r['kind'], r['n'], f"{r['rejected']}/{r['checked']}" if r['checked'] else '-',
             '-' if r['gap_q50'] is None else f"{r['gap_q50']:.1e} / {r['gap_max']:.1e}", r['unreached'], r['iterations_max'],
             r['obs24'] or '-'] for r in rows]
    files = {}
    for r in rows:
        files[(r['game'], r['cut'])] = (r['file_bytes'], r['seconds'])
    return ['## S7a: search-context dataset', '',
            table(['Game', 'Cut', 'Split', 'Kind', 'Contexts', 'Rejected / checked (S6 network)',
                   'Target residual gap q50 / max', 'Unreached (gap undefined)', 'Max target iterations', 'LD6 obs 2/4'], body),
            '', table(['Game, cut', 'File', 'Generation seconds'],
                      [[f'{g} {c}', size(b), f'{s:.0f}'] for (g, c), (b, s) in files.items()]), '']


def eval_rows(directory):
    out = []
    for path in sorted(directory.glob('eval-*.json')):
        r = json.loads(path.read_text())
        c = r['contexts']
        def acc(g):
            x = c.get(g)
            return '-' if x is None else f"{x['acceptance']:.3f} / {x['work_weighted_acceptance']:.3f}"
        def gap(g):
            x = c.get(g)
            return '-' if x is None or x['gap_q50'] is None else f"{x['gap_q50']:.3g}"
        def verr(g, t):
            x = c.get(g)
            if x is None:
                return '-'
            v = x['value_error']
            return ' / '.join('-' if v[f'{t}_{k}']['mean'] is None else f"{v[f'{t}_{k}']['mean']:.3g}" for k in ('regular', 'tiny', 'zero'))
        p = r['play']
        row = [r['game'], r['seed'], r['arm'], f"{p['snapshot']*1e3:.3g} / {p['own']*1e3:.3g} / {p['learned']*1e3:.3g}",
               acc('train/all'), acc('heldout/all'), acc('heldout/search'), acc('test/all'), acc('benchmark/all'),
               gap('heldout/all'), verr('heldout/all', 'onpolicy'), verr('heldout/all', 'br')]
        if r['game'] == 'ld6':
            row += [acc('heldout/obs2'), acc('heldout/obs4')]
        else:
            row += ['-', '-']
        out.append(row)
    return out


def s7b(root, sub='s7b', title='## S7b: controlled retraining (held-out evaluation)'):
    rows = eval_rows(root/'s7'/sub)
    if not rows:
        return []
    return [title, '',
            table(['Game', 'Seed', 'Arm', 'Equilibrium play (milli): teacher / own / learned', 'Acceptance / work-weighted: train',
                   'held-out', 'held-out search', 'test', 'benchmark (S6 contexts)', 'Held-out gap q50',
                   'Value error on-policy (regular / tiny / zero)', 'Value error BR (regular / tiny / zero)',
                   'LD6 held-out obs 2', 'LD6 held-out obs 4'], rows), '']


def s7e(root):
    rows = []
    for path in sorted((root/'s7'/'s7e').glob('warm-*.json')):
        r = json.loads(path.read_text())
        for source, out in r['summary'].items():
            ig = out['initial_gap']
            rows.append([r['game'], r['seed'], r['arm'], source, out['n'], f"{ig['q10']:.3g} / {ig['q50']:.3g} / {ig['q90']:.3g}"]
                        + [f"{out[v]['work_vs_cold']:.2f} ({out[v]['accepted']:.2f}{'' if not out[v]['exhausted'] else ', ' + str(out[v]['exhausted']) + ' exh.'})"
                           for v in ('cold', 'policy', 'compat-1', 'compat-4', 'compat-16')])
    if not rows:
        return []
    search = []
    for path in sorted((root/'s7'/'s7c').glob('*-warm.json')):
        r = json.loads(path.read_text())
        ref = root/'s6'/'s6b'/f"{r['game']}-{r['horizon']}-ck0.json"
        s6 = {x['mode']: x for x in json.loads(ref.read_text())['runs']}
        check = root/'s7'/'s7c'/f"{r['game']}-{r['horizon']}-{r['seed']}-{r['arm']}.json"
        modes = {x['mode']: x for x in r['runs']}
        if check.exists():
            modes.update({x['mode']: x for x in json.loads(check.read_text())['runs'] if x['mode'] == 'check'})
        w_cold = s6['cold']['total_histories']
        for m in ('check', 'init', 'compat4', 'compat16'):
            if m not in modes:
                continue
            x = modes[m]
            o = x['outcomes']
            search.append([r['game'], r['horizon'], r['seed'], r['arm'], m, f"{x['total_histories']/w_cold:.3f}",
                           f"{x['work']['neural_accepted']}/{x['work']['neural_candidates']}", o['early_accepted'],
                           o['max_satisfied'], o['max_exhausted'], f"{x['exploit']*1e3:.4g}"])
    out = ['## S7e: warm starts of the corrective solve (work to acceptance relative to cold; accepted share)', '',
           table(['Game', 'Seed', 'Network', 'Initial policy', 'Contexts', 'Initial gap q10 / q50 / q90', 'Cold', 'Policy only (S6)',
                  'Compatible, k = 1', 'k = 4', 'k = 16'], rows), '']
    if search:
        out += ['In search (S6b configurations; histories relative to S6 cold):', '',
                table(['Game', 'Cut', 'Seed', 'Network', 'Mode', 'Histories ÷ cold', 'Neural accepted / candidates',
                       'Early accepted', 'Max, gap ≤ τ', 'Max, exhausted', 'Deployed (milli)'], search), '']
    return out


def s7d(root):
    rows = []
    for path in sorted((root/'s7'/'s7d').glob('window-*.json')):
        r = json.loads(path.read_text())
        groups = {}
        for c in r['cases']:
            for j, w in enumerate(c['windows']):
                if 'failed' in w:
                    continue
                groups.setdefault((c['cut'], c['observation'] if r['game'] == 'ld6' else 'all', j), []).append((c, w))
        for (cut, o, j), cw in sorted(groups.items(), key=str):
            cs = [c for c, _ in cw]
            ws = [w for _, w in cw]
            acc = np.mean([w['accepted'] for w in ws])
            exact_acc = np.mean([c['exact']['accepted'] for c in cs])
            wh = np.sum([w['histories'] for w in ws])
            eh = np.sum([c['exact']['histories'] for c in cs])
            alloc_w = np.max([sum(w['allocated'][k] for k in ('window_strategic', 'window_scratch')) for w in ws])
            alloc_e = np.max([c['exact']['allocated']['strategic'] + c['exact']['allocated']['policy'] for c in cs])
            rows.append([r['game'], r['arm'], cut, o, f"inner #{j + 1} ({ws[0]['inner']})", len(ws), f"{exact_acc:.2f}", f"{acc:.2f}",
                         f"{np.median([w['gap'] for w in ws]):.3g}", f"{wh/eh:.2f}",
                         size(alloc_e), size(alloc_w),
                         size(np.max([w['allocated']['reconstruction_buffer'] + w['allocated']['composed_policy'] for w in ws])),
                         size(np.max([w['allocated']['check_accumulators'] for w in ws])),
                         size(np.max([w['allocated']['inference_workspace'] for w in ws])), size(r['network_bytes'])])
    if not rows:
        return []
    return ['## S7d: depth-limited (window) correction against the exact full-subtree correction', '',
            table(['Game', 'Network', 'Cut', 'Boundary obs', 'Inner horizon', 'Cases', 'Exact accepted',
                   'Window accepted (exact check)', 'Window gap q50', 'Window ÷ exact histories',
                   'Exact: tables + policy + q + weights', 'Window: tables + scratch',
                   'Reconstruction + composed policy', 'Exact check accumulators', 'Inference workspace', 'Network'], rows), '']


def s7c(root):
    rows, deploy = [], []
    for path in sorted((root/'s7'/'s7c').glob('*.json')):
        if path.stem.endswith('-warm'):
            continue
        r = json.loads(path.read_text())
        ref = root/'s6'/'s6b'/f"{r['game']}-{r['horizon']}-ck0.json"
        if not ref.exists():
            continue
        s6 = {x['mode']: x for x in json.loads(ref.read_text())['runs']}
        w_all, w_cold, w_st = (s6[m]['total_histories'] for m in ('always', 'cold', 'stored'))
        for x in r['runs']:
            o = x['outcomes']
            rec = (w_cold - x['total_histories'])/(w_cold - w_st) if w_cold != w_st else float('nan')
            n = x.get('neural', {})
            late = n.get('by_round', [{}])[-1] if n else {}
            rows.append([r['game'], r['horizon'], r['seed'], r['arm'], x['mode'], f"{x['exploit']*1e3:.4g}",
                         f"{x['total_histories']/w_all:.3f}", f"{x['total_histories']/w_cold:.2f}", f"{rec:+.2f}",
                         f"{x['work']['neural_accepted']}/{x['work']['neural_candidates']}",
                         '-' if late.get('accepted') is None else f"{late['accepted']:.2f}",
                         o['max_satisfied'], o['max_exhausted'] if not x['exhausted_residual'] else f"{o['max_exhausted']} ({x['exhausted_residual']['max']:.3f})",
                         x['work']['neural_values_used'], f"{x['seconds']:.1f}"])
        for d in r.get('deployments', []):
            w = d['witnesses']
            deploy.append([r['game'], r['horizon'], r['seed'], r['arm'], d['mode']]
                          + [f"{w[k]['exploit']*1e3:.4g}" for k in ('oracle', 'gadget-run', 'neural', 'neural+LP')]
                          + [f"{d['certificate']*1e3:.4g}", f"{d['neural_kept']}/{d['neural_corrected']}",
                             f"{w['neural']['excess']:.1e} / {w['neural+LP']['excess']:.1e}"])
    if not rows:
        return []
    out = ['## S7c: S6b benchmarks with the S7 networks (fixed rule, tau = 1e-2; S6 stored/cold/always references)', '',
           table(['Game', 'Cut', 'Seed', 'Network', 'Mode', 'Deployed (milli)', '÷ always', '÷ cold', 'Reuse advantage recovered',
                  'Neural accepted / candidates', 'Acceptance, last half', 'Max, gap ≤ τ', 'Max, exhausted (max residual)',
                  'Value-head values used', 'Seconds'], rows), '']
    if deploy:
        out += [table(['Game', 'Cut', 'Seed', 'Network', 'Mode', 'Oracle', 'Gadget, running', 'Neural', 'Neural + LP',
                       'Running certificate', 'Neural kept / corrected', 'Per-type excess: neural / neural+LP'], deploy), '']
    return out


def s7f(root):
    rows = []
    for path in sorted((root/'s7'/'s7b').glob('eval-*.json')):
        r = json.loads(path.read_text())
        if r['arm'] not in ('original', 'eq', 'mixed', 'mixed-br'):
            continue
        for split in ('heldout/all', 'test/all'):
            v = r['contexts'].get(split, {}).get('value_error')
            if not v or 'violation_regular' not in v:
                continue
            def f(k):
                x = v[k]
                return '-' if x['mean'] is None else f"{x['mean']:.3g} / {x['max']:.3g}"
            def viol(c):
                x = v[f'violation_{c}']
                return '-' if x['rate'] is None else f"{x['rate']:.2f} / {x['max']:.3g} ({x['n']})"
            rows.append([r['game'], r['seed'], r['arm'], split, f('onpolicy_regular'), f('br_regular'), f('br_tiny'), f('br_zero'),
                         viol('regular'), viol('tiny'), viol('zero')])
    if not rows:
        return []
    return ['## S7f: value head against on-policy and typed best-response targets (native units)', '',
            table(['Game', 'Seed', 'Network (value targets)', 'Contexts', 'Error vs on-policy, regular: mean / max',
                   'Error vs BR, regular', 'Error vs BR, tiny own range', 'Error vs BR, zero own range',
                   'Below exact BR (upper-bound violation) regular: rate / max shortfall (n)', 'tiny', 'zero'], rows), '']


def report(root):
    root = Path(root)
    lines = ['# S7 results', '']
    lines += s7a(root)
    lines += s7b(root)
    lines += s7b(root, 's7b/recipe-v1', '## S7b (negative): first recipe (one batch per fit, lr 1e-4 to 7.7e-5)')
    lines += s7c(root)
    lines += s7d(root)
    lines += s7f(root)
    lines += s7e(root)
    for extra in ('s7b.md', 's7c.md', 's7d.md', 's7e.md', 's7f.md'):
        p = root/'s7'/extra
        if p.exists():
            lines += [p.read_text()]
    (root/'s7'/'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', default='results/native-search')
    report(parser.parse_args().root)


if __name__ == '__main__':
    main()
