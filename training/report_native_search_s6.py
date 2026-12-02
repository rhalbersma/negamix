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


def report(root):
    root = Path(root)
    lines = ['# S6 results', '']
    lines += s6a(root)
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
