# SPDX-License-Identifier: BSL-1.0
"""Fitting-lag isolation of the trembled phase-D checkpoints: D1 (continue), D2 (frozen teacher), D3 (256 Adam
steps per fit), compared at matched strategic rounds and at matched neural fitting work (playing-network Adam
steps). Every comparison point reports the three belief contexts at that fit and their worst value over the 32
fits ending there, plus the exact references (snapshot target, realization average, current iterate)."""

from argparse import ArgumentParser
import json
from pathlib import Path

CONTEXTS = (('teacher_conditioned', 'deployed_snapshot'), ('autonomous_own', 'deployed_own'),
            ('autonomous_learned', 'deployed_learned'))


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for r in rows:
        r.setdefault('fit', r['rounds']//17)
    return rows


def point(rows, key, value):
    hits = [i for i, r in enumerate(rows) if r[key] == value]
    if not hits:
        return None
    i = hits[-1]
    window = [r for r in rows[:i + 1] if r['fit'] > rows[i]['fit'] - 32]
    r = rows[i]
    out = dict(fit=r['fit'], rounds=r['rounds'], adam_steps=r['adam_steps'], window_fits=len(window))
    for label, key_ in CONTEXTS:
        out[label] = r[key_]
        out[label + '_worst32'] = max(w[key_] for w in window)
    for k in ('teacher_average', 'exact_average', 'exact_current', 'belief_tv_max_teacher',
              'belief_tv_weighted_own', 'value_mae_teacher', 'cfv_mae_teacher', 'policy_tv_max_own',
              'policy_tv_max_learned'):
        if k in r:
            out[k] = r[k]
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for seed in (0, 42):
        runs = {name: load(args.root/f'{name}-t1e-4/leduc-{seed}/trace.jsonl') for name in ('D1', 'D2', 'D3')}
        fork = next(r for r in runs['D1'] if r['fit'] == 256)
        w0 = fork['adam_steps']
        cmp = dict(fork=point(runs['D1'], 'fit', 256))
        for extra in (128, 256):                       # matched strategic rounds (D2 has none: frozen)
            rounds = fork['rounds'] + 17*extra
            cmp[f'rounds_{rounds}'] = {n: point(runs[n], 'rounds', rounds) for n in ('D1', 'D3')}
        for extra_work in (128*128, 256*128):          # matched playing-network Adam steps
            work = w0 + extra_work
            cmp[f'adam_steps_{work}'] = {n: point(runs[n], 'adam_steps', work) for n in ('D1', 'D2', 'D3')}
        cmp['final'] = {n: point(runs[n], 'fit', runs[n][-1]['fit']) for n in ('D1', 'D2', 'D3')}
        report[f'leduc-{seed}'] = cmp
    args.output.write_text(json.dumps(report, indent=1))
    for seed, cmp in report.items():
        print(seed)
        for name, entry in cmp.items():
            items = {'': entry} if name == 'fork' else entry
            for run, p in items.items():
                if p is None:
                    continue
                print('  %-18s %-3s fit %3d r%5d adam %6d | TC %.3f (%.3f) own %.3f (%.3f) L %.3f (%.3f) mBB | '
                      'snap %.3f avg %.3f cur %.3f' % (
                          name, run, p['fit'], p['rounds'], p['adam_steps'],
                          *(1e3*p[k] for c, _ in CONTEXTS for k in (c, c + '_worst32')),
                          1e3*p['teacher_average'], 1e3*p.get('exact_average', float('nan')),
                          1e3*p.get('exact_current', float('nan'))))


if __name__ == '__main__':
    main()
