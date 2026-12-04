# SPDX-License-Identifier: BSL-1.0
"""Tabulate the paired LP13 mechanism screen (worst applicable context and both strategic contexts, mBB)."""
import argparse
import json
from pathlib import Path


def arms(path):
    out, current = {}, None
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if 'start' in r:
            current = out.setdefault((r['arm'], r['seed']), dict(header=r, rows=[]))
        else:
            current['rows'].append(r)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', type=Path, nargs='+')
    parser.add_argument('--markdown', action='store_true')
    args = parser.parse_args()
    table = {}
    for path in args.paths:
        table.update(arms(path))
    names = []
    for arm, _ in table:
        if arm not in names:
            names.append(arm)
    base = {s: table[('base', s)]['rows'][-1]['autonomous_own'] for s in (0, 42) if ('base', s) in table}
    if args.markdown:
        print('| Arm | own end s0 / s42 | teacher-cond. end s0 / s42 | own after 4 fits s0 / s42 | end / base end s0 / s42 |')
        print('|---|---:|---:|---:|---:|')
    for arm in names:
        cells = []
        for key in ('autonomous_own', 'teacher_conditioned'):
            cells.append(' / '.join(f"{1e3*table[(arm, s)]['rows'][-1][key]:.3f}" if (arm, s) in table else '-'
                                    for s in (0, 42)))
        cells.append(' / '.join(f"{1e3*table[(arm, s)]['rows'][3]['autonomous_own']:.3f}" if (arm, s) in table else '-'
                                for s in (0, 42)))
        cells.append(' / '.join(f"{table[(arm, s)]['rows'][-1]['autonomous_own']/base[s]:.3f}"
                                if (arm, s) in table and s in base else '-' for s in (0, 42)))
        last = [table[(arm, s)]['rows'][-1] for s in (0, 42) if (arm, s) in table]
        if args.markdown:
            print(f"| {arm} | " + ' | '.join(cells) + ' |')
        else:
            print(f"{arm:<18}", *cells, [(r['fit'], r['adam'], r['teacher_rounds']) for r in last], sep='  ')


if __name__ == '__main__':
    main()
