# SPDX-License-Identifier: BSL-1.0
"""Generate endpoint comparisons from the archived aligned objective traces."""

import argparse
import json
from pathlib import Path

GAMES = dict(pennies='MP', rps='RPS', perturbed='RPS*', kuhn='KP3', kuhn13='KP13',
             leduc='Leduc', ld6='LD6')
ARMS = ('BPV', 'PV', 'PV20', 'PV100')


def read(path):
    if path.exists():
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return []


def pair(rows, measure):
    by_seed = {r['seed']: measure(r) for r in rows}
    return ' / '.join(f'{by_seed[s]:.4g}' if s in by_seed else '—' for s in (0, 42))


def baselines(root, reduction):
    when = {}
    for g in GAMES:
        rows = read(root/reduction/f'{g}.jsonl')
        if rows:
            when[g] = rows[0]
    return when


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    p = parser.parse_args().results
    print('# Aligned Phase A endpoints\n')
    print('Each pair is seed 0 / 42. Direct and corrected scores are in milli-game units '
          'or mBB/hand as defined in the protocol. Value RMSE follows native target normalization.\n')
    for reduction in ('mean', 'public_sum'):
        print(f'## {reduction}\n')
        directory = p/'eval'
        diags = read(directory/f'diagnostics-{reduction}.jsonl')+read(directory/f'ld6-diagnostics-{reduction}.jsonl')
        search = read(directory/f'search-{reduction}.jsonl')+read(directory/f'ld6-search-{reduction}.jsonl')
        base = baselines(p, reduction)
        print('| Game | Policy multiplier | Arm | Teacher-conditioned | Own strategy | Value RMSE | Exact search, 64 | Learned search, 64 |')
        print('| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |')
        for game,label in GAMES.items():
            n = base.get(game, {}).get('policy_sum_to_mean_ratio')
            multiplier = f'{n:.4g}' if reduction == 'public_sum' and n is not None else '1'
            for arm in ARMS:
                d = [r for r in diags if r['game']==game and r['assembly']==arm]
                if not d:
                    continue
                teacher = pair(d, lambda r: 1000*r['contexts']['snapshot']['exploit_native'])
                own = pair(d, lambda r: 1000*r['contexts']['own']['exploit_native'])
                error = pair(d, lambda r: r['value']['typed_rmse'])
                branches = []
                for boundary in ('exact', 'learned'):
                    part = [r for r in search if r['game']==game and r.get('assembly')==arm
                            and r['boundary']==boundary and r['rounds']==64]
                    branches.append(pair(part, lambda r: 1000*r['exploit_native']))
                print(f'| {label} | {multiplier} | {arm} | {teacher} | {own} | {error} | {branches[0]} | {branches[1]} |')
        print()

    mia = p/'mia'
    if any(mia.glob('*.jsonl')):
        print('## Mia\n')
        print('The first two columns are direct policy scores in mBB/hand. The corrected '
              'columns use 512 local BH rounds per entry. Complete traces also contain 128, 256 and 1,024.\n')
        print('| Reduction | Arm | Teacher-conditioned | Own strategy | Entry MAE (mBB) | Exact search | Learned search |')
        print('| --- | --- | ---: | ---: | ---: | ---: | ---: |')
        search = read(mia/'search.jsonl')+read(mia/'archived-bpv-search.jsonl')
        for norm in ('mean', 'public_sum'):
            for arm, coeff in zip(ARMS, (1., 1., .05, .01), strict=True):
                name = f'bpv-{norm}' if arm == 'BPV' else f'pv-{coeff:g}-{norm}'
                rows = [r for r in read(mia/f'{name}.jsonl') if r['adam_steps']==2048]
                if not rows:
                    continue
                teacher = pair(rows, lambda r: r['contexts']['teacher']['exploitability_mbb_per_hand'])
                own = pair(rows, lambda r: r['contexts']['own']['exploitability_mbb_per_hand'])
                error = pair(rows, lambda r: r['contexts']['teacher']['mean_entry_error_mbb'])
                cells = []
                objective = 'joint' if arm=='BPV' else 'pv'
                for boundary in ('exact', 'neural'):
                    subset = [r for r in search if r['rounds']==512 and r['continuation']==boundary
                              and r.get('policy_reduction','mean')==norm
                              and r.get('policy_coefficient',1.)==coeff and r.get('value_model','joint')==objective]
                    cells.append(pair(subset, lambda r: r['exploitability_mbb_per_hand']))
                print(f'| {norm} | {arm} | {teacher} | {own} | {error} | {cells[0]} | {cells[1]} |')


if __name__ == '__main__':
    main()
