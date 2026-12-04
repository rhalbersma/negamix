# SPDX-License-Identifier: BSL-1.0
"""Summaries of the G5 traces (g5_traces_<GAME>.json): work to certificate, certificate at matched work, incumbent
NC, frontier events and actual cost shares. Idealized costs are a counterfactual model, not measured runtime."""
import json, sys
from pathlib import Path
here = Path(__file__).resolve().parent
TH = {'KP13': (1e-2, 1e-4, 1e-6), 'LP3': (0.3, 0.2, 0.1, 0.05), 'LD4': (0.3, 0.2, 0.1, 0.05)}
FR = (0.25, 0.5, 1.0)

def at(trace, col, budget):
    """Accepted bound and incumbent NC at the last round whose cumulative work (column col) is within budget."""
    row = None
    for r in trace:
        if r[col] <= budget: row = r
        else: break
    return (row[4], row[6]) if row else (float('nan'), float('nan'))

def main(game):
    D = json.load(open(here / f'g5_traces_{game}.json'))
    for fam in ('exact', 'caps'):
        runs = {k.split('|')[2]: v for k, v in D.items() if k.split('|')[1] == fam}
        print(f'\n## {game}, {fam} leaves')
        for col, model in ((1, 'actual'), (2, 'idealized (counterfactual)')):
            print(f'\n{model} costs: work (k) to accepted bound <= {TH[game]} | certificate (accepted bound / incumbent NC)'
                  f' at matched work = {FR} x min total')
            mn = min(r['trace'][-1][col] for r in runs.values())
            best = {f: min(runs, key=lambda s: at(runs[s]['trace'], col, f * mn)[0]) for f in FR}
            for s, r in runs.items():
                tr = r['trace']
                hits = []
                for th in TH[game]:
                    w = next((x[col] for x in tr if x[4] <= th), None); hits.append('-' if w is None else f'{w / 1e3:.0f}')
                m = []
                for f in FR:
                    a, n = at(tr, col, f * mn); m.append(f'{a:.2e}/{n:.1e}' + ('*' if best[f] == s else ''))
                print(f'  {s:16s} {", ".join(hits):24s} | {"  ".join(m)}')
        if fam == 'exact':
            print('\nactual cost shares, frontier events:')
            for s, r in runs.items():
                tot = sum(r['wa'].values()); sh = ', '.join(f'{k} {v / tot:.0%}' for k, v in r['wa'].items() if v / tot >= .005)
                ev = '; '.join(f't{e[0]} {e[1]}' for e in r['events'])
                print(f'  {s:16s} [{sh}] {ev}')

if __name__ == '__main__':
    for g in sys.argv[1:] or ['KP13', 'LP3', 'LD4']: main(g)
