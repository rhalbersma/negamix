"""Aggregate the 60 primary runs and draw log-log traces. SPDX-License-Identifier: BSL-1.0."""

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

from generic_leduc_games import GAMES_ORDER


LABELS = {'pennies':'Matching Pennies', 'rps':'RPS', 'perturbed':'Perturbed RPS',
          'kuhn':'Kuhn poker', 'leduc':'Standard Leduc'}


def load(directory):
    result = []
    for path in sorted(directory.glob('*.json.gz')):
        with gzip.open(path,'rt') as stream:
            result.append(json.load(stream))
    return result


def plot(rows, path):
    import matplotlib.pyplot as plt

    fig, panels = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    styles = {('cfr+',False):('#375c9f','--'),('cfr+',True):('#375c9f','-'),
              ('dcfr',False):('#0e876e','--'),('dcfr',True):('#0e876e','-')}
    for ax, name in zip(panels.flat,GAMES_ORDER):
        seen = set()
        for row in rows:
            if row['game'] != name:
                continue
            key = row['optimizer'],row['neural']
            color,ls = styles[key]
            label = (f'{key[0].upper()} {"neural" if key[1] else "tabular"}'
                     if key not in seen else '_nolegend_')
            seen.add(key)
            records = [r for r in row['records'] if r['step']>0]
            x = [r['step'] for r in records]
            y = [max(1e-10,r['average_micro']) for r in records]
            ax.plot(x,y,ls,c=color,lw=1.,alpha=.65,label=label)
        ax.axhline(1.,color='#777777',linestyle=':',lw=.8,label='Sustained gate threshold')
        ax.set(xscale='log',yscale='log',title=LABELS[name],xlabel='Strategic updates',
               ylabel='Exploitability (µBB/hand)' if name in ('kuhn','leduc')
               else 'Exploitability (µ payoff units)')
        ax.grid(alpha=.2)
    panels.flat[-1].axis('off')
    panels.flat[-1].legend(*panels.flat[0].get_legend_handles_labels(),loc='center',frameon=False)
    fig.savefig(path,dpi=148)


def summarize(rows, output):
    full = []
    for run in rows:
        last = run['records'][-1]
        full.append({**{k:v for k,v in run.items() if k != 'records'},**last})
    with open(output/'regression.csv','w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(full[0]))
        writer.writeheader()
        writer.writerows(full)
    (output/'summary.json').write_text(json.dumps(full,indent=2)+'\n')
    return full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--require-pass',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    rows=load(args.runs)
    combos={(r['game'],r['optimizer'],r['seed'],r['neural']) for r in rows}
    expected={(g,m,s,n) for g in GAMES_ORDER for m in ('cfr+','dcfr')
              for s in (0,42,43) for n in (False,True)}
    if combos!=expected or len(rows)!=60:
        raise SystemExit(f'Expected exactly the 60 primary runs, missing {sorted(expected-combos)}')
    for row in rows:
        if row['passed'] is None:
            continue
        held = [r for r in row['records'] if r['step'] % row['cadence'] == 0][-100:]
        if (len(held) != 100 or held[-1]['step'] != row['passed']
                or any(r['average_micro'] >= 1. for r in held)
                or any(b['step']-a['step'] != row['cadence'] for a,b in zip(held,held[1:]))):
            raise SystemExit(f'Invalid sustained window for {row["tag"]}')
    result=summarize(rows,args.output)
    plot(rows,args.output/'average-exploitability.png')
    current = [dict(r, records=[dict(t, average_micro=t['current_micro'])
                                for t in r['records']]) for r in rows]
    plot(current,args.output/'current-exploitability.png')
    failed=[row['tag'] for row in result if row['censored']]
    print(f'{len(result)-len(failed)}/{len(result)} sustained passes')
    if failed:
        print('Censored:', ', '.join(failed))
    if args.require_pass and failed:
        sys.exit(1)


if __name__ == '__main__':
    main()
