"""Quick tabular summaries of self-play stage outputs. SPDX-License-Identifier: BSL-1.0."""
import gzip, json, sys
from pathlib import Path
import numpy as np


def load(path):
    rows = []
    try:
        with gzip.open(path, 'rt') as s:
            for line in s:
                if line.strip():
                    rows.append(json.loads(line))
    except EOFError:
        pass
    return rows


def summary(path):
    rows = load(path)
    if len(rows) < 2:
        return None
    last = rows[-1]
    diag = [r for r in rows if 'regret_kappa' in r]
    late = diag[len(diag)//2:] if diag else []
    med = lambda k: float(np.median([r[k] for r in late if k in r])) if late and any(k in r for r in late) else float('nan')
    return dict(tag=Path(path).name.replace('.jsonl.gz', ''), t=last['iteration'], steps=last['steps'],
                sec=last['train_seconds'], cur=last['current'], avg=last['average'], obs=last['observer'],
                best=min(r['average'] for r in rows), k_reg=med('regret_kappa'), k_avg=med('average_kappa'),
                k_pol=med('policy_kappa'), e_reg=med('regret_e'), d_reg=med('regret_d'), tv=med('policy_tv_mean'),
                final=bool(last.get('final')))


if __name__ == '__main__':
    for d in sys.argv[1:]:
        for p in sorted(Path(d).glob('*.jsonl.gz')):
            s = summary(p)
            if s:
                print('%-28s t=%-6d %7.0fs cur %.2e avg %.2e obs %.2e best %.2e | kappa reg %.2f avg %.2f pol %.2f | e_reg %.1e d_reg %.1e tv %.3f %s' % (
                    s['tag'], s['t'], s['sec'], s['cur'], s['avg'], s['obs'], s['best'], s['k_reg'], s['k_avg'], s['k_pol'],
                    s['e_reg'], s['d_reg'], s['tv'], '' if s['final'] else '(running)'))
