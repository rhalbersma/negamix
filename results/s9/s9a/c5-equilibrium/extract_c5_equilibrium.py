# SPDX-License-Identifier: BSL-1.0
"""Provenance extractor: C5's equilibrium vectors at research/c-series c9ae489, as data.

This is the ONLY S9 script that executes C5 code. It is not imported by any S9 module or test. It writes
`c5_equilibrium.json`, which S9 code reads as data, never as code.

    python extract_c5_equilibrium.py            (from this directory; needs git and the repository history)

For each game (kuhn = KP3, kuhn13 = KP13, perturbed = RPS*) and player p it records, in C5's own order:
* the information sets: C5 key, parent sequence, child sequences, and action labels;
* the realization vector r_p = c5_efg.EFG.equilibrium(p), a HiGHS minimax LP solution, in decimal and hex;
* the behaviour C5 derives from it (G.behaviour), including C5's zero-reach rule (uniform when parent reach <= 1e-14);
* the game value r_0' A r_1 and NashConv under C5's own evaluator, as a self-consistency record only.

The payoff normalization is C5's utility for player 0:
* Kuhn: ante 1, so +-1 for fold and showdown after check-check, +-2 for showdown after bet-call;
* RPS*: (M + 3) / 6 in [0, 1].
Solver and library versions are recorded, because the LP vertex HiGHS returns can depend on them.
"""
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy

COMMIT = 'c9ae489'
FILES = ('c5_efg.py',)
HERE = Path(__file__).resolve().parent


def git_show(path):
    return subprocess.run(['git', 'show', f'{COMMIT}:{path}'], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout


def main():
    d = Path(tempfile.mkdtemp(prefix='c5_extract_'))
    sha = {}
    for f in FILES:
        src = git_show(f'research/c_series/c5/{f}')
        (d / f).write_text(src)
        sha[f] = hashlib.sha256(src.encode()).hexdigest()
    sys.path.insert(0, str(d))
    import c5_efg as efg
    games = {'kuhn': efg.Kuhn(3), 'kuhn13': efg.Kuhn(13), 'perturbed': efg.Matrix(efg.RPS_STAR)}
    out = {'commit': COMMIT, 'source_sha256': sha,
           'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
           'payoff_normalization': {'kuhn': 'player-0 utility, ante 1: +-1 (fold, check-check showdown), '
                                            '+-2 (bet-call showdown)',
                                    'kuhn13': 'same as kuhn',
                                    'perturbed': 'RPS* = (M + 3) / 6 with M = [[0,-3,3],[3,0,-1],[-3,1,0]]'},
           'zero_reach_rule': 'behaviour uniform when parent realization <= 1e-14 (c5_efg.EFG.behaviour)',
           'games': {}}
    try:
        from scipy.optimize._highspy import _core as hc
        out['versions']['highs'] = '.'.join(str(getattr(hc, f'HIGHS_VERSION_{x}')) for x in ('MAJOR', 'MINOR', 'PATCH'))
    except Exception:
        out['versions']['highs'] = 'unavailable'
    for name, rules in games.items():
        G = efg.EFG(rules)
        r = [np.asarray(G.equilibrium(p), float) for p in (0, 1)]
        g = {'value_p0': float(G.value(r[0], r[1])), 'nashconv_c5': float(G.nashconv(r[0], r[1])),
             'players': []}
        for p in (0, 1):
            beh = G.behaviour(p, r[p])
            isets = []
            for i, I in enumerate(G.iset[p]):
                isets.append({'index': i, 'key': [k if isinstance(k, str) else int(k) for k in I['key']],
                              'parent_seq': int(I['parent']), 'seqs': [int(s) for s in I['seqs']],
                              'parent_reach': float(r[p][I['parent']]),
                              'behaviour': [float(x) for x in beh[i]]})
            g['players'].append({'player': p, 'n_seq': int(G.n[p]),
                                 'realization': [float(x) for x in r[p]],
                                 'realization_hex': [float(x).hex() for x in r[p]],
                                 'infosets': isets})
        out['games'][name] = g
    (HERE / 'c5_equilibrium.json').write_text(json.dumps(out, indent=1) + '\n')
    for name, g in out['games'].items():
        print(name, 'value', g['value_p0'], 'nashconv(C5 evaluator)', g['nashconv_c5'])


if __name__ == '__main__':
    main()
