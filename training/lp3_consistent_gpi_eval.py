# SPDX-License-Identifier: BSL-1.0
"""EVALUATION ONLY (exact best-response observer): final models of results/lp3-consistent-gpi, deployed under the
per-round (ReBeL) composition with the realization-average profile, and under the per-step #156 scheme, at
k in {8, 32, 128} (the audit's useful range). Zero-ply P-head exploitability for reference.

python lp3_consistent_gpi_eval.py ../results/lp3-consistent-gpi/p1 ../results/lp3-consistent-gpi/p2 \
    > ../results/lp3-consistent-gpi/final_k.json
"""

import gzip
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

from four_quadrant_cfr import exploit
from pvb_rl_loop import FrozenEvaluator, NNUEModel, deploy, parser, zero_ply_policy
from pvb_rl_search import PublicGame

KS = (8, 32, 128)


def main(dirs):
    g = PublicGame('lp3')
    out = []
    for d in dirs:
        for run in sorted(Path(d).iterdir()):
            f = run / 'model.pt.gz'
            if not f.exists():
                continue
            conf = json.loads((run / 'config.json').read_text())
            model = NNUEModel(g, conf['seed'])
            with gzip.open(f, 'rb') as z:
                model.load_state_dict(torch.load(io.BytesIO(z.read())))
            model.eval()
            row = dict(run=f'{Path(d).name}/{run.name}', zero_ply=exploit(zero_ply_policy(g, model)[0], g.tree))
            for k in KS:
                cfg = parser().parse_args(['--out', '/dev/null', '--depth-play', 'round', '--iterations', str(k),
                                           '--target', 'avg', '--cold'])
                ev = FrozenEvaluator(model)
                row[f'round_avg_k{k}'] = exploit(deploy(g, ev, cfg, 'round', 'average')[0], g.tree)
                row[f'step_avg_k{k}'] = exploit(deploy(g, ev, cfg, 'step', 'average')[0], g.tree)
            print(json.dumps(row), file=sys.stderr, flush=True)
            out.append(row)
    print(json.dumps(out, indent=0))


if __name__ == '__main__':
    main(sys.argv[1:])
