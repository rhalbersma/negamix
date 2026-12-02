# SPDX-License-Identifier: BSL-1.0
"""S7c: repeat the S6b exact-acceptance benchmarks (and the S6c compact-deployment checks) with the S7b networks.

Same configurations, rule and tolerance as S6b (fixed S4 rule, tau = 1e-2, 1,024 rounds Leduc / 32 LD6, materialized,
uniform start = the S6 benchmark trajectory), the same modes (`neural_reconstruction.MODES`: check, values), only the
frozen network differs. The stored / cold / always references are S6b's (network-independent, deterministic) and are
read from results/native-search/s6/s6b. With --deploy, the S6c deployments (gadget LPs, neural, neural + LP) are
evaluated at each run's deployed prefix.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from native_search import load
from neural_boundary import BASES, FrozenNetwork
from neural_reconstruction import run_mode

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'results'/'native-search'/'s7'/'s7c'
CONFIGS = {'leduc': [('round', 1024), ('d2', 1024), ('d4', 1024), ('d5', 1024)], 'ld6': [('d2', 32), ('d4', 32)]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--modes', default='check,values')
    parser.add_argument('--deploy', action='store_true')
    parser.add_argument('--suffix', default='', help='output tag suffix (e.g. -warm for the S7e in-search runs)')
    args = parser.parse_args()
    ns = load()
    game = args.game
    playing = None if args.arm == 'original' else ROOT/'results'/'native-search'/'s7'/'s7b'/f'{game}-{args.seed}-{args.arm}.pt.gz'
    net = FrozenNetwork(ROOT/BASES[(game, args.seed)], playing=playing)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'profiles').mkdir(exist_ok=True)
    for horizon, rounds in CONFIGS[game]:
        tag = f'{game}-{horizon}-{args.seed}-{args.arm}{args.suffix}'
        rows, profiles = [], {}
        for mode in args.modes.split(','):
            row, oracle = run_mode(ns, net, game, horizon, rounds, mode)
            rows.append(row)
            profiles[mode] = oracle
        data = dict(game=game, horizon=horizon, rounds=rounds, base=BASES[(game, args.seed)],
                    playing=None if playing is None else str(playing), seed=args.seed, arm=args.arm, runs=rows)
        if args.deploy:
            from neural_deployment import run as deploy
            from run_native_search import reference_policy
            from search_diagnostics import FRAGILE, Diagnostics
            diagnostics = None
            if game in FRAGILE:
                reference, _, _ = reference_policy(game, ROOT/'results'/'native-search'/'reference'/f'{game}.npz')
                diagnostics = Diagnostics(game, reference)
            data['deployments'] = deploy(ns, net, data, profiles, diagnostics)
        np.savez_compressed(OUT/'profiles'/f'{tag}.npz', **profiles)
        (OUT/f'{tag}.json').write_text(json.dumps(data, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
