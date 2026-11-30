"""Controlled FP64 Leduc projection-target perturbations. SPDX-License-Identifier: BSL-1.0."""

import argparse
from pathlib import Path

from generic_leduc_games import load_game
from generic_ladder_run import trial

PROBES = ((0, 0.), (1, 1.e-6), (2, 1.e-3), (3, 1.e-3), (4, 1.e-3),
          (5, 1.e-6), (6, 1.e-3), (7, 1.e-7))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    game = load_game('leduc')
    for optimizer in ('cfr+', 'dcfr'):
        for mode, sigma in PROBES:
            trial(game,'leduc',optimizer,True,42,10_000,args.output,mode,sigma)


if __name__ == '__main__':
    main()
