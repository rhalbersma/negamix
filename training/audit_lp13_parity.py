# SPDX-License-Identifier: BSL-1.0
"""Checkpoint parity for the archived LP13 (and LP3 reference) calibration states.

Reloads each archived checkpoint, recomputes the exact deployment scores and compares them with the trace
row that archived it, together with the Adam clock, schedule clock and teacher round counter."""
import argparse
import json
from time import perf_counter

import torch

from audit_lp13_common import LP3, LP13, load_run, parity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=('lp13', 'lp3'), default='lp13')
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--labels', nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(1)
    labels = args.labels or list(LP13 if args.game == 'lp13' else LP3)
    for label in labels:
        t = perf_counter()
        run, row, data = load_run(args.game, label, args.seed)
        score, error, ok = parity(run, row)
        clocks = dict(adam=run.fitter.adam_steps, adam_recorded=row.get('adam'), rounds=run.rounds,
                      rounds_recorded=row.get('teacher_rounds'), schedule_rounds=run.schedule_rounds,
                      fits_done=run.fits_done)
        clock_ok = clocks['adam'] == clocks['adam_recorded'] and clocks['rounds'] == clocks['rounds_recorded']
        print(json.dumps(dict(game=args.game, seed=args.seed, label=label, parity=ok and clock_ok,
                              max_abs_error=max(error.values()), error=error,
                              scores_mbb={k: 1e3*v for k, v in score.items() if k in error},
                              clocks=clocks, setup=data['setup'], seconds=perf_counter()-t), allow_nan=False),
              flush=True)


if __name__ == '__main__':
    main()
