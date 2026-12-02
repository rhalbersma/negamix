"""Current-host exact full-depth PDCFR+ cost curve. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

from cfr_optimizer import SCHEDULES, advance, state_from
from published_poker_tree import Leduc, average_rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    chart = Leduc()
    counts = chart.game.counts
    tree = chart.game.data
    state = state_from(chart.uniform, regret_mass=0.)
    warm = perf_counter()
    advance(state, tree, SCHEDULES['pdcfr+'], 0, 0)
    chart.score(chart.uniform)
    warm = perf_counter()-warm
    costs = 0.
    previous = 0
    marks = [0, 1, 2, 4, 8, 16, 24, 33, 50, 66, 75, 100, 150, 200, 300, 450,
             600, 750, 1000, 1500, 2000, 3000, 4500, 6000, 9000, 13_500, 20_000, 30_000]
    with opt.output.open('x') as stream:
        for t in marks:
            started = perf_counter()
            advance(state, tree, SCHEDULES['pdcfr+'], previous, t)
            p = average_rows(state[2], chart.uniform, counts)
            costs += perf_counter()-started
            print(json.dumps(dict(rounds=t, exploitability=chart.score(p), action_updates=t*int(counts.sum()),
                                  history_visits=4*t*len(tree[1]), elapsed_seconds=costs,
                                  jit_seconds=warm)), file=stream, flush=True)
            previous = t


if __name__ == '__main__':
    main()
