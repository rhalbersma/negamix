"""A fixed MMD control in the frozen growing-tree harness. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from benchmark_sog_native_reference import NNUE, read, run
from published_poker_tree import Leduc
from sog_native_deploy import NativeSoG
from sog_nnue_training import LeducNNUEInputs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    torch.set_num_threads(1)
    chart = Leduc()
    inputs = LeducNNUEInputs(chart)
    with opt.output.open('x') as out:
        for seed in (0, 42):
            path = NNUE.parent.parent/f'seed-{seed}'/NNUE.name
            net = inputs.network()
            net.load_state_dict(read(path))
            native = inputs.solver(net).predictor
            solvers = {'pdcfr+': (NativeSoG(native), inputs.rows),
                       'alternating-mmd': (NativeSoG(native, mmd=True), inputs.rows)}
            for agent, rows in solvers.values():
                p, _ = agent.evaluate(1, 0)
                chart.score(p[rows])

            def save(row):
                print(json.dumps(dict(training_seed=seed, **row)), file=out, flush=True)

            run(chart, solvers, (0, 33, 100, 300, 1000), (0, 42), 1, save)


if __name__ == '__main__':
    main()
