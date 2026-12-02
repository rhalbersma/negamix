# SPDX-License-Identifier: BSL-1.0
from pathlib import Path
import gzip
import json

import numpy as np
import torch

from benchmark_sog_native import deployment
from published_poker_tree import Leduc
from published_sog_leduc import StudentOfGames
from sog_selfplay_leduc import CVPN


def main():
    torch.set_num_threads(1)
    chart = Leduc()
    rows = np.arange(len(chart.game.counts))
    for seed in (0, 42):
        for stage in (0, 128, 512):
            file = Path(f'results/sog-strategic-optimizer/checkpoints/{seed}/cvpn-{stage}.pt.gz')
            with gzip.open(file, 'rb') as ckpt:
                saved = torch.load(ckpt, weights_only=False)
            model = CVPN(len(chart.nodes))
            model.load_state_dict(saved['net'])
            solver = StudentOfGames(chart, chart.uniform, model=model.frozen(), optimizer='pdcfr+')
            for budget in (0, 33, 100, 300, 1000):
                row = deployment(solver, chart, rows, budget, (0, 42))
                print(json.dumps(dict(training_seed=seed, checkpoint=stage, model='cvpn', **row)), flush=True)


if __name__ == '__main__':
    main()
