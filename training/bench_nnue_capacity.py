# SPDX-License-Identifier: BSL-1.0
"""Time the same exact-range public-state CPU forward for frozen capacity checkpoints."""
import argparse
import gzip
import json
from pathlib import Path

import torch

from nnue_capacity_ladder import cpu_inference, make_run
from nnue_loop import Experiment, Setup, snapshot_targets


def benchmark(checkpoint):
    with gzip.open(checkpoint, 'rb') as stream:
        saved = torch.load(stream, weights_only=False)
    progress = saved['progress']
    game, seed = progress['game'], progress['seed']
    cfg = Experiment(**saved['cfg'])
    run, _ = make_run(game, seed, tuple(progress['width']), progress['formulation'], progress['arm'], cfg)
    run.setup = Setup(**saved['setup'])
    run.state = saved['state']
    run.playing.load_state_dict(saved['playing'])
    run.snapshot = snapshot_targets(run.game, run.snapshot_policy(), run.setup.tremble, run.setup)
    dense = (run.playing.shared, run.playing.belief, run.playing.strategic, run.playing.value, run.playing.policy)
    return dict(game=game, seed=seed, width=progress['width'], fit=progress['phase_fit'],
                own_exploitability=progress['autonomous_own'], learned_exploitability=progress['autonomous_learned'],
                typed_rmse=progress['typed_rmse_fit_context'], cfv_rmse=progress['cfv_rmse_fit_context'],
                parameters=sum(p.numel() for p in run.playing.parameters()),
                dense_macs=sum(layer.weight.numel() for layer in dense),
                weight_bytes=sum(p.numel()*p.element_size() for p in run.playing.parameters()),
                **cpu_inference(run))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', metavar='checkpoint', type=Path, nargs='+')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for path in args.checkpoints:
        print(json.dumps(benchmark(path), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
