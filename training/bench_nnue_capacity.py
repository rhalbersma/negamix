# SPDX-License-Identifier: BSL-1.0
"""Time the same exact-range public-state CPU forward for frozen capacity checkpoints."""
import argparse
import gzip
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from belief_bootstrap_game import Benchmark
from generic_neural_tree import policy
from ld6_benchmark import LD6Benchmark
from negamix_nnue import NegamixNNUE
from nnue_capacity_ladder import cpu_inference
from nnue_loop import Setup, snapshot_targets


@lru_cache(maxsize=1)
def benchmark_game(name):
    return LD6Benchmark() if name == 'ld6' else Benchmark(name)


def benchmark(checkpoint):
    with gzip.open(checkpoint, 'rb') as stream:
        saved = torch.load(stream, weights_only=False)
    progress = saved['progress']
    game, seed = progress['game'], progress['seed']
    g = benchmark_game(game)
    setup = Setup(**saved['setup'])
    accumulator, hidden = progress['width']
    net = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width,
                      accumulator=accumulator, width=hidden, joint_input=setup.belief_input == 'joint',
                      independent_chance=getattr(g, 'independent_chance', False)).double()
    net.load_state_dict(saved['playing'])
    strategic = saved['state']
    sigma = strategic[0] if setup.target_kind() == 'current' else policy(strategic[2], g.game.counts)
    run = SimpleNamespace(game=g, playing=net, snapshot=snapshot_targets(g, sigma, setup.tremble, setup))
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
