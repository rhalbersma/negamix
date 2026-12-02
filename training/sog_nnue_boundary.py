"""Exact-belief SoG boundary from a frozen W64 NegamixNNUE. SPDX-License-Identifier: BSL-1.0."""

from collections import Counter
import gzip

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from negamix_cpp import LeducNNUE
from negamix_nnue import NegamixNNUE


def public_inputs(game, chart):
    counts = chart.counts[chart.rows[:, 0]]
    if (not np.array_equal(game.seat, chart.public_seats)
            or not np.array_equal(game.legal, np.arange(3)[None, :] < counts[:, None])):
        raise ValueError('incompatible Leduc public action order')
    for o in range(len(counts)):
        forest = chart.game.forest(o)
        chance = np.zeros((3, 3))
        for root in forest.roots:
            chance[root.state.cards] += root.chance
        if not np.array_equal(chance, game.chance[o]):
            raise ValueError(f'incompatible public observation or chance map at {o}')

    offsets = game.features.offsets.tolist()
    tokens = game.features.indices.tolist()
    bags = [[Counter(tokens[offsets[i]:offsets[i+1]]) for i in (2*o, 2*o+1)]
            for o in range(len(counts))]
    observations = []
    for o, (a, _) in enumerate(game.parent):
        parent = bags[a] if a >= 0 else (Counter(), Counter())
        added = [(current-prev).elements() for current, prev in zip(bags[o], parent, strict=True)]
        removed = [(prev-current).elements() for current, prev in zip(bags[o], parent, strict=True)]
        observations.append((int(a), int(game.seat[o]), int(counts[o]), [list(x) for x in added],
                             [list(x) for x in removed], game.chance[o].ravel().tolist()))
    return observations


def compile_nnue(net, observations, scale):
    state = {k: v.detach().contiguous().numpy() for k, v in net.state_dict().items()}
    return LeducNNUE(state, observations, scale)


def load_nnue(checkpoint, chart):
    game = Benchmark('leduc')
    observations = public_inputs(game, chart)
    with gzip.open(checkpoint, 'rb') as ckpt:
        state = torch.load(ckpt, map_location='cpu', weights_only=False)['playing']
    net = NegamixNNUE(len(game.features.vocabulary), 3, 3).double().eval()
    net.load_state_dict(state)

    return compile_nnue(net, observations, game.scale), TorchLeducNNUE(net, game)


class TorchLeducNNUE:
    """Independent frozen reference using the original PyTorch network."""

    def __init__(self, net, game):
        self.net = net
        self.game = game
        self.chance = torch.from_numpy(game.chance)
        self.type_mask = torch.stack((self.chance.sum(2) > 0, self.chance.sum(1) > 0), dim=1)
        self.legal = torch.from_numpy(game.legal)

    @torch.inference_mode()
    def infer_batch(self, obs, factors):
        g = self.game
        out = self.net(g.features.subset(obs), self.chance[obs], self.type_mask[obs],
                       self.legal[obs], ranges=torch.from_numpy(factors))
        return out['values'].numpy()*g.scale, out['policy'].numpy()[np.arange(len(obs)), g.seat[obs]]
