"""Read-only adapter for the archived PR #58 value model. SPDX-License-Identifier: BSL-1.0."""

import gzip
from pathlib import Path

import numpy as np


def load(source):
    import torch

    torch.set_num_threads(1)
    with gzip.open(source, 'rb') as stream:
        return torch.load(stream, weights_only=False)


def frozen_policy(payload, adapter):
    import torch
    from selfplay_game import Chart
    from selfplay_net import SelfplayNNUE

    cfg = payload['cfg']
    chart = Chart(cfg['game'])
    net = SelfplayNNUE(chart, cfg['width'], 'A', memory=False, init='codex')
    net.load_state_dict(payload['blueprint'])
    net.eval()
    with torch.inference_mode():
        ranges = torch.zeros((len(chart.seat), 2*chart.types), dtype=torch.float64)
        out = net(ranges)
        p = net.probabilities(out.policy, torch.as_tensor(chart.legal)).numpy()
    rows = np.array([adapter.game.indices[tuple(group)] for group in chart.game.groups])
    return chart.rows(p)[np.argsort(rows)]


class FrozenValues:
    def __init__(self, source):
        import torch
        from pbs_value import ValueNet
        from selfplay_game import Chart

        self.torch = torch
        payload = load(Path(source))
        cfg = payload['cfg']
        self.chart = Chart(cfg['game'])
        self.net = ValueNet(self.chart, cfg['width'], cfg['seed'])
        self.net.load_state_dict(payload['values'])
        self.net.eval()
        self.observations = {}
        self.cache = {}

    def observation(self, model):
        root = model.roots[0]
        key = model.adapter.public_key(root)
        if key not in self.observations:
            h, moves = 0, []
            path = root.path
            radix = model.adapter.game.path_radix
            while path:
                path, action = divmod(path, radix)
                moves.append(action-1)
            children, _, info = self.chart.tree[:3]
            for a in reversed(moves):
                h = children[h, a]
                if h < 0:
                    raise ValueError('archived value chart has different action order')
            obs = int(self.chart.game.groups[info[h], 0])
            chance = np.zeros_like(self.chart.chance[obs])
            for ctx in model.roots:
                chance[ctx.state.cards] += model.adapter.chance(ctx)
            np.testing.assert_allclose(chance, self.chart.chance[obs], rtol=0., atol=1e-14)
            self.observations[key] = obs
        return self.observations[key]

    def __call__(self, model, reach, seat):
        ranges = np.zeros((2, self.chart.types))
        for s in (0, 1):
            ranks = [model.adapter.entry_type(ctx, s)[0] for ctx in model.roots]
            ranges[s, ranks] = reach[:, s]
            if not np.array_equal(ranges[s, ranks], reach[:, s]):
                raise ValueError('frozen range head cannot represent the entry types')
        total = ranges.sum(axis=1, keepdims=True)
        if np.any(total == 0.) or not np.any(model.chance*np.prod(reach, axis=1)):
            return None
        obs = self.observation(model)
        normalized = ranges/total
        cached = self.cache.get(obs)
        if cached is not None and np.array_equal(cached[0], normalized):
            values = cached[1]
        else:
            torch = self.torch
            with torch.inference_mode():
                out, _ = self.net(torch.tensor([obs]), torch.from_numpy(normalized.reshape(1, -1)))
            values = out[0].numpy()*self.chart.scale
            self.cache[obs] = normalized, values
        labels = [kind[0] for kind in model.types[seat]]
        mass = np.bincount(model.entry[:, seat], weights=model.chance*reach[:, 1-seat],
                           minlength=model.type_sizes[seat])
        return np.where(mass > 0., values[seat, labels], 0.)
