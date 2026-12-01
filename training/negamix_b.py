"""Public-state belief-conditioned NNUE. SPDX-License-Identifier: BSL-1.0."""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from neural_only import A, chance


@dataclass
class PublicFeatures:
    indices: torch.Tensor
    offsets: torch.Tensor
    valid_deals: torch.Tensor
    legal: torch.Tensor
    vocabulary: tuple

    def subset(self, histories):
        histories = torch.as_tensor(histories)
        bags = (2 * histories[:, None] + torch.arange(2)).flatten()
        starts = self.offsets[bags]
        lengths = self.offsets[bags + 1] - starts
        offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
        shifts = torch.repeat_interleave(starts - offsets[:-1], lengths)
        indices = self.indices[torch.arange(int(offsets[-1])) + shifts]
        return PublicFeatures(indices, offsets, self.valid_deals[histories],
                              self.legal[histories], self.vocabulary)


def encode_public(game, budget=4096, enriched=False):
    paths = [()] * game.N
    for h, children in enumerate(game.ch):
        for action, child in enumerate(children):
            paths[child] = paths[h]
            if game.owner[h] >= 0:
                paths[child] += ((game.s[h][0], action),)
    bags, optional, required = [], Counter(), set()
    for h in game.ids:
        street, actor, a, b, raise_size, bets, checks, board = game.s[h]
        for seat in (actor, 1 - actor):
            own, opp = (a, b) if seat == 0 else (b, a)
            path = paths[h]
            basics = [('street', street), ('perspective', seat, seat == actor),
                      ('board', board), ('own', own), ('opp', opp),
                      ('raise', raise_size), ('bets', bets), ('checks', checks)]
            basics.extend(('action', i, *token) for i, token in enumerate(path))
            crosses = [('pot-stack', a + b, 16 - own, 16 - opp),
                       ('street-board-seat', street, board, seat == actor),
                       ('board-contributions', board, own, opp),
                       ('street-raises', street, bets, raise_size, checks),
                       ('suffix', street, path[-3:], seat == actor),
                       ('suffix-board', street, path[-3:], board, seat == actor),
                       ('preflop', tuple(t for t in path if t[0] == 0), seat == actor),
                       ('postflop', tuple(t for t in path if t[0] == 1), board, seat == actor),
                       ('size-history', own, opp, path[-2:], seat == actor)]
            if enriched:
                crosses.extend([
                    ('board-position-action', board, i, action_street, action)
                    for i, (action_street, action) in enumerate(path)
                ])
                crosses.extend([('stack-suffix', street, board, 16 - own, path[-3:]),
                                ('board-preflop', board, seat == actor, tuple(t for t in path if t[0] == 0)),
                                ('board-pot-last-raise', board, a+b, raise_size, checks)])
            required.update(basics)
            optional.update(crosses)
            bags.append((basics, crosses))
    if len(required) > budget:
        raise ValueError('sparse vocabulary cannot hold the required public features')
    vocabulary = sorted(required, key=repr)
    vocabulary += sorted(optional, key=lambda k: (-optional[k], repr(k)))[:budget - len(required)]
    lookup = {key: i for i, key in enumerate(vocabulary)}
    indices, offsets = [], [0]
    for basics, crosses in bags:
        indices.extend(lookup[key] for key in basics + crosses if key in lookup)
        offsets.append(len(indices))
    return PublicFeatures(torch.tensor(indices), torch.tensor(offsets),
                          torch.from_numpy(np.array([chance(game.pub[h]) > 0 for h in game.ids]).reshape(-1, 9)),
                          torch.from_numpy(np.array([np.arange(A) < len(game.ch[h]) for h in game.ids])),
                          tuple(vocabulary))


class NegamixB(nn.Module):
    def __init__(self, budget=4096, policy_residual=False):
        super().__init__()
        self.transform = nn.EmbeddingBag(budget, 256, mode='sum', include_last_offset=True)
        nn.init.normal_(self.transform.weight, std=.025)
        self.transform_bias = nn.Parameter(torch.zeros(256))
        self.dense1 = nn.Linear(512, 64)
        self.belief = nn.Linear(64, 9)
        self.dense2 = nn.Linear(73, 64)
        self.value = nn.Linear(64, 1)
        self.cfv = nn.Linear(64, 6)
        self.policy = nn.Linear(64, 3 * A)
        self.policy_residual = None
        if policy_residual:
            self.policy_residual = nn.EmbeddingBag(budget, 3 * A, mode='sum', include_last_offset=True)
            nn.init.zeros_(self.policy_residual.weight)

    def forward(self, public, conditioning="joint", oracle=None):
        accumulators = (self.transform(public.indices, public.offsets) + self.transform_bias).clamp(0, 1)
        first = self.dense1(accumulators.reshape(-1, 512)).clamp(0, 1)
        log_belief = self.belief(first).masked_fill(~public.valid_deals, -1e9).log_softmax(-1)
        belief = log_belief.exp()
        if conditioning == "detached":
            belief = belief.detach()
        elif conditioning == "sparse":
            belief = torch.zeros_like(belief)
        elif conditioning == "oracle":
            if oracle is None:
                raise ValueError("oracle conditioning requires a public joint posterior")
            belief = oracle
        hidden = self.dense2(torch.cat((first, belief), dim=-1)).clamp(0, 1)
        logits = self.policy(hidden)
        if self.policy_residual is not None:
            residual = self.policy_residual(public.indices, public.offsets)
            logits = logits + residual.reshape(-1, 2, 3 * A).sum(1)
        logits = logits.reshape(-1, 3, A).masked_fill(~public.legal[:, None, :], -1e9)
        return logits, self.value(hidden).squeeze(-1), self.cfv(hidden).reshape(-1, 2, 3), log_belief
