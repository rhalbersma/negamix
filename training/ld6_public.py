"""Public-only LD6 adapter for the policy-only closed loop (Q3/Q4). SPDX-License-Identifier: BSL-1.0.

Exposes what ``closed_loop_cfr.ClosedLoop``, ``gradient_selfplay.make_net`` and
``closed_loop_graph.write_public_chart`` read from ``belief_bootstrap_game.Benchmark``:
``name``, ``game``, ``tree``, ``width``, ``channels``, ``seat``, ``legal``,
``row_obs``/``row_rank``, ``features``, ``tokens``, ``dense`` and ``rows``.

Features follow ``Benchmark.encode`` exactly: for each public state and each
perspective seat, one bag holds a public-path token, a perspective token and one
token per nonzero public feature bit (decision phase, announced claim values).
No roll, own or opponent, enters any bag. Policy rows are indexed by
(public state, own-roll channel); ``channels`` = 216 = 6**3 is the largest own
roll-tuple count, and channels beyond 6**m at a public state are never read.

The policy-only variant 'P' never reads ``PublicFeatures.valid_deals`` (it only
masks belief heads). LD6 has no root deal, and a padded 216 x 216 joint-deal mask
would be meaningless, so the adapter stores an empty (95, 0) placeholder.
"""

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from ld6 import LD6Rules, LiarDiceRules, materialized
from negamix_b import PublicFeatures


class LD6Public:
    dense = Benchmark.dense
    rows = Benchmark.rows

    def __init__(self, name='ld6'):
        if name == 'ld6':
            self.rules = LD6Rules()
        elif name == 'ld4':
            self.rules = LiarDiceRules(4, fixed_deal=True)
        else:
            raise ValueError(f'unknown Liar Dice benchmark: {name}')
        self.name = name
        self.game = game = materialized(self.rules)
        self.tree = game.data
        self.width = int(game.data[-1])
        self.channels = (self.rules.faces if self.rules.fixed_deal else
                         self.rules.faces ** ((self.rules.faces + 1) // 2))
        self.matrix = False
        self.seat = np.zeros(len(game.observations), dtype=int)
        self.legal = np.zeros((len(self.seat), self.width), dtype=bool)
        self.row_obs, self.row_rank = game.groups.T
        for i, (obs, _) in enumerate(game.groups):
            self.seat[obs] = game.seats[i]
            self.legal[obs, :game.counts[i]] = True
        self.features, self.tokens = self.encode()

    def encode(self):
        lookup = {}
        ids, offsets, paths = [], [0], []
        for obs, x in enumerate(self.game.observations):
            sides = []
            for seat in (0, 1):
                keys = [('public-path', obs, seat), ('perspective', seat, self.seat[obs] == seat)]
                keys.extend(('observed-bit', int(k), seat) for k in np.flatnonzero(x))
                row = [lookup.setdefault(k, len(lookup)) for k in keys]
                sides.append(row[0])
                ids.extend(row)
                offsets.append(len(ids))
            paths.append(sides)
        placeholder = torch.zeros((len(self.seat), 0), dtype=torch.bool)
        return PublicFeatures(torch.tensor(ids), torch.tensor(offsets), placeholder,
                              torch.from_numpy(self.legal), tuple(lookup)), np.asarray(paths)

    def exploit(self, p):
        from four_quadrant_cfr import exploit
        return exploit(p, self.tree)
