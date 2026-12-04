"""KP3 (three-card Kuhn poker) public tree with the ``lseries_kernel.PublicTree`` interface.
SPDX-License-Identifier: BSL-1.0.

Built from the pinned ``generic_leduc_games.kuhn()`` history tree (read-only): one root chance node over the six
ordered deals (mass 1/6 each), then public betting.  Types are own cards 0..2; ``chance[h0, h1]`` = 1/6 off the
diagonal and 0 on it, so beliefs are joint (not factored) and the rival mass M_i(h) depends on the own type.
"""

import numpy as np

from generic_leduc_games import kuhn


class KP3PublicTree:
    def __init__(self):
        self.game = game = kuhn()
        children, owners, info, chance, payoff = game.data[:5]
        self.hands = 3
        roots = [c for c in children[0] if c >= 0]
        deals = [tuple(int(x) for x in game.groups[info[r]] if False) for r in roots]
        # deal order of kuhn(): itertools.permutations(range(3), 2)
        from itertools import permutations
        deals = list(permutations(range(3), 2))
        self.chance = np.zeros((3, 3))
        for (h0, h1), r in zip(deals, roots):
            self.chance[h0, h1] = chance[r]
        self.public, self.actor, self.children, self.U = [], [], [], []
        self.parent, self.parent_action, self.depth, obs = [], [], [], []

        def walk(hs, path, parent, action, depth):
            n = len(self.public)
            h = hs[0]
            actor = int(owners[h])
            self.public.append(path); self.actor.append(actor); self.children.append([])
            self.parent.append(parent); self.parent_action.append(action); self.depth.append(depth)
            self.U.append(None)
            obs.append(int(game.groups[info[h]][0]) if actor >= 0 else -1)
            if actor == -1:
                U = np.zeros((3, 3))
                for (h0, h1), x in zip(deals, hs):
                    U[h0, h1] = payoff[x]
                self.U[n] = U
                return n
            for a in range(len([c for c in children[h] if c >= 0])):
                self.children[n].append(walk([children[x, a] for x in hs], path + (a,), n, a, depth + 1))
            return n

        walk(roots, (), -1, -1, 0)
        self.actor = np.asarray(self.actor)
        self.obs = np.asarray(obs)
        self.node_of_obs = {int(o): n for n, o in enumerate(self.obs) if o >= 0}

    def __len__(self):
        return len(self.public)
