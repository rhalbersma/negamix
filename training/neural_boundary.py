# SPDX-License-Identifier: BSL-1.0
"""S6: a frozen three-headed NegamixNNUE as a boundary evaluator and continuation reconstructor for native search.

The network (#64/#66 Leduc and Kuhn, #71 LD6; `negamix_nnue.NegamixNNUE`) is loaded from a training checkpoint with
the training code itself (`nnue_loop.NNUELoop`, so features, chance compatibility, type masks, legal actions and
scales are those the network was trained with) and is never trained here.

Conventions (checked in `test_s6`):
* public states: the native observation label equals the chart public-state index; native information-set rows are
  in chart row order (`row_obs`, `row_rank`), and a native type t of seat s at a boundary state is the chart channel
  `channels_s[t]` (LD6: base-6 own-roll index);
* ranges: the network reads per-channel own realization reach, normalized per seat on the compatible types
  (`type_mask`), exactly as its training contexts; raw search ranges are therefore passed unchanged;
* values: the value head returns u_s(k) = conditional value / scale (pot units, seat-s perspective); the native
  boundary contract wants v_s[t] = B_s[t] / M_s[t] in rule payoff / units, so v_s[t] = scale * u_s(channels_s[t]);
* policy: the untrembled policy head (no quantal or uniform perturbation; the training perturbation is applied by
  the training code only at deployment of the global profile).

Two uses:
* `values(requests)` - the S1 boundary contract (typed conditional values for both seats), batched: one network
  forward per call;
* `reconstruct(queries)` - continuation policies on demand: for every requested boundary state, own reaches are
  propagated from the boundary ranges down its public subtree with the network's own policy (exact Bayesian
  propagation through the public parent edge and the type-prefix map), and the policy head is read at every public
  state with those ranges; one forward per depth level over all requested subtrees. Nothing is cached: every call
  recomputes from the ranges it is given.
"""

import gzip
from time import perf_counter

import numpy as np
import torch

from closed_loop_cfr import Experiment
from nnue_loop import NNUELoop, Setup

CHECKPOINTS = {
    'kuhn': ('results/negamix-nnue/q3/R-E/kuhn-0/checkpoint.pt.gz',),
    'kuhn13': ('results/negamix-nnue/q3/A-equal/kuhn13-0/checkpoint.pt.gz',
               'results/negamix-nnue/q3/E/kuhn13-0/checkpoint.pt.gz'),
    'leduc': ('results/quantal-logspace/E-quantal-log-1024/leduc-0/checkpoint.pt.gz',
              'results/negamix-nnue/q3/A-equal-t1e-4/leduc-0/checkpoint.pt.gz'),
    'ld6': ('results/ld6-nnue/E-uniform/ld6-0/checkpoint.pt.gz', 'results/ld6-nnue/E-quantal/ld6-0/checkpoint.pt.gz'),
}
# S7: the frozen bases retrained per seed (phase E, Leduc configuration 4 quantal, LD6 uniform tremble)
BASES = {('leduc', 0): 'results/quantal-logspace/E-quantal-log-1024/leduc-0/checkpoint.pt.gz',
         ('leduc', 42): 'results/quantal-logspace/E-quantal-log-1024/leduc-42/checkpoint.pt.gz',
         ('ld6', 0): 'results/ld6-nnue/E-uniform/ld6-0/checkpoint.pt.gz',
         ('ld6', 42): 'results/ld6-nnue/E-uniform/ld6-42/checkpoint.pt.gz'}


class FrozenNetwork:
    def __init__(self, path, playing=None):
        """path: a #64/#71 training checkpoint (game, setup, teacher state, network). playing: optionally an S7 state
        dict (gzip torch file) that replaces the network weights; the architecture and setup stay the checkpoint's."""
        torch.set_num_threads(1)
        with gzip.open(path, 'rb') as s:
            data = torch.load(s, weights_only=False)
        if playing is not None:
            with gzip.open(playing, 'rb') as s:
                data['playing'] = torch.load(s, weights_only=False)
        self.playing_path = None if playing is None else str(playing)
        self.path = str(path)
        self.cfg, self.setup_dict = data['cfg'], data['setup']
        run = NNUELoop(Experiment(**data['cfg']), Setup(**data['setup']))
        run.playing.load_state_dict(data['playing'])
        run.state = data['state']
        self.run = run
        self.game = game = run.game
        self.net = run.playing.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.name = data['cfg']['game']
        self.rounds = data['progress']['rounds']
        self.scale = float(game.scale)
        self.T, self.A = game.channels, game.width
        chance = game.chance
        self.type_mask = np.stack((chance.sum(2) > 0, chance.sum(1) > 0), axis=1)          # [N, 2, T]
        self.factors = getattr(game, 'chance_factors', None) if getattr(game, 'independent_chance', False) else None
        self.prefix = getattr(game, 'type_prefix', None)
        self.dense_rows = {(int(o), int(r)): i for i, (o, r) in enumerate(zip(game.row_obs, game.row_rank))}
        self.counts = game.game.counts
        self.subtrees = {}
        self.forwards = 0          # network forward calls
        self.states_evaluated = 0  # public states in those calls
        self.max_states = 0        # largest forward batch (inference workspace)
        self.seconds = 0.

    # ------------------------------------------------------------------------------------------ network access
    def parameters(self):
        return sum(p.numel() for p in self.net.parameters())

    def parameter_bytes(self):
        return sum(p.numel()*p.element_size() for p in self.net.parameters())

    def workspace_bytes(self, states):
        """Activation bytes of one forward over `states` public states (float64): two accumulators, the shared and
        strategic latents, the strategic input, belief logits/ranges, values and policy logits/probabilities."""
        net = self.net
        acc = net.transform_bias.numel()
        width = net.shared.out_features
        strategic_in = net.strategic.in_features
        per = 2*acc + 2*width + strategic_in + 4*self.T + 2*self.T + 4*self.T*self.A
        return int(states*per*8)

    @torch.no_grad()
    def forward(self, obs, ranges):
        """Network outputs at public states `obs` with range override `ranges` [n, 2, T] (normalized inside)."""
        t0 = perf_counter()
        obs = np.asarray(obs)
        g = self.game
        features = g.features.subset(torch.from_numpy(obs))
        if self.factors is not None:
            compat = tuple(torch.from_numpy(c[obs]) for c in self.factors)
        else:
            compat = torch.from_numpy(g.chance[obs])
        out = self.net(features, compat, torch.from_numpy(self.type_mask[obs]), torch.from_numpy(g.legal[obs]),
                       torch.from_numpy(np.ascontiguousarray(ranges)), need_joint=False)
        self.forwards += 1
        self.states_evaluated += len(obs)
        self.max_states = max(self.max_states, len(obs))
        self.seconds += perf_counter() - t0
        return out

    @torch.no_grad()
    def forward_all(self, ranges):
        """The training code path: one forward over every public state (the previous Python evaluator)."""
        g = self.game
        compat = tuple(torch.from_numpy(c) for c in self.factors) if self.factors is not None else torch.from_numpy(g.chance)
        return self.net(g.features, compat, torch.from_numpy(self.type_mask), torch.from_numpy(g.legal),
                        torch.from_numpy(ranges), need_joint=False)

    # ------------------------------------------------------------------------------------------ S1 contract
    def channel_ranges(self, boundary, range0, range1):
        r = np.zeros((2, self.T))
        for s, x in enumerate((range0, range1)):
            r[s, np.asarray(boundary[f'channels{s}'])] = x
        return r

    def values(self, boundary, requests):
        """Typed conditional values (v0, v1) for each request {observation, range0, range1}, native units."""
        if not requests:
            return []
        obs = [r['observation'] for r in requests]
        ranges = np.stack([self.channel_ranges(boundary[r['observation']], r['range0'], r['range1']) for r in requests])
        u = self.forward(obs, ranges)['values'].numpy()
        out = []
        for k, r in enumerate(requests):
            b = boundary[r['observation']]
            out.append(tuple(self.scale*u[k, s, np.asarray(b[f'channels{s}'])] for s in (0, 1)))
        return out

    # ------------------------------------------------------------------------------------------ reconstruction
    def subtree(self, obs):
        """Public states at or below obs, by depth level (public parent edges of the training chart)."""
        if obs not in self.subtrees:
            g = self.game
            inside = {obs}
            levels = [[obs]]
            for d in range(g.depth[obs] + 1, int(g.depth.max()) + 1):
                level = [int(o) for o in g.levels[d] if int(g.parent[o, 0]) in inside]
                if not level:
                    break
                inside.update(level)
                levels.append(level)
            self.subtrees[obs] = levels
        return self.subtrees[obs]

    def reconstruct(self, boundary, queries, rows_of, threshold=0.):
        """Continuation policy (local forest rows x width) and typed values per query, from the ranges alone.
        threshold > 0 (S7): action probabilities below it count as zero when own reaches are propagated (the returned
        policy is unchanged), so a public state the network's policy reaches only through softmax leakage gets the
        zero ranges a pure target would give it, as in the training rows."""
        g = self.game
        T, A = self.T, self.A
        reach, levels = {}, []
        for q in queries:
            o = q['observation']
            reach[o] = self.channel_ranges(boundary[o], q['range0'], q['range1'])
            for depth, level in enumerate(self.subtree(o)):
                while len(levels) <= depth:
                    levels.append([])
                levels[depth].extend(level)
        policy = {}
        values = {}
        for depth, level in enumerate(levels):
            for o in level:
                if o in reach:
                    continue
                prev, action = g.parent[o]
                r = np.empty((2, T))
                for s in (0, 1):
                    r[s] = reach[prev][s, self.prefix[o, s]] if self.prefix is not None else reach[prev][s]
                actor = g.seat[prev]
                parent_type = self.prefix[o, actor] if self.prefix is not None else np.arange(T)
                step = policy[prev][parent_type, action]
                r[actor] = r[actor]*(np.where(step < threshold, 0., step) if threshold > 0. else step)
                reach[o] = r
            ranges = np.stack([reach[o]*self.type_mask[o] for o in level])
            out = self.forward(level, ranges)
            pol = out['policy'].numpy()
            val = out['values'].numpy()
            for k, o in enumerate(level):
                policy[o] = pol[k, g.seat[o]]                    # [T, A] of the acting seat
                values[o] = val[k]
        results = []
        for q in queries:
            o = q['observation']
            rows = rows_of[q['state']]
            local = np.zeros((len(rows), A))
            for j, i in enumerate(rows):
                ro, rk = int(g.row_obs[i]), int(g.row_rank[i])
                local[j, :self.counts[i]] = policy[ro][rk, :self.counts[i]]
            b = boundary[o]
            v = tuple(self.scale*values[o][s, np.asarray(b[f'channels{s}'])] for s in (0, 1))
            results.append((local, v[0], v[1]))
        return results


class Provider:
    """The native search's neural provider: reconstructs on demand, counts calls; holds no state between calls."""

    def __init__(self, network, search, uniform=False):
        self.network = network
        self.boundary = {b['observation']: b for b in search.info()['boundary']}
        self.rows_of = [np.asarray(r) for r in search.continuation_rows()]
        self.uniform = uniform
        self.calls = 0
        self.queries = 0
        self.seconds = 0.

    def __call__(self, queries):
        t0 = perf_counter()
        self.calls += 1
        self.queries += len(queries)
        if self.uniform:   # zero rows normalize to uniform: a fresh solve's initial policy, bitwise
            out = [(np.zeros((len(self.rows_of[q['state']]), self.network.A)), np.zeros(len(q['range0'])),
                    np.zeros(len(q['range1']))) for q in queries]
        else:
            out = self.network.reconstruct(self.boundary, queries, self.rows_of)
        self.seconds += perf_counter() - t0
        return out
