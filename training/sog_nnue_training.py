"""Train W64 NNUE on SoG's actor and finite-teacher queries. SPDX-License-Identifier: BSL-1.0."""

import numpy as np
import torch
from torch.nn import functional as F

from belief_bootstrap_game import Benchmark
from negamix_nnue import NegamixNNUE
from published_sog_leduc import StudentOfGames
from sog_native_frontier import NativeFrontierSoG
from sog_native_deploy import NativeSoG
from sog_nnue_boundary import compile_nnue, public_inputs
from sog_procedural import ProceduralLeduc
from sog_selfplay_leduc import Learner


class Actor:
    """Bridge the procedural solver's decision coordinates to the established training actor."""

    caps = 'iterate'

    def __init__(self, chart, solver, forests, histories, rows):
        self.chart, self.solver = chart, solver
        self.forests, self.histories, self.rows = forests, histories, rows

    def solve(self, o, reach, cap, hero, budget, seed, *, record=False):
        result = self.solver.solve(self.forests[o], reach, cap, hero, budget, seed, record=record)
        readout = ((key, factors, result.cap_terms[key]) for key, (state, factors) in result.reached.items()
                   if state.state.actor >= 0)
        return self.episode_output(result.policy, vars(result.work), readout, result.query)

    def episode_output(self, policy, work, readout, query):
        n = len(self.chart.types)
        entry = np.zeros((n, 2))
        seen = np.zeros(n, dtype=bool)
        terms = np.zeros(n)
        for key, factors, term in readout:
            h = self.histories[key]
            seen[h], entry[h], terms[h] = True, factors, term
        o, factors = (-1, None) if query is None else query
        if factors is not None:
            factors = np.asarray(factors).reshape(2, 3)
        return (policy[self.rows], None, entry, seen, work['history_visits'], 0,
                work['expansion_visits'], work['boundary_queries'], o, factors, terms,
                work['action_updates'], work['backup_passes'])

    def handoff(self, out, child, hero):
        return StudentOfGames.handoff(self, out, child, hero)


class NativeActor(Actor):
    def solve(self, o, reach, cap, hero, budget, seed, *, record=False):
        policy, work, histories, query, handoffs = self.solver.resolve(
            self.forests[o], reach, cap, hero, budget, seed, record=record)
        return (*self.episode_output(policy, work, histories, query), handoffs)

    def handoff(self, out, child, hero):
        entry, cap = out[13][child]
        return np.asarray(entry), np.asarray(cap)


class LeducNNUEInputs:
    def __init__(self, chart):
        self.procedural = ProceduralLeduc()
        self.game = game = Benchmark('leduc')
        self.observations = public_inputs(game, self.procedural)
        self.rows = np.array([self.procedural.game.indices[tuple(row)] for row in chart.game.groups])
        self.forests, self.histories = [], {}
        for o, ordered in enumerate(chart.roots):
            roots = self.procedural.game.forest(o).roots
            np.testing.assert_array_equal([r.state.cards for r in roots], chart.types[ordered])
            np.testing.assert_array_equal([r.chance for r in roots], chart.chance[ordered])
            self.forests.append(roots)
            self.histories.update((r.path, int(h)) for r, h in zip(roots, ordered, strict=True))
        self.legal = torch.from_numpy(game.legal)
        self.chance = torch.from_numpy(game.chance)
        self.possible = torch.stack((self.chance.sum(2) > 0, self.chance.sum(1) > 0), dim=1)

    def network(self):
        return NegamixNNUE(len(self.game.features.vocabulary), 3, 3).double()

    def solver(self, net):
        native = compile_nnue(net, self.observations, self.game.scale)
        return NativeFrontierSoG(self.procedural, None, predictor=native)

    def forward(self, net, obs, factors):
        return net(self.game.features.subset(obs), self.chance[obs], self.possible[obs],
                   self.legal[obs], ranges=factors)


class SoGNNUE(Learner):
    def __init__(self, chart, seed, **kwargs):
        self.inputs = LeducNNUEInputs(chart)
        super().__init__(chart, seed, width=64, caps='iterate', optimizer='pdcfr+',
                         net_factory=lambda: self.inputs.network().initialize(seed), **kwargs)

    def make_actor(self):
        x = self.inputs
        network = compile_nnue(self.net, x.observations, x.game.scale)
        return NativeActor(self.chart, NativeSoG(network), x.forests, x.histories, x.rows)

    def fit(self):
        if not self.values or not self.policies:
            return
        x = self.inputs
        for _ in range(self.steps):
            obs, factors, target, mask = self.pick(self.values)
            prediction = x.forward(self.net, obs, factors)['values']*x.game.scale
            value_error = F.huber_loss(prediction[mask], target[mask]) if mask.any() else prediction.sum()*0.
            obs, factors, target = self.pick(self.policies)
            output = x.forward(self.net, obs, factors)['policy_logits']
            seat = torch.from_numpy(x.game.seat[obs.numpy()])
            logits = output[torch.arange(len(obs)), seat]
            legal = x.legal[obs, None, :]
            logp = logits.masked_fill(~legal, -torch.inf).log_softmax(-1).masked_fill(~legal, 0.)
            cross_entropy = -(target*logp).sum(-1).mean()
            self.optimizer.zero_grad(set_to_none=True)
            (value_error+.1*cross_entropy).backward()
            self.optimizer.step()
            self.training.steps += 1
