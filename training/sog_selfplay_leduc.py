"""Small neural SoG loop with an exact query teacher. SPDX-License-Identifier: BSL-1.0."""

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from published_sog_leduc import StudentOfGames, Work
from recursive_depth import PokerAdapter
from recursive_leaf_oracle import ContinuationLP
from sog_value_inference import normalized_factors


class CVPN(nn.Module):
    def __init__(self, observations, width=64):
        super().__init__()
        self.observation = nn.Embedding(observations, width)
        self.ranges = nn.Linear(6, width)
        self.hidden = nn.Linear(width, width)
        self.head = nn.Linear(width, 15)
        nn.init.normal_(self.observation.weight, std=.12)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.double()

    def forward(self, obs, factors):
        a = F.relu(self.observation(obs)+self.ranges(factors.reshape(-1, 6)))
        return self.head(F.relu(self.hidden(a)))

    def frozen(self):
        def array(x):
            return np.ascontiguousarray(x.detach().numpy().copy())
        return (array(self.observation.weight+self.ranges.bias), array(self.ranges.weight),
                array(self.hidden.weight), array(self.hidden.bias),
                array(self.head.weight), array(self.head.bias))


def root_factors(chart, o, reach):
    factors = np.zeros((2, 3))
    roots = chart.roots[o]
    for seat in (0, 1):
        factors[seat, chart.types[roots, seat]] = reach[:, seat]
    return normalized_factors(factors)


@dataclass
class TrainingWork:
    samples: int = 0
    teacher_calls: int = 0
    teacher_visits: int = 0
    steps: int = 0
    teacher_rounds: int = 0


class Learner:
    def __init__(self, chart, seed, *, lr, batch, steps, width, teacher_rounds, caps, optimizer='simultaneous-rm+', net_factory=None):
        self.chart = chart
        self.caps = caps
        self.strategic_optimizer = optimizer
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.net = CVPN(len(chart.nodes), width) if net_factory is None else net_factory()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.values = deque(maxlen=20_000)
        self.policies = deque(maxlen=20_000)
        self.batch, self.steps = batch, steps
        self.graph = PokerAdapter('leduc')
        self.models = {}
        self.teacher_rounds = teacher_rounds
        self.teacher = StudentOfGames(chart, chart.uniform) if teacher_rounds else None
        self.training = TrainingWork()
        self.search = Work()

    def value_target(self, o, factors):
        if self.teacher is not None:
            c = self.chart
            roots = c.roots[o]
            entry = np.column_stack([factors[s, c.types[roots, s]] for s in (0, 1)])
            result = self.teacher.solve(o, entry, None, 0, self.teacher_rounds, 0, growing=False)
            self.training.teacher_visits += result[4]
            self.training.teacher_rounds += self.teacher_rounds
            target, supported = np.zeros((2, 3)), np.zeros((2, 3), dtype=bool)
            for s in (0, 1):
                mass = c.chance[roots]*entry[:, 1-s]
                denom = np.bincount(c.types[roots, s], weights=mass, minlength=3)
                numerator = np.bincount(c.types[roots, s], weights=mass*result[1][s, roots], minlength=3)
                supported[s] = denom > 0.
                np.divide(numerator, denom, out=target[s], where=supported[s])
        else:
            if o not in self.models:
                roots = self.graph.game.forest(o).roots
                chart = self.chart
                np.testing.assert_array_equal([r.state.cards for r in roots], chart.types[chart.roots[o]])
                np.testing.assert_array_equal([r.chance for r in roots], chart.chance[chart.roots[o]])
                self.models[o] = ContinuationLP(self.graph, roots)
                self.training.teacher_visits += self.models[o].visits
            model = self.models[o]
            entry = np.asarray([[factors[s, r.state.cards[s]] for s in (0, 1)] for r in model.roots])
            result = model.solve(entry)
            self.training.teacher_calls += result.lp_calls
            target, supported = np.zeros((2, 3)), np.zeros((2, 3), dtype=bool)
            for seat in (0, 1):
                for (rank, _), i in model.types[seat].items():
                    if result.mass[seat][i] > 0.:
                        target[seat, rank] = result.deviation[seat][i]/result.mass[seat][i]
                        supported[seat, rank] = True
        self.values.append((o, factors, target, supported))
        self.training.samples += 1

    def make_actor(self):
        return StudentOfGames(self.chart, self.chart.uniform, model=self.net.frozen(),
                              caps=self.caps, optimizer=self.strategic_optimizer)

    def episode(self, simulations, *, explore=.1):
        c = self.chart
        tree = c.game.data
        children, actors, info, chance = tree[:4]
        pbs = c.first
        roots = c.roots[pbs]
        h = int(self.rng.choice(roots, p=chance[roots]/chance[roots].sum()))
        summaries = [(np.ones((len(roots), 2)), None) for _ in range(2)]
        agent = self.make_actor()
        value_queries = []
        while actors[h] >= 0:
            o = c.layout.observation[h]
            turn = actors[h]
            outputs = []
            for hero in (0, 1):
                reach, cap = summaries[hero]
                out = agent.solve(o, reach, cap, hero, simulations,
                                  int(self.rng.integers(2**30)), record=hero == turn)
                outputs.append(out)
                self.search.add(out)
            chosen = outputs[turn]
            p = chosen[0]
            self.policies.append((o, root_factors(c, o, chosen[2][c.roots[o]]),
                                  p[c.nodes[o]].copy()))
            if chosen[8] >= 0:
                value_queries.append((chosen[8], chosen[9]))
            i = info[h]
            n = c.game.counts[i]
            move = int(self.rng.choice(n, p=(1.-explore)*p[i, :n]+explore/n))
            h = children[h, move]
            while actors[h] == -2:
                alternatives = children[h][children[h] >= 0]
                h = int(self.rng.choice(alternatives, p=chance[alternatives]/chance[alternatives].sum()))
            if actors[h] < 0:
                break
            nxt = c.layout.observation[h]
            summaries = [agent.handoff(out, nxt, hero) for hero, out in enumerate(outputs)]
        for o, factors in value_queries:
            self.value_target(o, factors)
        self.fit()

    def pick(self, replay):
        n = min(len(replay), self.batch)
        entries = [replay[int(i)] for i in self.rng.integers(len(replay), size=n)]
        return [torch.from_numpy(np.asarray(column)) for column in zip(*entries)]

    def fit(self):
        if not self.values or not self.policies:
            return
        for _ in range(self.steps):
            obs, factors, target, mask = self.pick(self.values)
            prediction = self.net(obs, factors)[:, :6].reshape(-1, 2, 3)
            value_error = F.huber_loss(prediction[mask], target[mask]) if mask.any() else prediction.sum()*0.
            obs_p, factors_p, target_p = self.pick(self.policies)
            logits = self.net(obs_p, factors_p)[:, 6:].reshape(-1, 3, 3)
            sizes = self.chart.game.counts[self.chart.nodes[obs_p.numpy(), 0]]
            legal = torch.arange(3)[None, None, :] < torch.from_numpy(sizes)[:, None, None]
            logp = logits.masked_fill(~legal, -torch.inf).log_softmax(-1).masked_fill(~legal, 0.)
            cross_entropy = -(target_p*logp).sum(-1).mean()
            self.optimizer.zero_grad(set_to_none=True)
            (value_error+.1*cross_entropy).backward()
            self.optimizer.step()
            self.training.steps += 1
