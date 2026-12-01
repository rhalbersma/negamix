"""Root-directed refinement with an independent full-depth lane. BSL-1.0."""

from dataclasses import dataclass

import numpy as np

from negamix_boundary import realization, response
from negamix_commitment import supports_at
from negamix_throughput import LocalSearch


@dataclass
class Work:
    leaf_edges: int = 0
    map_edges: int = 0


class RootSearch(LocalSearch):
    """Instrument exact work beyond nominal strategic lookahead."""

    def __init__(self, *args, **kwargs):
        self.work = Work()
        super().__init__(*args, **kwargs)

    def model(self, forest, depth, hero):
        before = self.public.generated_edges
        model, hit, invalid, seconds = super().model(forest, depth, hero)
        self.work.map_edges += self.public.generated_edges-before
        return model, hit, invalid, seconds

    def leaf_values(self, forest, depth, kinds):
        before = self.public.generated_edges
        leaf = super().leaf_values(forest, depth, kinds)
        self.work.leaf_edges += self.public.generated_edges-before
        return leaf


class Controller:
    """Budget selector. The pinned sequence LP is absent from this module."""

    def __init__(self, search, seat=0, stop=0., scouts=True):
        self.search = search
        self.game = search.public
        self.seat = seat
        self.root_rows = np.flatnonzero((self.game.groups[:, 0] == self.game.groups[0, 0])
                                        & (self.game.seats == seat))
        if not len(self.root_rows) or self.seat != self.game.seats[0]:
            raise ValueError('controller requires the initial acting seat')
        self.forest = search.forest_lookup(-1)
        self.scouts = scouts
        self.stop = stop
        self.round = 0
        self.full_effort = 0
        self.spatial = tuple([1]*self.game.counts[self.root_rows[0]])
        self.can_split = self.separate_public_branches()
        self.witness = search.incumbent.copy()
        br = self.game.best_responses(self.witness)
        self.upper, self.lower = float(br[seat]), float(-br[1-seat])
        self.full = self.witness.copy()
        self.guess = {}
        self.proxy = None
        self.sensitivity = np.ones(len(self.spatial))
        if self.scouts and not self.done:
            self.prepare_scout()

    @property
    def bound(self):
        return max(0., self.upper-self.lower)

    @property
    def done(self):
        return self.stop > 0. and self.bound <= self.stop

    def separate_public_branches(self):
        decision = self.game.forest(int(self.game.groups[0, 0]))
        for context in decision.roots:
            keys = [state.public for _, state in self.game.edges(context)]
            if len(set(keys)) != len(keys):
                return False
        return True

    def prepare_scout(self):
        # Select a pooled best reply at the incumbent, then keep only its
        # root action coefficients. The exact map remains disposable.
        boundary, model, *_ = self.search.inherit(self.forest, 1, self.seat)
        x = realization(self.game, model, self.witness, boundary.reach)
        _, _, reply = response(self.game, model, x)
        gradients = np.asarray(supports_at(self.game, model, reply).sum(axis=0)).ravel()
        strengths = np.zeros(len(self.spatial))
        self.proxy = np.zeros((len(self.root_rows), self.game.width))
        for row, i in enumerate(self.root_rows):
            offset = model.hero_offsets[i]
            n = self.game.counts[i]
            score = gradients[offset:offset+n]
            self.proxy[row, :n] = score
            strengths[:n] += np.abs(score-np.dot(self.witness[i, :n], score))
        normalizer = max(float(strengths.max()), 1e-14)
        self.sensitivity = .1+strengths/normalizer
        self.guess['learn'] = max(1e-9, self.bound)
        self.guess['expand'] = max(1e-9, self.bound)

    def estimate(self, p):
        if self.proxy is None:
            return 0.
        return -float(np.sum(self.proxy*p[self.root_rows]))


    def choose(self, mode, increment):
        if mode=='uniform-full':
            return None, 'full'
        if mode=='uniform-two':
            return 2, 'learn'
        if mode=='spatial-only':
            return min(4, self.round), 'expand'
        if mode=='strategic-only':
            return 1, 'learn'
        # Give full, persistent CFR an unbounded subsequence of the budget.
        # One block in every three belongs to the full-depth lane.
        if self.round >= 3 and self.round % 3 == 0:
            return None, 'full'
        if not self.can_split:
            return 2, 'learn'
        candidates = [(self.spatial, 'learn', self.guess.get('learn', self.bound) /
                       (1.+increment*sum(self.spatial)))]
        for a, d in enumerate(self.spatial):
            if d >= 4:
                continue
            trial = list(self.spatial)
            trial[a] += 1
            urgency = self.guess.get('expand', self.bound)*self.sensitivity[a]/d
            cost = 1.+increment*sum(trial)
            candidates.append((tuple(trial), 'expand', urgency/cost))
        depth, action, _ = max(candidates, key=lambda x:x[2])
        self.spatial = depth
        return depth, action

    def step(self, increment, mode='adaptive'):
        self.round += 1
        if mode=='adaptive' and self.done:
            return dict(action='stop', depth=0, iterations=0, full_effort=self.full_effort,
                        proxy_delta=0., bound=self.bound, witness_lower=self.lower,
                        equilibrium_upper=self.upper,
                        scout_skip=False, prefix_histories=0)
        search = self.search
        depth, action = self.choose(mode, increment)
        budget = 1 if mode=='spatial-only' else increment
        old_pred = self.estimate(search.incumbent)
        proposal, counts = search.generator(self.forest, depth, budget)
        new_pred = self.estimate(proposal)
        scouted = new_pred-old_pred
        unchanged = np.array_equal(proposal[self.root_rows], search.incumbent[self.root_rows])
        # Only the experimental selective lane can skip an unhelpful offer.
        # Full CFR never depends on this surrogate or on spatial pruning.
        skip = (mode=='adaptive' and action!='full' and self.scouts and
                (unchanged or scouted < -1e-9))
        if action=='full':
            self.full_effort += budget
            self.full = proposal.copy()
        if not skip:
            _, hero = search.replace(self.forest, depth, self.seat, proposal)
            _, foe = search.replace(self.forest, depth, 1-self.seat, proposal)
            lower = -float(sum(hero['certified']))
            upper = float(sum(foe['certified']))
            # The previous complete witness remains eligible. Store a complete
            # copy whenever adopting a higher certified security lower bound.
            if lower >= self.lower:
                self.lower = lower
                self.witness = search.incumbent.copy()
            self.upper = min(self.upper, upper)
        if action in ('learn', 'expand'):
            estimate = max(scouted, 1e-10)
            self.guess[action] = .5*self.guess.get(action, estimate)+.5*estimate
        return dict(action=action, depth=depth, iterations=budget, full_effort=self.full_effort,
                    proxy_delta=scouted, bound=self.bound, witness_lower=self.lower,
                    equilibrium_upper=self.upper,
                    scout_skip=skip, prefix_histories=counts['private_histories'],
                    prefix_passes=counts['prefix_passes'])

