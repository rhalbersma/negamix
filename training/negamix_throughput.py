"""Topology-free locality experiments. SPDX-License-Identifier: BSL-1.0."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import asdict

import numpy as np

from negamix_commitment import ROUNDING
from negamix_directions import blocked_ray, coordinated
from negamix_implicit import Forest, ImplicitGame
from negamix_implicit_search import BlockAdapter
from negamix_transposition import BoundedSearch, StrategicTable


class LocalGame(ImplicitGame):
    """Reuse the already-compatible parent contexts during a nested pass."""

    def __init__(self, source):
        super().__init__(source)
        self._paths = sorted(self.paths)
        self._ranks = np.asarray([bisect_left(self._paths, self.paths[i])
                                  for i in self.groups[:, 0]])

    def _inside(self, target):
        start = bisect_left(self._paths, target)
        stop = bisect_left(self._paths, target + (2**31,))
        return np.flatnonzero((self._ranks >= start) & (self._ranks < stop))

    def forest(self, observation):
        if observation == -1:
            return Forest(-1, (self.root,), np.arange(len(self.counts)))
        if not 0 <= observation < len(self.paths):
            raise ValueError('unknown public boundary')
        target = self.paths[observation]
        roots = []

        def replay(ctx):
            if ctx.state.public == target and ctx.state.actor >= 0:
                roots.append(ctx)
                return
            for a, edge in enumerate(self.edges(ctx)):
                state = edge[1]
                if state.actor != -1 and state.public == target[:len(state.public)]:
                    replay(self.child(ctx, a, edge))

        replay(self.root)
        return Forest(observation, tuple(roots), self._inside(self.paths[observation]))

    def successors(self, forest, accept=None):
        grouped = defaultdict(list)

        def feed(ctx):
            if ctx.state.actor >= 0:
                observation = int(self.groups[self.info(ctx), 0])
                if observation != forest.observation:
                    grouped[observation].append(ctx)
            elif ctx.state.actor == -2:
                for child in self.children(ctx):
                    feed(child)

        for root in forest.roots:
            if root.state.actor == -2:
                feed(root)
            else:
                for child in self.children(root):
                    feed(child)
        for observation, roots in sorted(grouped.items()):
            child = Forest(observation, tuple(roots), self._inside(self.paths[observation]))
            # This closure check compares against the root information sets,
            # including all zero-reach compatible physical contexts.
            present = np.bincount([self.info(c) for c in roots], minlength=len(self.counts))
            live = present > 0
            expected = self.groups[:, 0] == observation
            if not np.array_equal(live, expected) or np.any(present[live] != self.occurrences[live]):
                raise ValueError('derived child would split an information set')
            yield child if accept is None else accept(child)


class ObservedTable(StrategicTable):
    """Exact offline reference trace. Never used to make search decisions."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = set()
        self.base = defaultdict(set)
        self.why = {}
        self.categories = defaultdict(int)

    def get(self, key, default=None):
        present = key in self.values
        family, value = key
        scope = value[0] if isinstance(value, tuple) else value
        # A related observation at a different depth/seat is explicitly
        # incompatible. It is also a first access to this full semantic key.
        family_key = family, scope
        if key not in self.seen:
            reason = 'key_mismatch' if self.base[family_key] else 'compulsory'
        else:
            reason = self.why.get(key, 'other')
        self.base[family_key].add(key)
        self.seen.add(key)
        self.categories[(family, 'hit' if present else reason)] += 1
        return super().get(key, default)

    def put(self, key, value):
        old = self.stats.copy()
        super().put(key, value)
        if key not in self.values:
            why = 'disabled' if self.capacity == 0 else 'capacity_oversize'
            self.why[key] = why
        if self.stats['evictions'] > old['evictions']:
            # Automatic eviction invokes remove. Other removes are marked below.
            self.categories[(key[0], 'admission_evictions')] += (
                self.stats['evictions'] - old['evictions'])

    def remove(self, key, default=None):
        if key in self.values:
            self.why[key] = 'capacity'
        return super().remove(key, default)

    def clear(self, category=None):
        removed = [key for key in self.values if category is None or key[0] == category]
        super().clear(category)
        self.why.update((key, 'explicit_clear') for key in removed)


class FrontierAdapter(BlockAdapter):
    def __init__(self, game, forest, layout):
        super().__init__(game, forest, layout)
        self.contexts = {ctx.path: ctx for _, ctx in layout.cutoffs}

    def context(self, path):
        return self.contexts[path] if self.contexts is not None else super().context(path)

    def finish(self):
        super().finish()
        self.contexts = None


class LocalSearch(BoundedSearch):
    def __init__(self, *args, observe=False, projected_first=None, **kwargs):
        self.projected_first = projected_first
        super().__init__(*args, **kwargs)
        if observe:
            self.table = ObservedTable(self.table.capacity, self.table.policy, self.table.shared)
            for attr, tag in (('forests', 'forest'), ('prefixes', 'layout'),
                              ('responses', 'response'), ('leaves', 'leaves'), ('approx', 'scout')):
                setattr(self, attr, self.table.slot(tag))

    def block_adapter(self, forest, layout):
        return FrontierAdapter(self.public, forest, layout)

    def child_forests(self, forest):
        return self.public.successors(forest, self.accept_child)

    def accept_child(self, forest):
        cached = self.forests.get(forest.observation)
        if cached is not None:
            return cached
        self.forests[forest.observation] = forest
        return forest

    def refine_candidate(self, model, boundary, candidate):
        if self.projected_first is None:
            return super().refine_candidate(model, boundary, candidate)
        if not self.directions or self.perfect or not len(model.hero_infos):
            return candidate, {}
        if not blocked_ray(self.public, model, self.incumbent, candidate, boundary):
            return candidate, {'projected_trial': 0}
        p, values, trial = coordinated(self.public, model, self.incumbent, candidate,
                                       boundary, method='projected')
        gain = float(boundary.caps.sum() - values.sum())
        stats = dict(projected_trial=1, projected_gain=gain,
                     projected_seconds=trial.seconds, projected_responses=trial.responses)
        if gain > max(self.projected_first, ROUNDING):
            return p, dict(stats, projected_accept=1)
        p, _, work = coordinated(self.public, model, self.incumbent, candidate, boundary)
        return p, dict(stats, **{f'direction_{k}': v for k, v in asdict(work).items()})

