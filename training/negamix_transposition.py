"""Bound disposable exact-search computation by bytes. SPDX-License-Identifier: BSL-1.0."""

from collections import OrderedDict, deque
from dataclasses import fields, is_dataclass, replace
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import issparse

from negamix_block_cache import BlockBook
from negamix_boundary import digest
from negamix_implicit_search import BlockAdapter, ImplicitSearch


def retained_bytes(value, shared=(), include=None):
    """Charge the retained object graph once per entry, without the game."""
    seen = {id(v) for v in shared}

    def size(obj):
        identity = id(obj)
        if identity in seen:
            return 0
        seen.add(identity)
        measured = sys.getsizeof(obj)
        if isinstance(obj, np.ndarray):
            return measured + (size(obj.base) if obj.base is not None else 0)
        if isinstance(obj, dict):
            return measured + sum(size(k) + size(v) for k, v in obj.items())
        if isinstance(obj, (tuple, list, set, frozenset, deque)):
            return measured + sum(map(size, obj))
        if issparse(obj):
            return measured + size(vars(obj))
        if isinstance(obj, BlockAdapter):
            # The rule engine and strategic schema are shared by all entries.
            if obj.layout is not None or obj.forest is not None:
                raise ValueError('a continuation book must release its construction prefix')
            return measured + size(vars(obj))
        if is_dataclass(obj):
            value_dict = getattr(obj, '__dict__', None)
            return measured + (size(value_dict) if value_dict is not None else
                               sum(size(getattr(obj, f.name)) for f in fields(obj)))
        if include is not None and isinstance(obj, include):
            return measured + size(vars(obj))
        return measured

    return size(value)


class StrategicTable:
    """An LRU/FIFO bound on retained cache entries, with zero-cache support."""

    def __init__(self, capacity, policy, shared=()):
        if not isinstance(capacity, int) or capacity < 0:
            raise ValueError('cache capacity must be a nonnegative byte count')
        if policy not in ('lru', 'fifo'):
            raise ValueError('unknown cache policy')
        self.capacity = capacity
        self.policy = policy
        self.shared = shared
        self.used = 0
        self.high_water = 0
        self.values = OrderedDict()
        self.stats = dict(hits=0, misses=0, evictions=0, oversize=0, invalidations=0)

    def get(self, key, default=None):
        value = self.values.get(key)
        if value is None:
            self.stats['misses'] += 1
            return default
        self.stats['hits'] += 1
        if self.policy == 'lru':
            self.values.move_to_end(key)
        return value[0]

    def remove(self, key, default=None):
        record = self.values.pop(key, None)
        if record is None:
            return default
        value, charge = record
        self.used -= charge
        return value

    def put(self, key, value):
        self.remove(key)
        if self.capacity == 0:
            return
        # Include the cache key, record and a conservative ordered-index charge.
        charge = retained_bytes((key, value), self.shared, include=BlockBook) + 128
        if charge > self.capacity:
            self.stats['oversize'] += 1
            return
        while self.used + charge > self.capacity:
            self.remove(next(iter(self.values)))
            self.stats['evictions'] += 1
        self.values[key] = value, charge
        self.used += charge
        self.high_water = max(self.used, self.high_water)

    def clear(self, category=None):
        for key in tuple(self.values):
            if category is None or key[0] == category:
                self.remove(key)

    def slot(self, category):
        return CacheSlot(self, category)


class CacheSlot:
    def __init__(self, table, category):
        self.table = table
        self.category = category

    def get(self, key, default=None):
        return self.table.get((self.category, key), default)

    def __setitem__(self, key, value):
        self.table.put((self.category, key), value)

    def pop(self, key, default=None):
        return self.table.remove((self.category, key), default)

    def clear(self):
        self.table.clear(self.category)


class BoundedSearch(ImplicitSearch):
    def __init__(self, game, blueprint, *, capacity=0, policy='lru', trace_limit=256,
                 **kwargs):
        if not isinstance(trace_limit, int) or trace_limit < 0:
            raise ValueError('trace length must be a nonnegative integer')
        super().__init__(game, blueprint, **kwargs)
        self.table = StrategicTable(capacity, policy, shared=(
            game, game.parent_seq, game.seats, game.counts))
        self.forests = self.table.slot('forest')
        self.prefixes = self.table.slot('layout')
        self.responses = self.table.slot('response')
        self.leaves = self.table.slot('leaves')
        self.approx = self.table.slot('scout')
        self.log = deque(maxlen=trace_limit)

    def forest_lookup(self, observation):
        found = self.forests.get(observation)
        if found is None:
            found = self.public.forest(observation)
            self.forests[observation] = found
        return found

    def child_forests(self, forest):
        return self.public.successors(forest, self.forest_lookup)

    def layout(self, forest, depth):
        key = (forest.observation, depth)
        if key != self._layout_key:
            self._layout = self.prefixes.get(key)
            if self._layout is None:
                self._layout = self.public.layout(forest, depth)
                self.prefixes[key] = self._layout
            self._layout_key = key
        return self._layout

    def model(self, forest, depth, hero):
        started = perf_counter()
        key = (forest.observation, depth, hero)
        previous = self.responses.get(key)
        if previous is not None:
            model, book = previous
            if model.version == digest(self.incumbent[model.fixed_infos]):
                if book is not None:
                    self.book_work['blocks_reused'] += len(book.blocks)
                return model, True, False, perf_counter() - started
            self.table.stats['invalidations'] += 1
            self.responses.pop(key)
        else:
            book = None
        if book is None:
            model, book = self.build_model(forest, self.layout(forest, depth), hero)
        else:
            model = replace(model, payoff=book.update(self.incumbent), version=book.version)
        if book is not None:
            for kind in self.book_work:
                self.book_work[kind] += book.last[kind]
        self.responses[key] = (model, book)
        self.approx.pop(key, None)
        return model, False, previous is not None, perf_counter() - started

    def clear_transient(self):
        self._layout_key = self._layout = None

    def discard_computation(self):
        self.table.clear()
        self.clear_transient()

    def approximation_array_bytes(self):
        return 0  # Accounted for by the bounded table.

    def leaf_array_bytes(self):
        return 0  # Accounted for by the bounded table.

    @property
    def working_bytes(self):
        return super().working_bytes + self.table.used

