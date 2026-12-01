"""Certified recursive search over rule-generated forests. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from negamix_block_cache import BlockBook
from negamix_boundary import digest
from negamix_direction_search import DirectionSearch
from negamix_implicit import ImplicitGame


class BlockAdapter:
    """Persist encoded paths only for entries to fixed continuation blocks."""

    def __init__(self, game, forest, layout):
        self.game = game
        self.forest = forest
        self.layout = layout

    def frontier(self, roots, nodes, kinds, source, destination, offsets, rival, hero):
        tree = self.layout.tree
        children, _, info, chance, payoff = tree[:5]
        cols, rows = np.empty(len(nodes), dtype=int), np.empty(len(nodes), dtype=int)
        rows[self.layout.roots], cols[self.layout.roots] = destination, source
        start = dict(zip(self.layout.roots, self.forest.roots))
        cutoffs = dict(self.layout.cutoffs)
        last_rival = {}
        frontier, tr, tc, td = [], [], [], []
        for h, kind in enumerate(kinds):
            if h in start:
                last_rival[h] = start[h].sequence[1 - hero]
            if kind == -3:
                frontier.append((cutoffs[h].path, cols[h], rows[h]))
            elif kind == -1:
                i, a = last_rival[h]
                tr.append(rival[i] + a if i >= 0 and rival[i] >= 0 else rows[h])
                tc.append(cols[h])
                td.append((2 * hero - 1) * chance[h] * payoff[h])
            else:
                for a, child in enumerate(children[h]):
                    if child < 0:
                        break
                    rows[child] = rows[h]
                    cols[child] = offsets[info[h]] + a if kind == hero else cols[h]
                    last_rival[child] = ((info[h], a) if kind == 1 - hero else last_rival[h])
        return frontier, tr, tc, td

    def public_key(self, path):
        return self.game.info_key(self.context(path).state)[0]

    def context(self, path):
        return self.game.decode(path)

    def finish(self):
        self.layout = self.forest = None

    def terminals(self, roots, policy, rival, hero):
        rows, cols, coeff = [], [], []
        depends = set()
        visited = self.game.generated_edges
        for path, x, y in roots:
            self.game.contribution(self.context(path), policy, hero, None, rival, x, y,
                                   1., rows, cols, coeff, depends)
        return rows, cols, coeff, list(depends), self.game.generated_edges - visited


class ImplicitSearch(DirectionSearch):
    def __init__(self, game, blueprint, *, directions=False, incremental=False, **kwargs):
        self.incremental = incremental
        self._layout_key = None
        self._layout = None
        self.books = {}
        self.book_work = dict(blocks_rebuilt=0, blocks_reused=0, updated_nodes=0)
        super().__init__(game, blueprint, directions=directions, **kwargs)

    def public_adapter(self, game):
        if not isinstance(game, ImplicitGame):
            raise TypeError('expected ImplicitGame')
        return game

    def layout(self, forest, depth):
        key = (forest.observation, depth)
        if key != self._layout_key:
            self._layout = self.public.layout(forest, depth)
            self._layout_key = key
            self.leaves.clear()
        return self._layout

    def generator_input(self, forest, depth):
        layout = self.layout(forest, depth)
        return layout.tree, layout.nodes, layout.kinds, layout.live, layout.roots

    def leaf_values(self, forest, depth, kinds):
        layout = self.layout(forest, depth)
        if not layout.cutoffs:
            return np.empty(0)
        values = np.zeros(len(kinds))
        for i, ctx in layout.cutoffs:
            values[i] = self.public.value(ctx, self.incumbent)
        return values

    def entry_sequences(self, forest):
        return self.public.entry_sequences(forest)

    def block_adapter(self, forest, layout):
        return BlockAdapter(self.public, forest, layout)

    def build_model(self, forest, layout, hero):
        if not self.incremental:
            return self.public.model(forest, layout.live, self.incumbent, hero), None

        def assemble(shape, hs, os, offsets, rival, fixed):
            nonlocal book
            book = BlockBook(adapter, forest, (None, layout.nodes, layout.kinds, layout.live),
                             shape, hs, os, offsets, rival, fixed, self.incumbent, hero, 'compact')
            return book.payoff

        book = None
        adapter = self.block_adapter(forest, layout)
        model = self.public.model(forest, layout.live, self.incumbent, hero, assemble)
        # Recompute from encoded frontier paths on update or eviction.
        adapter.finish()
        return model, book

    def model(self, forest, depth, hero):
        started = perf_counter()
        key = (forest.observation, depth, hero)
        previous = self.books.get(key)
        if previous is not None:
            model, book = previous
            if model.version == digest(self.incumbent[model.fixed_infos]):
                self.book_work['blocks_reused'] += len(book.blocks)
                return model, True, False, perf_counter() - started
            model = replace(model, payoff=book.update(self.incumbent), version=book.version)
        else:
            model, book = self.build_model(forest, self.layout(forest, depth), hero)
        if book is not None:
            self.books[key] = model, book
            for kind in self.book_work:
                self.book_work[kind] += book.last[kind]
        self.approx.pop(key, None)
        return model, False, previous is not None, perf_counter() - started

    def run(self, *args, **kwargs):
        try:
            return super().run(*args, **kwargs)
        finally:
            self.clear_transient()

    def clear_transient(self):
        self._layout_key = self._layout = None
        self.leaves.clear()
        self.approx.clear()

    @property
    def working_bytes(self):
        return super().working_bytes + sum(
            book.nbytes + sum(a.nbytes for a in vars(model).values() if isinstance(a, np.ndarray))
            for model, book in self.books.values())

