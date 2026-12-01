"""Reversible traversal scratch control. SPDX-License-Identifier: BSL-1.0."""

from statistics import median

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import policy
from negamix_throughput import LocalGame, LocalSearch
from negamix_transposition import BoundedSearch
from run_negamix_implicit import measure


def scratch_value(game, p):
    """Reuse a two-seat sequence cursor and restore it after each decision."""
    seq = [(-1, -1), (-1, -1)]
    terminal_checksum = 0.
    terminal_mass = 0.
    count = 0

    def go(state, chance, weight, identity):
        nonlocal terminal_checksum, terminal_mass, count
        count += 1
        actor = state.actor
        if actor == -1:
            terminal_mass += chance * weight
            terminal_checksum += chance * weight * state.payoff / game.rules.units
            return
        i = game.indices[game.info_key(state)] if actor >= 0 else -1
        previous = seq[actor] if actor >= 0 else None
        for a, (prob, child) in enumerate(game.rules.edges(state)):
            if actor >= 0:
                seq[actor] = i, a
                go(child, chance, weight*p[i, a], identity*16+a+1)
            else:
                go(child, chance*prob, weight, identity*16+a+1)
        if actor >= 0:
            seq[actor] = previous

    go(game.root.state, 1., 1., 0)
    return terminal_checksum, terminal_mass, count


def main():
    game = LocalGame('leduc')
    explicit = load_game('leduc')
    p = policy(np.random.default_rng(42).random((len(game.counts), game.width)), game.counts)
    result, mass, nodes = scratch_value(game, p)
    np.testing.assert_allclose(result, game.value(game.root, p), atol=2e-14)
    np.testing.assert_allclose(mass, 1., atol=2e-14)
    assert nodes == len(explicit.data[1])
    for name, f in (('immutable', lambda: game.value(game.root, p)),
                    ('undo-cursor', lambda: scratch_value(game, p))):
        print(name, nodes, median(measure(f)[1] for _ in range(50)))
    for kind in (BoundedSearch, LocalSearch):
        times, edges = [], []
        for run in range(21):
            search = kind(game, p, incremental=True, trace_limit=0)
            before = game.generated_edges
            _, elapsed = measure(lambda: search.run(2, 4, nested=False))
            if run:
                times.append(elapsed)
                edges.append(game.generated_edges-before)
        print(kind.__name__, median(edges), median(times))


if __name__ == '__main__':
    main()

