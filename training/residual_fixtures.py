"""Reproducible, one-sided Leduc damage and exact offline labels. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np

from generic_neural_tree import best_responses, forward
from nnue_recovery_ivey import response_policy, value


TARGET = 1e-3
FAMILIES = ('local', 'private-type', 'root', 'descendant', 'subtree', 'rare-blunder',
            'distributed', 'coupled')


@dataclass(frozen=True)
class Damage:
    policy: np.ndarray
    labels: dict


def profile_score(game, p):
    b = best_responses(p, game.tree)
    return float(b.sum() / 2), b


def toward(p, rows, moves, level):
    trial = p.copy()
    trial[rows] *= 1. - level
    trial[rows, moves] += level
    return trial


def calibrate(game, p, rows, actions, target=TARGET):
    # Interpolation at several dependent rows need not be monotone. Find the
    # first sampled bracket in the allowed range, then bisect that bracket.
    previous = 0.
    ceiling = 0.
    for x in np.linspace(1/16, 1., 16):
        v = profile_score(game, toward(p, rows, actions, x))[0]
        ceiling = max(ceiling, v)
        if v >= target:
            for _ in range(34):
                mid = (x + previous) / 2
                if profile_score(game, toward(p, rows, actions, mid))[0] < target:
                    previous = mid
                else:
                    x = mid
            return float(x), ceiling
        previous = x
    return None, ceiling


def candidate_rows(game, p, family, seat, rng):
    g = game.game
    own = np.flatnonzero(g.seats == seat)
    obs, rank = game.row_obs, game.row_rank
    root_obs = obs[own[0]]
    root = own[obs[own] == root_obs]
    child = own[obs[own] != root_obs]
    parent = g.data[7][:, 0]
    reach = forward(p, game.tree)
    info = game.tree[2]
    decision = info >= 0
    full_mass = np.bincount(info[decision], weights=(game.tree[3]*reach.prod(1))[decision],
                            minlength=len(p))
    if family == 'root':
        return root
    if family == 'descendant':
        return rng.choice(child if len(child) else own, 1)
    if family == 'private-type':
        k = rng.choice(rank[own])
        return rng.choice(own[rank[own] == k], 1)
    if family == 'local':
        return rng.choice(own, 1)
    if family == 'distributed':
        return rng.choice(own, min(32, len(own)), replace=False)
    if family == 'coupled':
        if not len(child):
            return own
        ix = int(rng.choice(child[parent[child] >= 0]))
        return np.array([parent[ix], ix])
    if family == 'rare-blunder':
        live = child[full_mass[child] > 1e-6]
        if not len(live):
            return rng.choice(own,1)
        rare = live[np.argsort(full_mass[live], kind='stable')[:max(1, len(live)//4)]]
        return rng.choice(rare, 1)
    # Pool both revealed and unrevealed private types sharing a public subtree.
    candidates = obs[child[game.depth[obs[child]] < game.depth.max()]]
    if not len(candidates):
        return root
    present = int(rng.choice(candidates))
    within = {present}
    for o in np.argsort(game.depth):
        if game.parent[o,0] in within:
            within.add(int(o))
    return own[np.isin(obs[own], list(within))]


def make_damage(game, p, family, seed, seat, location):
    rng = np.random.default_rng(np.random.SeedSequence([seed, seat, location, FAMILIES.index(family)]))
    rows = candidate_rows(game, p, family, seat, rng)
    own_available = game.game.counts
    moves = np.zeros(len(rows), dtype=int)
    for k,i in enumerate(rows):
        if family in ('distributed','coupled'):
            moves[k] = rng.integers(own_available[i])
        else:
            # Offline choice only. The actual solver never receives these data.
            moves[k] = max(range(own_available[i]), key=lambda a:
                profile_score(game, toward(p, np.array([i]), np.array([a]), 1.))[0])
    level, ceiling = calibrate(game, p, rows, moves)
    meta = dict(family=family, seed=seed, seat=seat, location=location,
                selected=rows.tolist(), actions=moves.tolist(), level=level,
                calibration_sample_bound=ceiling, target=TARGET)
    if level is None:
        return Damage(p.copy(), dict(**meta, status='unreachable-on-sampled-ray'))
    damaged = toward(p, rows, moves, level)
    true, after = profile_score(game, damaged)
    base, before = profile_score(game, p)
    reply = response_policy(p, game.tree, 1-seat)
    fixed = damaged.copy()
    fixed[game.game.seats != seat] = reply[game.game.seats != seat]
    labels = dict(**meta, status='calibrated', start=base, exploit=true,
                  opponent_gain=float(after[1-seat]-before[1-seat]),
                  fixed_old_reply_gap=float(after[1-seat]-value(game,fixed,1-seat)),
                  changed=int(np.count_nonzero(np.any(np.abs(damaged-p)>1e-12,axis=1))),
                  rank=game.row_rank[rows].tolist(), depth=game.depth[game.row_obs[rows]].tolist(),
                  own_reach=forward(p,game.tree)[game.tree[6][rows],seat].tolist(),
                  joint_action_reach=forward(p,game.tree)[game.tree[6][rows]].prod(1).tolist())
    return Damage(damaged, labels)
