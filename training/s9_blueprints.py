# SPDX-License-Identifier: BSL-1.0
"""S9a tabular blueprints: an equilibrium mixed with Dirichlet noise, as full behaviour profiles in repository rows.

Recipe (the C5 definition, docs/c5-safe-blueprint-improvement.md section 6, reimplemented here; no C5 code is
loaded): with rng = numpy.random.default_rng(seed),
    for p in (0, 1):                                   # player 0 first, then player 1, one shared stream
        for each information set I of p, in p's information-set order:
            b(I) = (1 - eps) * eq_p(I) + eps * rng.dirichlet(ones(|A(I)|))
eps = 1 gives pure Dirichlet noise ('weak' of C5 part 4 / c5_proc); C5 part 2's 'weak' is the uniform profile
(`uniform`). eq_p is player p's minimax realization (our LP, `s9_lp.minimax`) converted to behaviour with the
uniform completion where the parent reach is <= 1e-14 (C5's convention). Every row consumes its draw, reached or
not, so the stream is fixed by (game, eps, seed).

Information-set order: p's information sets in increasing repository row (the tree's depth-first first-visit
order). For Kuhn and the matrix games this is C5's creation order (deals in permutation order, actions c/b and f/c
in the same order); the match is checked through E_bp / NC_bp against c5_safe_out.txt and c5_proc_out.txt.

Seeds used by C5: part 2: seed = 0..19; part 4 and c5_proc: seed = 100 + {0, 1, 2} (c5_proc: 100).

Known limitation (finding F-eq, docs/s9a-exact-fixtures.md): the equilibrium is not unique in KP13 (player 0), so
the eps < 1 blueprints depend on which LP vertex a solver returns. `profile(..., eq='ours')` (default) uses our HiGHS
vertex; `profile(..., eq='c5', name=...)` uses C5's vertex, read AS DATA from
results/s9/s9a/c5-equilibrium/c5_equilibrium.json (C5's realization vectors at c9ae489, written by a separate
provenance extractor that is never imported or run from S9 code). The mapper below is independent of C5's code:

    C5 key (player, card, history)  <->  our group (observation, channel) = ({'': 0, 'c': 1, 'b': 2, 'cb': 3}[history], card)
    C5 key ('row',) / ('col',)      <->  the single information set of player 0 / 1 (RPS*)

and C5 sequence (information set I, action a) <-> our sequence seq_of[p][(row(I), a)], with the same action order
(check/bet at '' and 'c', fold/call at 'b' and 'cb'). `c5_map` asserts seats, action counts and parent-sequence
structure; `c5_equilibrium_realization` asserts our sequence-form constraints (1e-12) and the game value under OUR
payoff matrix (value_p0, the payoff normalization check).

API (S9b): c5_equilibrium_realization(name, sf), c5_equilibrium_profile(name, sf), profile(sf, eps, seed,
eq='ours'|'c5'|array, name=None), equilibrium_profile(sf, which, name=None).
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import s9_lp

ZERO_REACH = 1e-14
C5_JSON = Path(__file__).resolve().parent.parent / 'results' / 's9' / 's9a' / 'c5-equilibrium' / 'c5_equilibrium.json'
KUHN_OBS = {'': 0, 'c': 1, 'b': 2, 'cb': 3}


def equilibrium(sf):
    """Our minimax LP vertex for both players as one behaviour profile (uniform below zero reach)."""
    pol = sf.uniform_policy()
    for p in (0, 1):
        pol = sf.behaviour(p, s9_lp.minimax(sf, p).r, fallback=pol, zero=ZERO_REACH)
    return pol


def uniform(sf):
    return sf.uniform_policy()


# ------------------------------------------------------------------------------------------------ C5's vector (data)
@lru_cache(maxsize=1)
def c5_data():
    return json.loads(C5_JSON.read_text())


def _c5_row(sf, p, key):
    """Our global information-set row for a C5 key."""
    if len(key) == 1:                                    # matrix game: one information set per player
        rows = sf.isets[p]
        if len(rows) != 1 or key[0] != ('row', 'col')[p]:
            raise ValueError(f'C5 key {key} does not map to a single information set of player {p}')
        return rows[0]
    kp, card, hist = key
    if kp != p:
        raise ValueError(f'C5 key {key} listed under player {p}')
    obs = KUHN_OBS[hist]
    rows = [i for i in sf.isets[p] if int(sf.groups[i, 0]) == obs and int(sf.groups[i, 1]) == int(card)]
    if len(rows) != 1:
        raise ValueError(f'C5 key {key}: {len(rows)} matching rows')
    return rows[0]


def c5_map(name, sf):
    """Per player: (rows, seq) with rows[c5 infoset index] = our global row and seq[c5 sequence] = our sequence.
    Asserts that the seats, action counts and parent-sequence structure agree and that the map is a bijection."""
    g = c5_data()['games'][name]
    out = []
    for p in (0, 1):
        P = g['players'][p]
        if P['player'] != p or P['n_seq'] != sf.n[p] or len(P['infosets']) != len(sf.isets[p]):
            raise ValueError(f'{name} player {p}: sequence or information-set counts differ')
        rows = [_c5_row(sf, p, tuple(I['key'])) for I in P['infosets']]
        if sorted(rows) != sorted(sf.isets[p]):
            raise ValueError(f'{name} player {p}: information sets are not a bijection')
        seq = np.full(P['n_seq'], -1, np.int64)
        seq[0] = 0
        for I, i in zip(P['infosets'], rows):
            if sf.seats[i] != p or sf.counts[i] != len(I['seqs']):
                raise ValueError(f'{name} {I["key"]}: seat or action count differs')
            for a, c in enumerate(I['seqs']):
                seq[c] = sf.seq_of[p][(i, a)]
        if sorted(seq.tolist()) != list(range(sf.n[p])):
            raise ValueError(f'{name} player {p}: sequences are not a bijection')
        for I, i in zip(P['infosets'], rows):
            if seq[I['parent_seq']] != sf.parent_seq[p][sf.local[p][i]]:
                raise ValueError(f'{name} {I["key"]}: parent sequence differs')
        out.append((rows, seq))
    return out


def c5_equilibrium_realization(name, sf, tol=1e-12):
    """C5's equilibrium realization plans [r0, r1] in our sequence order (exact: parsed from the hex record).
    Asserts our sequence-form constraints and value_p0 = r0' A r1 under our payoff matrix."""
    g = c5_data()['games'][name]
    out = []
    for p, (rows, seq) in enumerate(c5_map(name, sf)):
        P = g['players'][p]
        r5 = np.array([float.fromhex(h) for h in P['realization_hex']])
        if not np.array_equal(r5, np.array(P['realization'], float)):
            raise ValueError(f'{name} player {p}: decimal and hex records differ')
        r = np.zeros(sf.n[p])
        r[seq] = r5
        if not sf.check_realization(p, r, tol):
            raise ValueError(f'{name} player {p}: not a realization plan of our sequence form')
        out.append(r)
    v = sf.value(out[0], out[1])
    if abs(v - g['value_p0']) > tol:
        raise ValueError(f'{name}: value under our payoffs {v} != value_p0 {g["value_p0"]} (normalization)')
    return out


def c5_behaviour(name, sf, p, r):
    """C5's behaviour for player p from realization r: uniform where the parent reach <= 1e-14 (C5's rule)."""
    return sf.behaviour(p, r, zero=ZERO_REACH)


def c5_equilibrium_profile(name, sf, tol=1e-15):
    """Both players' C5 equilibrium behaviour (C5's zero-reach rule), in our rows. Checked against the behaviour
    recorded in the JSON (max abs difference <= tol)."""
    r = c5_equilibrium_realization(name, sf)
    pol = sf.uniform_policy()
    g = c5_data()['games'][name]
    for p, (rows, _) in enumerate(c5_map(name, sf)):
        pol = sf.behaviour(p, r[p], fallback=pol, zero=ZERO_REACH)
        for I, i in zip(g['players'][p]['infosets'], rows):
            if np.abs(pol[i, :len(I['behaviour'])] - I['behaviour']).max() > tol:
                raise ValueError(f'{name} {I["key"]}: behaviour differs from the recorded C5 behaviour')
    return pol


def c5_game_name(sf):
    """The JSON game whose structure and value match sf (KP3 'kuhn', KP13 'kuhn13', RPS* 'perturbed')."""
    hits = []
    for name in c5_data()['games']:
        try:
            c5_equilibrium_realization(name, sf)
            hits.append(name)
        except (ValueError, KeyError):
            pass
    if len(hits) != 1:
        raise ValueError(f'no unique C5 game matches this tree: {hits}')
    return hits[0]


def equilibrium_profile(sf, which='ours', name=None):
    if which == 'ours':
        return equilibrium(sf)
    if which == 'c5':
        return c5_equilibrium_profile(name or c5_game_name(sf), sf)
    raise ValueError(which)


def profile(sf, eps, seed, eq=None, name=None):
    """The blueprint profile (both players) for (eps, seed). eq: None or 'ours' (our equilibrium vertex), 'c5'
    (C5's vertex, read as data; `name` is the JSON game, inferred when omitted), or a behaviour array."""
    if eq is None or isinstance(eq, str):
        eq = equilibrium_profile(sf, eq or 'ours', name)
    rng = np.random.default_rng(seed)
    pol = sf.uniform_policy()
    for p in (0, 1):
        for i in sf.isets[p]:
            n = sf.counts[i]
            pol[i, :n] = (1 - eps) * eq[i, :n] + eps * rng.dirichlet(np.ones(n))
    return pol
