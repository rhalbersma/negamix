# SPDX-License-Identifier: BSL-1.0
"""S9a tabular blueprints: equilibrium mixed with Dirichlet noise, as full behaviour profiles in repository rows.

Two generators.

* `c5_profile` reproduces C5's draws exactly (docs/c5-safe-blueprint-improvement.md section 6; `c5_safe.py`
  `noisy_blueprint`). It loads the C5 engine read-only (from git commit e06d741, or $S9_C5_DIR) only to replay its
  RNG draws in its own information-set order with its own equilibrium vertex, and maps the result to our rows
  (`c5_row_map`). C5's numbers are a comparison target; nothing here evaluates with C5 code.
* `profile` is our own generator for later stages: behaviour (1 - eps) * eq + eps * Dirichlet(1), drawn with
  `numpy.random.default_rng(seed)` over the repository's global information-set rows in increasing order
  (P0 and P1 interleaved as the rows are), equilibrium = our minimax LP vertex (`s9_lp.minimax`), eps = 1 gives
  pure Dirichlet noise. Unreached rows still consume their draws, so the stream is fixed by (game, eps, seed).

Kuhn identity (verified in test_s9_reference): C5 information set (player, card, history) <-> repository row with
group (observation, channel) = ({'': 0, 'c': 1, 'b': 2, 'cb': 3}[history], card); actions in the same order
(check/bet at '' and 'c', fold/call at 'b' and 'cb'). Matrix games: C5 ('row',) <-> observation 0, ('col',) <-> 1.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import s9_lp

ROOT = Path(__file__).resolve().parent.parent
C5_COMMIT = 'e06d741'
C5_FILES = ('c5_efg.py', 'c5_safe.py')
HIST_OBS = {'': 0, 'c': 1, 'b': 2, 'cb': 3}
_C5 = {}


def load_c5():
    """The C5 modules (c5_efg, c5_safe), read-only, as a comparison target."""
    if _C5:
        return _C5['efg'], _C5['safe']
    d = os.environ.get('S9_C5_DIR')
    if d is None:
        d = tempfile.mkdtemp(prefix='s9_c5_')
        for f in C5_FILES:
            src = subprocess.run(['git', 'show', f'{C5_COMMIT}:research/c_series/c5/{f}'], cwd=ROOT,
                                 capture_output=True, text=True, check=True).stdout
            Path(d, f).write_text(src)
    sys.path.insert(0, d)
    try:
        import c5_efg
        import c5_safe
    finally:
        sys.path.remove(d)
    _C5['efg'], _C5['safe'] = c5_efg, c5_safe
    return c5_efg, c5_safe


def c5_game(name):
    efg, _ = load_c5()
    if name == 'kuhn':
        return efg.EFG(efg.Kuhn(3))
    if name == 'kuhn13':
        return efg.EFG(efg.Kuhn(13))
    if name == 'perturbed':
        return efg.EFG(efg.Matrix(efg.RPS_STAR))
    raise ValueError(name)


def c5_row_map(sf, G):
    """[p][C5 infoset index] -> repository global row."""
    where = {tuple(map(int, g)): i for i, g in enumerate(sf.groups)}
    out = [[], []]
    for p in (0, 1):
        for I in G.iset[p]:
            key = I['key']
            if key[0] in ('row', 'col'):
                g = (0 if key[0] == 'row' else 1, 0)
            else:
                g = (HIST_OBS[key[2]], key[1])
            i = where[g]
            if sf.seats[i] != p or sf.counts[i] != len(I['seqs']):
                raise ValueError(f'C5 infoset {key} does not match row {i}')
            out[p].append(i)
    return out


def c5_seq_map(sf, G, rows):
    """[p] array: C5 sequence index -> our sequence index (actions in the same order)."""
    out = []
    for p in (0, 1):
        m = np.zeros(G.n[p], np.int64)
        for c, I in enumerate(G.iset[p]):
            for a, sq in enumerate(I['seqs']):
                m[sq] = sf.seq_of[p][(rows[p][c], a)]
        out.append(m)
    return out


def from_c5_beh(sf, rows, p, beh, policy=None):
    pol = sf.uniform_policy() if policy is None else np.array(policy, copy=True)
    for c, b in beh.items():
        pol[rows[p][c], :len(b)] = b
    return pol


def c5_equilibrium(name, sf):
    """C5's equilibrium vertex (both players) as one behaviour profile in our rows."""
    G = c5_game(name)
    rows = c5_row_map(sf, G)
    pol = sf.uniform_policy()
    for p in (0, 1):
        pol = from_c5_beh(sf, rows, p, G.behaviour(p, G.equilibrium(p)), pol)
    return pol


def c5_profile(name, sf, eps, seed):
    """C5's blueprint draw: rng = default_rng(seed); P0 then P1, each over C5's infoset order; eps None = uniform
    (C5 part 2 'weak'). Returns the full behaviour profile in our rows."""
    _, safe = load_c5()
    G = c5_game(name)
    rows = c5_row_map(sf, G)
    if eps is None:
        return sf.uniform_policy()
    rng = np.random.default_rng(seed)
    eq = [G.equilibrium(0), G.equilibrium(1)]
    pol = sf.uniform_policy()
    for p in (0, 1):
        r = safe.noisy_blueprint(G, p, eq[p], eps, rng)
        pol = from_c5_beh(sf, rows, p, G.behaviour(p, r), pol)
    return pol


def equilibrium(sf):
    """Our minimax LP vertex for both players as one behaviour profile (zero-reach rows uniform)."""
    pol = sf.uniform_policy()
    for p in (0, 1):
        pol = sf.behaviour(p, s9_lp.minimax(sf, p).r, fallback=pol)
    return pol


def profile(sf, eps, seed, eq=None):
    """Our generator: (1 - eps) * eq + eps * Dirichlet(1) per row, rows in increasing global order."""
    eq = equilibrium(sf) if eq is None else eq
    rng = np.random.default_rng(seed)
    pol = sf.uniform_policy()
    for i in range(sf.n_info):
        n = sf.counts[i]
        pol[i, :n] = (1 - eps) * eq[i, :n] + eps * rng.dirichlet(np.ones(n))
    return pol
