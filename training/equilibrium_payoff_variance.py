# SPDX-License-Identifier: BSL-1.0
"""Exact payoff moments of LP-selected equilibrium self-play (lightweight statistical reference).

For each game, the equilibrium profile is the one selected by the repository's sequence-form LP
(`pinned_root_oracle.PinnedOracle`, HiGHS): player 0's realization plan is the primal LP solution of the seat-0
security LP and player 1's plan is decoded from the same LP's reply variables (the convention of
`leduc_rank_reference.equilibrium`). Archived LP profiles are reused where they exist
(`results/leduc-ranks/<game>/equilibrium.npz`); otherwise the same function is run. No CFR or analytical profile is
substituted.

Terminal probabilities P(z) = pi_c(z) x_0[final_0(z)] x_1[final_1(z)] are propagated exactly through the
realization plans; E[u] = sum P u, E[u^2] = sum P u^2, sigma = sqrt(E[u^2] - E[u]^2) for player 0's payoff. Checks:
sum P = 1 and E[u] = LP value. eps = 1.645 sigma / sqrt(61,320,000) is reported as an additional reference, not a
gate. Equilibrium self-play variance need not equal best-response variance.

Usage: python training/equilibrium_payoff_variance.py OUTPUT_DIR [--games ...]"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

from four_quadrant_cfr import materialized
from pinned_root_oracle import PinnedOracle

ROOT = Path(__file__).resolve().parents[1]
N_REF = 61_320_000
# payoff units of the compiled trees: native chips for MP/RPS/RPS*/KP/LD; BB (two chips) for Leduc
UNITS = {'pennies': 'native', 'rps': 'native', 'perturbed': 'native', 'kuhn': 'native', 'kuhn13': 'native',
         'lp3': 'BB', 'lp13': 'BB', 'ld4': 'native', 'ld6': 'native'}
LABEL = {'pennies': 'MP', 'rps': 'RPS', 'perturbed': 'RPS*', 'kuhn': 'KP3', 'kuhn13': 'KP13', 'lp3': 'LP3',
         'lp13': 'LP13', 'ld4': 'LD4', 'ld6': 'LD6'}


def plans(game, name):
    """(oracle, x0, x1, lp_value, source) for the LP-selected equilibrium."""
    arch = ROOT / 'results/leduc-ranks' / name / 'equilibrium.npz'
    oracle = PinnedOracle(game, seat=0)
    if arch.exists():
        with np.load(arch) as d:
            x0, x1 = d['seat0'], d['seat1']
            ref = json.loads((arch.parent / 'reference.json').read_text())['lp']['value']
        return oracle, x0, x1, ref, str(arch.relative_to(ROOT))
    from leduc_rank_reference import equilibrium
    with tempfile.TemporaryDirectory() as t:
        info = equilibrium(game, Path(t))
        with np.load(Path(t) / 'equilibrium.npz') as d:
            x0, x1 = d['seat0'], d['seat1']
    src = 'leduc_rank_reference.equilibrium (fresh solve, same LP)'
    if name == 'ld4':
        src += f'; LD4 tree from {LD4_COMMIT}:training/ld6.py'
    return oracle, x0, x1, info['value'], src


def moments(game, oracle, x0, x1):
    _, owners, _, chance, payoff, final, _, parents, counts, seats, _ = game.data
    t = np.flatnonzero(owners == -1)
    i0 = np.array([oracle.index[0][tuple(final[0, h])] for h in t])
    i1 = np.array([oracle.index[1][tuple(final[1, h])] for h in t])
    p = chance[t] * x0[i0] * x1[i1]
    u = payoff[t]
    m1, m2 = float(p @ u), float(p @ (u * u))
    return dict(total_probability=float(p.sum()), E_u=m1, E_u2=m2, sigma=float(np.sqrt(max(m2 - m1 * m1, 0.))),
                terminals=int(len(t)), min_probability=float(p.min()))


LD4_COMMIT = 'c162ce8'          # LD4 ruleset (ReBeL one-die four-face, fixed deal) lives on the LD4 calibration line


def ld4_game():
    """LD4 tree built by the LD4 calibration branch's `ld6.ld4()` (loaded read-only from git; not merged)."""
    import importlib.util
    import subprocess
    import sys
    src = subprocess.run(['git', '-C', str(ROOT), 'show', f'{LD4_COMMIT}:training/ld6.py'], check=True,
                         capture_output=True, text=True).stdout
    tmp = Path(tempfile.mkdtemp()) / 'ld6_ld4branch.py'
    tmp.write_text(src)
    spec = importlib.util.spec_from_file_location('ld6_ld4branch', tmp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['ld6_ld4branch'] = mod
    spec.loader.exec_module(mod)
    return mod.ld4()


def run(name):
    game = ld4_game() if name == 'ld4' else materialized(name)
    oracle, x0, x1, value, source = plans(game, name)
    m = moments(game, oracle, x0, x1)
    eps = 1.645 * m['sigma'] / np.sqrt(N_REF)
    unit = UNITS[name]
    native_per_unit = 2. if unit == 'BB' else 1.
    row = dict(game=LABEL[name], key=name, units=unit, lp_value=value, source=source,
               selection='seat-0 security LP primal (HiGHS) + seat-1 plan from the LP reply variables', **m,
               value_error=abs(m['E_u'] - value), eps=eps, eps_native=eps * native_per_unit,
               eps_milli_native=1e3 * eps * native_per_unit)
    if unit == 'BB':
        row['sigma_native'] = m['sigma'] * 2.
        row['eps_mBB'] = 1e3 * eps
    return row


def mia_moments():
    """Mia (cash game): exact moment propagation over the reduced entries (c, n) in backward-induction order,
    using the archived LP profile (results/mia/lp-policy.npz, from `mia.equilibrium`). The roller's payoff after
    an accepted claim is minus the next roller's, so second moments propagate without sign. Cash units."""
    from mia import START, TOP, Turn, profile_value, states
    with np.load(ROOT / 'results/mia/lp-policy.npz') as d:
        prof = {(c, n): (d[f'{c}_{n}_roller'], d[f'{c}_{n}_receiver']) for c, n in states()}
    P, M1, M2 = {}, {}, {}
    for c, n in states():
        turn = Turn(c, n)
        p, dd = prof[c, n]
        pay = turn.challenge()
        nxt = lambda T, sgn: np.array([[sgn * T[m, j] for m in range(turn.first, TOP)] + [0.]
                                       for j in range(1, n + 1)])
        cp = dd[:, None, :]
        parts = {'P': cp * 1. + (1 - cp) * nxt(P, 1.)[:, None, :], 'M1': cp * pay[None] + (1 - cp) * nxt(M1, -1.)[:, None, :],
                 'M2': cp * pay[None] ** 2 + (1 - cp) * nxt(M2, 1.)[:, None, :]}
        acc = dict(P=0., M1=0., M2=0.)
        carry = 1.
        for j in range(n):
            mass = carry * turn.chance[:, None] * p[j]
            for k in acc:
                acc[k] += float((mass[:, :-1] * parts[k][j]).sum())
            carry = float(mass[:, -1].sum())
        P[c, n], M1[c, n], M2[c, n] = acc['P'], acc['M1'], acc['M2']
    lp = json.loads((ROOT / 'results/mia/lp.json').read_text())['value']
    m1, m2 = M1[START], M2[START]
    sig = float(np.sqrt(m2 - m1 * m1))
    eps = 1.645 * sig / np.sqrt(N_REF)
    return dict(game='Mia', key='mia', units='cash (1 BB = 0.5 cash)', lp_value=lp,
                source='results/mia/lp-policy.npz (mia.equilibrium, sequential local LPs)',
                selection='per-entry local LP (HiGHS) in backward induction; sender = normalized occupation, '
                          'receiver = negative dual multipliers (docs/mia-cash-game.md)',
                total_probability=P[START], E_u=m1, E_u2=m2, sigma=sig, value_error=abs(m1 - lp),
                profile_value_check=float(profile_value(prof)), eps=eps, eps_native=eps,
                eps_milli_native=1e3 * eps, sigma_BB=2 * sig, eps_mBB=2e3 * eps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--games', nargs='+', default=list(UNITS) + ['mia'])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows = [mia_moments() if g == 'mia' else run(g) for g in a.games]
    (a.output / 'moments.json').write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(json.dumps({k: r[k] for k in ('game', 'units', 'lp_value', 'E_u', 'total_probability', 'sigma',
                                            'eps_milli_native')}))


if __name__ == '__main__':
    main()
