# SPDX-License-Identifier: BSL-1.0
"""C5: the four accumulation modes under matched strategic work (results/c5-cross/matched.json). Brief comparison.

Matched work = matched continuation solves: own and cross solve twice per round, shared and shared-cross once, so the
two-solve modes run T rounds and the one-solve modes 2T rounds (equal solves; the one-solve modes also get twice the
trunk updates). Per run: exact mismatch (sum of weighted Delta / W), Omega / W, exact NC of the deployed profile
(native best responses), the Theorem 1.1 certificate, solves, wall time (single core, load recorded). Fixtures: F1
(G2 seed 3, independent LP and spec LP) and Leduc at d2 (native, eight boundaries, independent LP). E: finite runs, one fixture each;
nothing here is a convergence statement.
"""

import json
import os
from pathlib import Path
import sys

import c5_cross as c
import c5_g2_reference as ref
from native_search import load

OUT = Path(__file__).resolve().parent.parent/'results'/'c5-cross'


def compare(fx, solves_per_round_two, budgets, solver=None, label=''):
    rows = []
    for T in budgets:
        for mode in c.MODES:
            rounds = T if mode in ('own', 'cross') else 2*T
            r = c.run(fx, rounds, mode, solver=solver)
            rows.append(dict(fixture=label, mode=mode, rounds=rounds, solves=r.solves, nc=r.nc, certificate=r.certificate,
                             mismatch=r.mismatch, omega=r.omega, regret=r.regret, seconds=r.seconds,
                             load=list(os.getloadavg())))
            print(label, mode, rounds, r.solves, '%.3e %.3e %.3e %+.3e %.1fs' % (r.nc, r.certificate, r.mismatch, r.omega,
                                                                              r.seconds), flush=True)
    return rows


def main():
    rows = []
    g2 = c.load_g2()
    rows += compare(g2, 2, (100, 400), None, 'F1/lp')
    rows += compare(g2, 2, (100, 400), c.g2_solver(g2, ref.G2()), 'F1/spec-lp')
    leduc = c.Fixture(load(), 'leduc', 'd2')
    rows += compare(leduc, 2, (25, 100), None, 'leduc-d2/lp')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'matched.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main()
