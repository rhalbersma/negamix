# SPDX-License-Identifier: BSL-1.0
"""Fixture F1 (docs/c5-followups.md section 4): G2 seed 3, four boundaries, the four accumulation modes at
T in {50, 200, 800}, with two exact continuation solvers: the native sequence-form LP (`lp`, independent) and the
spec's G2 LP (`spec-lp`, the reference script's solver, for comparability with c5_cross_out.txt). Writes
results/c5-cross/f1.json: per run NC (exact BR of both seats on the deployed profile), certificate, mismatch,
Omega, regret, identity error, solves, seconds, load, and the F1 criteria."""

import json
import os
from pathlib import Path
import sys

import numpy as np

import c5_cross as c
import c5_g2_reference as ref

OUT = Path(__file__).resolve().parent.parent/'results'/'c5-cross'


def main(Ts=(50, 200, 800)):
    fx = c.load_g2()
    g = ref.G2()
    rows = []
    for solver_name, solver in (('lp', None), ('spec-lp', c.g2_solver(fx, g))):
        for T in Ts:
            trunks = {}
            for mode in c.MODES:
                r = c.run(fx, T, mode, solver=solver, record_trunk=mode in ('own', 'cross'))
                if mode in ('own', 'cross'):
                    trunks[mode] = r.trunk
                rows.append(dict(solver=solver_name, mode=mode, T=T, nc=r.nc, certificate=r.certificate,
                                 mismatch=r.mismatch, omega=r.omega, regret=r.regret, identity_error=r.identity_error,
                                 solves=r.solves, seconds=r.seconds, load=list(os.getloadavg()),
                                 delta_max=max(d for _, _, d in r.delta_rounds),
                                 certificate_holds=bool(r.nc <= r.certificate + 1e-12)))
                print(solver_name, mode, T, '%.4e %.4e %.4e %+.4e' % (r.nc, r.certificate, r.mismatch, r.omega),
                      r.identity_error, '%.1fs' % r.seconds, flush=True)
            rows.append(dict(solver=solver_name, T=T, own_cross_trunk_bitwise=trunks['own'] == trunks['cross']))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'f1.json').write_text(json.dumps(rows, indent=1) + '\n')


if __name__ == '__main__':
    main(tuple(int(a) for a in sys.argv[1:]) or (50, 200, 800))
