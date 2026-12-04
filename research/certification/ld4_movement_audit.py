# SPDX-License-Identifier: BSL-1.0
"""Audit of the movement bounds (note v2, section 1). No training.

For every candidate of ld4_certificates.candidates and every exploiter infoset K:
  |D_K| <= S~_K (max form) <= S_K (sum form),  |D_K| <= S~_K <= L_K (local form);
  root: max_y <y, m> <= W1 (proved), and the sum form's root exceeds W1 (counterexample to v1).
Also checks the two-seat separability Delta NashConv = Delta e_0 + Delta e_1 on joint proposals.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import certify as C, efg  # noqa: E401,E402
from ld4_certificates import load, candidates  # noqa: E402


def main(out, teacher):
    G = efg.build('ld4')
    rows = load(G, teacher)
    report = {}
    for p in (0, 1):
        o = 1 - p
        for name, ra, rc in candidates(G, p, rows[p]):
            xa = efg.realization(G.seats[p], ra)
            xc = efg.realization(G.seats[p], rc)
            an, ca = C.anchor(G, p, xa), C.anchor(G, p, xc)
            D = C.infoset_values(an['seat'], ca['Q']) - C.infoset_values(an['seat'], an['Q'])
            m = C.terminal_movement(G, p, xa, xc)
            Ssum, root_sum = C.movement_sum(an['seat'], m)
            Smax, root_max = C.movement_max(an['seat'], m)
            L, updates = C.local_movement(G, p, xa, ra, rc, xc)
            w1 = C.w1_bound(G, p, ra, rc, xa)
            tol = 1e-12
            assert np.all(np.abs(D) <= Smax + tol) and np.all(Smax <= Ssum + tol) and np.all(Smax <= L + tol)
            assert root_max <= w1 + tol
            # consistency of the max form: expanding K never increases its bound
            seat = an['seat']
            g = an['g']
            dq = ca['q'] - an['q']
            for K in range(len(seat.parent)):
                f, k = seat.first[K], seat.actions[K]
                rec = max(dq[f + a] + sum(Smax[c] for c in seat.children[f + a]) - g[f + a] for a in range(k))
                assert rec <= Smax[K] + tol
            changed = sum(.5 * np.abs(a - c).sum() > 0 for a, c in zip(ra, rc))
            report[f'{p}:{name}'] = dict(exact=float(ca['Q'][0] - an['Q'][0]), w1=w1, root_sum=float(root_sum),
                                         root_max=float(root_max), root_local=float(L[[K for K in range(len(seat.parent)) if seat.parent[K] == 0]].sum() + abs(dq[0])),
                                         sum_exceeds_w1=bool(root_sum > w1), changed_rows=int(changed),
                                         local_updates=int(updates), terminals=len(G.terminals))
            print(f'{p}:{name}', json.dumps(report[f'{p}:{name}']), flush=True)
    # two-seat separability
    rng = np.random.default_rng(3)
    joint = []
    for eps in (1e-3, 1e-2):
        rc = [[(1 - eps) * r + eps * rng.dirichlet(np.ones(len(r))) for r in rows[p]] for p in (0, 1)]
        xa = [efg.realization(s, r) for s, r in zip(G.seats, rows)]
        xc = [efg.realization(s, r) for s, r in zip(G.seats, rc)]
        dnc = efg.nashconv(G, xc) - efg.nashconv(G, xa)
        parts = [efg.br_value(G, 1, xc[0]) - efg.br_value(G, 1, xa[0]), efg.br_value(G, 0, xc[1]) - efg.br_value(G, 0, xa[1])]
        assert abs(dnc - sum(parts)) < 1e-12
        joint.append(dict(eps=eps, delta_nashconv=dnc, seat_parts=parts, half_nashconv=dnc / 2))
    report['two_seat'] = joint
    Path(out).write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
