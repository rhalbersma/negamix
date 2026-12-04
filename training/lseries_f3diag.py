"""F3 diagnosis: which arithmetic differs between the kernel and cfr_optimizer.  SPDX-License-Identifier: BSL-1.0.

Three configurations, each compared to ``cfr_optimizer.advance`` on the pinned LD4 tree (read-only):
  A  kernel values (public-type sums)        + kernel update (numpy)
  B  cfr_optimizer values (generic_neural_tree.evaluate over histories) + kernel update
  C  kernel values                            + cfr_optimizer update (numba apply_seat)
The kernel itself is not modified; B and C swap one half in a diagnostic subclass.
"""

import json
import sys

import numpy as np

from cfr_optimizer import SCHEDULES, advance, apply_seat, state_from
from generic_neural_tree import evaluate, forward, realization
from ld6_benchmark import LD6Benchmark
from lseries_assemble import LD4Profiles
from lseries_kernel import PublicTree, Solver, Subgame


class Diag(Solver):
    def __init__(self, *a, values='kernel', update='kernel', bench=None, profiles=None, **k):
        self.values, self.update, self.bench, self.P = values, update, bench, profiles
        super().__init__(*a, **k)
        if update == 'reference':
            self.state = state_from(self.P.full_profile(self.sigma))

    def to_nodes(self, full):
        out = {}
        for n in self.sub.decisions:
            o = self.tree.obs[n]
            out[n] = np.stack([full[self.P.row[(int(o), h)], :len(self.tree.children[n])] for h in range(4)])
        return out

    def evaluate(self, seat):
        reach, v, q = super().evaluate(seat)
        if self.values == 'reference':
            p = self.P.full_profile(self.sigma)
            qh, _ = evaluate(p, forward(p, self.bench.tree), self.bench.tree, seat)
            q = {n: x for n, x in self.to_nodes(qh).items() if self.tree.actor[n] == seat}
        return reach, v, q

    def apply_schedule(self, mine, seat, reach, v, q):
        if self.update == 'kernel':
            return super().apply_schedule(mine, seat, reach, v, q)
        s = self.spec
        k = self.t // 2 + 1
        p, r, avg, innov = self.state
        tree = self.bench.tree
        qf = np.zeros_like(p)
        for n in mine:
            o = self.tree.obs[n]
            for h in range(4):
                qf[self.P.row[(int(o), h)], :q[n].shape[1]] = q[n][h]
        weighted = realization(p, forward(p, tree), tree)
        counts, seats = tree[-3], tree[-2]
        apply_seat(p, r, avg, innov, qf, weighted, counts, seats, seat, s.kind, s.alpha, s.beta, s.gamma, s.damping, k, k)
        self.sigma.update({n: x for n, x in self.to_nodes(p).items() if self.tree.actor[n] == seat})


def run(rounds=64):
    tree, bench = PublicTree(), LD6Benchmark('ld4')
    P = LD4Profiles(tree)
    sub = Subgame(tree, 0)
    out = {}
    for name in ('dcfr', 'pdcfr+'):
        for label, values, update in (('A_kernel_kernel', 'kernel', 'kernel'),
                                      ('B_refvalues_kernelupdate', 'reference', 'kernel'),
                                      ('C_kernelvalues_refupdate', 'kernel', 'reference')):
            S = Diag(sub, np.ones((2, 4)), name, values=values, update=update, bench=bench, profiles=P)
            ref = state_from(P.full_profile(uniform := S.sigma))
            errs = {}
            for k in range(1, rounds + 1):
                S.run(2)
                advance(ref, bench.tree, SCHEDULES[name], k - 1, k)
                mine = P.full_profile(S.sigma) if update == 'kernel' else S.state[0]
                err = float(np.abs(mine - ref[0]).max())
                if k & (k - 1) == 0:
                    errs[k] = err
            out[f'{name}/{label}'] = errs
            print(name, label, errs, flush=True)
    return out


if __name__ == '__main__':
    json.dump(run(), open(sys.argv[1], 'w'), indent=1)
