"""Fixed-reach root-security supporting planes. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, vstack

from pinned_root_oracle import PinnedOracle


@dataclass(frozen=True)
class Plane:
    value: float
    gradient: np.ndarray
    security: object

    def upper(self, delta):
        return self.value + float(np.sum(self.gradient * delta))


class RootGeometry:
    """Absolute pin RHS exposes a concave polyhedral value function."""

    def __init__(self, oracle: PinnedOracle):
        self.oracle = oracle
        g, seat = oracle.game, oracle.seat
        if np.any(g.data[7][oracle.rows] != -1):
            raise ValueError('this chart requires unit incoming empty-sequence mass')
        self.rows, self.actions = zip(*[(i, a) for i in oracle.rows
                                        for a in range(g.counts[i])])
        cols = [oracle.index[seat][i, a] for i, a in zip(self.rows, self.actions)]
        pins = coo_matrix((np.ones(len(cols)), (np.arange(len(cols)), cols)),
                          shape=(len(cols), len(oracle.objective))).tocsr()
        free = oracle.free_flow_rows()
        self.eq = vstack((oracle.equations[free], pins), format='csr')
        self.rhs = oracle.rhs[seat][free]
        own = oracle.flow[seat].shape[1]
        self.bounds = [(0., None)]*own + [(None, None)]*oracle.flow[1-seat].shape[0]

    def at(self, strategy):
        # Validate root rows through the independent oracle; descendants are free.
        self.oracle.pins(strategy)
        rhs = np.r_[self.rhs, strategy[self.rows, self.actions]]
        result = linprog(self.oracle.objective, A_eq=self.eq, b_eq=rhs,
                         A_ub=self.oracle.constraints, b_ub=np.zeros(
                             self.oracle.constraints.shape[0]), bounds=self.bounds,
                         options=self.oracle.options, method='highs')
        if not result.success:
            raise RuntimeError(result.message)
        grad = np.zeros_like(strategy)
        grad[self.rows, self.actions] = -result.eqlin.marginals[-len(self.rows):]
        return Plane(float(-result.fun), grad, result)


def components(upper, optimum, pinned, lower):
    return dict(game_value=upper-optimum, root_loss=optimum-pinned,
                continuation=pinned-lower, bound=upper-lower)
