"""Independent sequence-form pinned security LP. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack


@dataclass(frozen=True)
class Security:
    value: float
    realization: np.ndarray
    reply: np.ndarray
    lower: float
    upper: float
    residual: float


class PinnedOracle:
    """An offline oracle using terminal sequence coefficients and realization flow."""

    def __init__(self, game, observation=None, seat=None):
        self.game = game
        _, owners, _, chance, payoff, final, _, parents, counts, seats, _ = game.data
        observation = int(game.groups[0, 0]) if observation is None else observation
        seat = int(seats[0]) if seat is None else seat
        self.seat = seat
        self.rows = np.flatnonzero((game.groups[:, 0] == observation) & (seats == seat))
        if not len(self.rows):
            raise ValueError('no information sets for the requested pin')
        self.rows_by_seat = [np.flatnonzero(seats == s) for s in (0, 1)]
        self.index, self.flow, self.rhs, self.flow_rows = [], [], [], []
        for infos in self.rows_by_seat:
            indices = {(int(i), a): k for k, (i, a) in enumerate(
                [(i, a) for i in infos for a in range(counts[i])], start=1)}
            indices[(-1, -1)] = 0
            flow_rows = {i: k for k, i in enumerate(infos, start=1)}
            r, c, data = [0], [0], [1.]
            for i, k in flow_rows.items():
                r.extend([k]*(1+counts[i]))
                c.extend([indices[tuple(parents[i])], *[indices[i, a] for a in range(counts[i])]])
                data.extend([-1., *[1.]*counts[i]])
            self.index.append(indices)
            self.flow.append(coo_matrix((data, (r, c)),
                                        shape=(len(infos)+1, len(indices))).tocsr())
            self.rhs.append(np.r_[1., np.zeros(len(infos))])
            self.flow_rows.append(flow_rows)
        row, col, values = [], [], []
        for h in np.flatnonzero(owners == -1):
            row.append(self.index[seat][tuple(final[seat, h])])
            col.append(self.index[1-seat][tuple(final[1-seat, h])])
            values.append((1-2*seat)*chance[h]*payoff[h])
        self.payoff = coo_matrix((values, (row, col)),
                                  shape=(len(self.index[seat]), len(self.index[1-seat]))).tocsr()
        self.payoff.eliminate_zeros()
        foe = self.flow[1-seat]
        own = self.flow[seat]
        self.constraints = hstack((-self.payoff.T, foe.T), format='csr')
        self.objective = np.r_[np.zeros(own.shape[1]), -self.rhs[1-seat]]
        self.equations = hstack((own, csr_matrix((own.shape[0], foe.shape[0]))), format='csr')
        self.options = dict(primal_feasibility_tolerance=1e-10,
                            dual_feasibility_tolerance=1e-10)
        self.equilibrium = self.solve()

    def pins(self, policy):
        if policy.shape != (len(self.game.counts), self.game.data[-1]):
            raise ValueError('strategy shape does not match the game')
        seat = self.seat
        index = self.index[seat]
        parents = self.game.data[7]
        rr, cc, vv = [], [], []
        row = 0
        for i in self.rows:
            n = self.game.counts[i]
            p = policy[i, :n]
            if (np.any(~np.isfinite(p)) or np.any(p < 0.) or abs(p.sum()-1.) > 1e-12
                    or np.any(policy[i, n:] != 0.)):
                raise ValueError('invalid pinned strategy row')
            for a, probability in enumerate(p):
                rr.extend((row, row))
                cc.extend((index[i, a], index[tuple(parents[i])]))
                vv.extend((1., -probability))
                row += 1
        return coo_matrix((vv, (rr, cc)), shape=(row, len(self.objective))).tocsr()

    def free_flow_rows(self):
        replaced = {self.flow_rows[self.seat][i] for i in self.rows}
        return [r for r in range(self.flow[self.seat].shape[0]) if r not in replaced]

    def support(self, reward, seat, minimize, pinned=None):
        """Independent linear optimization over a realization polytope."""
        e, rhs = self.flow[seat], self.rhs[seat]
        if pinned is not None:
            keep = self.free_flow_rows()
            e = vstack((e[keep], pinned[:, :e.shape[1]]), format='csr')
            rhs = np.r_[rhs[keep], np.zeros(pinned.shape[0])]
        result = linprog(reward if minimize else -reward, A_eq=e, b_eq=rhs,
                         bounds=(0, None), method='highs', options=self.options)
        if not result.success:
            raise RuntimeError(f'realization support LP failed: {result.message}')
        return float(result.fun if minimize else -result.fun)

    def behavior(self, plan, template):
        result = template.copy()
        for i in self.rows_by_seat[self.seat]:
            ids = [self.index[self.seat][i, a] for a in range(self.game.counts[i])]
            mass = np.maximum(0., plan[ids])
            if mass.sum() > 0.:
                result[i, :len(ids)] = mass/mass.sum()
        return result

    def solve(self, policy=None, verify=False):
        seat = self.seat
        own = self.flow[seat]
        equations, rhs = self.equations, self.rhs[seat]
        pinned = None if policy is None else self.pins(policy)
        if pinned is not None:
            keep = self.free_flow_rows()
            equations = vstack((equations[keep], pinned), format='csr')
            rhs = np.r_[rhs[keep], np.zeros(pinned.shape[0])]
        result = linprog(self.objective, A_eq=equations, b_eq=rhs, A_ub=self.constraints,
                         b_ub=np.zeros(self.constraints.shape[0]),
                         bounds=[(0, None)]*own.shape[1]+[(None, None)]*self.flow[1-seat].shape[0],
                         method='highs', options=self.options)
        if not result.success:
            result = linprog(self.objective, A_eq=equations, b_eq=rhs, A_ub=self.constraints,
                             b_ub=np.zeros(self.constraints.shape[0]),
                             bounds=[(0, None)]*own.shape[1]+[(None, None)]*self.flow[1-seat].shape[0],
                             method='highs', options=dict(self.options, presolve=False))
        if not result.success:
            raise RuntimeError(f'pinned sequence LP failed: {result.message}')
        plan = result.x[:own.shape[1]]
        reply = -result.ineqlin.marginals
        residual = max(float(np.max(np.abs(equations@result.x-rhs), initial=0.)),
                       float(np.max(self.constraints@result.x, initial=0.)),
                       float(np.max(np.abs(own@plan-self.rhs[seat]), initial=0.)),
                       float(np.max(np.abs(self.flow[1-seat]@reply-self.rhs[1-seat]), initial=0.)),
                       float(np.max(-reply, initial=0.)))
        if residual > 2e-8:
            raise RuntimeError(f'pinned sequence LP residual {residual:g}')
        value = float(-result.fun)
        lower, upper = value, value
        if verify:
            lower = self.support(self.payoff.T@plan, 1-seat, minimize=True)
            upper = self.support(self.payoff@reply, seat, minimize=False, pinned=pinned)
            if not lower-2e-9 <= value <= upper+2e-9 or upper-lower > 2e-9:
                raise RuntimeError('independent best replies disagree with the saddle LP')
        return Security(value, plan, reply, lower, upper, residual)

    def loss(self, policy, verify=False):
        constrained = self.solve(policy, verify=verify)
        return max(0., self.equilibrium.value-constrained.value), constrained

