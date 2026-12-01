"""Public continuation sequence-form LP and typed value messages. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack


OPTIONS = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)
EMPTY = (-1, -1)


@dataclass(frozen=True)
class LeafSolution:
    value: float
    deviation: tuple
    mass: tuple
    policy: tuple
    lp_calls: int
    bounds: tuple
    cap_slack: float


class PublicEntries:
    """Boundary roots and their counterfactual entry coordinates."""

    def __init__(self, adapter, roots):
        self.adapter = adapter
        self.roots = tuple(roots)
        self.types = [dict(), dict()]
        types = []
        for ctx in self.roots:
            keys = [adapter.entry_type(ctx, seat) for seat in (0, 1)]
            types.append(tuple(index.setdefault(key, len(index)) for index, key in zip(self.types, keys)))
        self.entry = np.asarray(types, dtype=np.int64)
        self.chance = np.asarray([adapter.chance(ctx) for ctx in self.roots])
        self.type_sizes = tuple(map(len, self.types))

    @property
    def array_bytes(self):
        return self.entry.nbytes+self.chance.nbytes


class ContinuationLP(PublicEntries):
    """One closed public forest, with chance and entry reaches kept separate."""

    def __init__(self, adapter, roots):
        super().__init__(adapter, roots)
        infos, terms = {}, []
        self.visits = 0

        def visit(ctx, root, entry):
            self.visits += 1
            seat = adapter.actor(ctx)
            if seat == -1:
                terms.append((root, *adapter.sequences(ctx), adapter.chance(ctx)*adapter.payoff(ctx)))
                return
            edges = adapter.edges(ctx)
            if seat >= 0:
                row = adapter.info(ctx)
                signature = (seat, adapter.sequences(ctx)[seat], len(edges), entry[seat])
                if infos.setdefault(row, signature) != signature:
                    raise ValueError('continuation information set crosses entry types or own parents')
            for action, edge in enumerate(edges):
                visit(adapter.child(ctx, action, edge), root, entry)

        for root, ctx in enumerate(self.roots):
            visit(ctx, root, self.entry[root])
        self.rows, self.sequence, self.flow, self.rhs, self.parents = [], [], [], [], []
        for seat in (0, 1):
            rows = {i: (parent, count, kind) for i, (actor, parent, count, kind) in infos.items()
                    if actor == seat}
            seq = {EMPTY: 0}
            for i, (_, count, _) in rows.items():
                for a in range(count):
                    seq[i, a] = len(seq)
            rr, cc, vv = [0], [0], [1.]
            parent_index = {}
            for k, (i, (parent, count, _)) in enumerate(rows.items(), 1):
                parent_index[i] = seq.get(parent, 0)
                rr.extend([k]*(1+count))
                cc.extend([parent_index[i], *(seq[i, a] for a in range(count))])
                vv.extend([-1., *([1.]*count)])
            self.rows.append(rows)
            self.parents.append(parent_index)
            self.sequence.append(seq)
            self.flow.append(coo_matrix((vv, (rr, cc)), shape=(1+len(rows), len(seq))).tocsr())
            self.rhs.append(np.r_[1., np.zeros(len(rows))])
        self.term_roots = np.asarray([t[0] for t in terms], dtype=np.int64)
        self.term_seq = tuple(np.asarray([self.sequence[s].get(t[s+1], 0) for t in terms])
                              for s in (0, 1))
        self.base_payoff = np.asarray([t[-1] for t in terms])
        self.term_type = tuple(self.entry[self.term_roots, s] for s in (0, 1))

    @property
    def array_bytes(self):
        dense = (self.term_roots, *self.term_seq,
                 self.base_payoff, *self.term_type, *self.rhs)
        sparse = (buffer for matrix in self.flow for buffer in (matrix.data, matrix.indices, matrix.indptr))
        return super().array_bytes+sum(a.nbytes for a in (*dense, *sparse))

    def matrix(self, reach):
        weights = self.base_payoff * np.prod(reach[self.term_roots], axis=1)
        return coo_matrix((weights, self.term_seq), shape=tuple(map(len, self.sequence))).tocsr()

    def plan(self, payoff, seat, selector):
        own, other = self.flow[seat], self.flow[1-seat]
        n, m = own.shape[1], other.shape[0]
        zeros = np.zeros(other.shape[1])
        inequality = hstack((-payoff.T, other.T), format='csr')
        equality = hstack((own, csr_matrix((own.shape[0], m))), format='csr')
        objective = np.r_[np.zeros(n), -self.rhs[1-seat]]
        bounds = [(0., None)]*n + [(None, None)]*m
        args = dict(A_eq=equality, b_eq=self.rhs[seat], bounds=bounds, method='highs', options=OPTIONS)
        result = linprog(objective, A_ub=inequality, b_ub=zeros, **args)
        if not result.success:
            raise RuntimeError(f'continuation saddle LP failed: {result.message}')
        value = float(-result.fun)
        vector, calls = result.x[:n], 1
        if selector:
            # Optimize on the saddle face. Numerical feasibility uses the same
            # HiGHS tolerance as the first solve.
            augmented = vstack((inequality, csr_matrix(objective[None, :])), format='csr')
            direction = ((np.arange(n) % 17) - 8.) / 8.
            result = linprog(np.r_[selector*direction, np.zeros(m)], A_ub=augmented,
                             b_ub=np.r_[zeros, -value+1e-10], **args)
            if not result.success:
                raise RuntimeError(f'continuation face LP failed: {result.message}')
            vector, calls = result.x[:n], 2
        if np.max(np.abs(own@vector-self.rhs[seat])) > 2e-8 or np.min(vector) < -2e-8:
            raise RuntimeError('invalid continuation realization plan')
        return vector, value, calls

    def cap_plan(self, payoff, seat, value, plan, reach, blueprint):
        """Minimize the worst absent-type cap excess on the base saddle face."""
        rival = 1-seat
        own, other = self.flow[seat], self.flow[rival]
        n, m = own.shape[1], other.shape[0]
        kind = self.entry[:, rival]
        absent = np.bincount(kind, weights=reach[:, rival], minlength=self.type_sizes[rival]) == 0.
        masses = np.bincount(kind, weights=self.chance*reach[:, seat], minlength=self.type_sizes[rival])
        selected = np.flatnonzero(absent & (masses > 0.))
        if not len(selected):
            return plan, 0, 0.
        # Convert the frozen blueprint to local realization weights.
        witness = np.ones(n)
        for i, (_, count, _) in self.rows[seat].items():
            for a in range(count):
                witness[self.sequence[seat][i, a]] = witness[self.parents[seat][i]]*blueprint[i, a]
        limits = self.replies(rival, witness, reach)/np.where(masses > 0, masses, 1.)
        total = n+m*(1+len(selected))+1

        def block(x, offset, dual, last):
            mid = csr_matrix((x.shape[0], offset))
            tail = csr_matrix((x.shape[0], total - n - offset - dual.shape[1] - 1))
            return hstack((x, mid, dual, tail, csr_matrix(last)), format='csr')

        zero = csr_matrix((1, n))
        b, rhs = [block(-payoff.T, 0, other.T, np.zeros((other.shape[1], 1))),
                  block(zero, 0, csr_matrix(-self.rhs[rival][None, :]), [[0.]])], [
                      np.zeros(other.shape[1]), np.array([-value+1e-10])]
        for k, t in enumerate(selected, start=1):
            belongs = self.term_type[rival] == t
            weights = ((1-2*rival)*self.base_payoff[belongs]*reach[self.term_roots[belongs], seat]
                       / masses[t])
            terms = (self.term_seq[rival][belongs], self.term_seq[seat][belongs])
            matrix = coo_matrix((weights, terms), shape=(other.shape[1], n))
            b.extend((block(matrix, k*m, -other.T, np.zeros((other.shape[1], 1))),
                      block(zero, k*m, csr_matrix(self.rhs[rival][None, :]), [[-1.]])))
            rhs.extend((np.zeros(other.shape[1]), np.array([limits[t]])))
        obj = np.zeros(total)
        obj[-1] = 1.
        eq = hstack((own, csr_matrix((own.shape[0], total-n))), format='csr')
        bounds = [(0., None)]*n + [(None, None)]*(total-n-1) + [(0., None)]
        result = linprog(obj, A_ub=vstack(b, format='csr'), b_ub=np.concatenate(rhs),
                         A_eq=eq, b_eq=self.rhs[seat], bounds=bounds, method='highs', options=OPTIONS)
        if not result.success:
            raise RuntimeError(f'typed entry cap LP failed: {result.message}')
        chosen = result.x[:n]
        if np.max(np.abs(own@chosen-self.rhs[seat])) > 2e-8 or np.min(chosen) < -2e-8:
            raise RuntimeError('invalid capped realization plan')
        actual = self.replies(rival, chosen, reach)[selected]/masses[selected]
        slack = float(result.x[-1])
        if np.any(actual-limits[selected] > slack+2e-8):
            raise RuntimeError('typed entry cap failed independent verification')
        return chosen, 1, slack

    def replies(self, seat, opponent, reach):
        sign = 1 - 2*seat
        coefficients = (sign*self.base_payoff * reach[self.term_roots, 1-seat]
                        * opponent[self.term_seq[1-seat]])
        reward = np.zeros((self.type_sizes[seat], len(self.sequence[seat])))
        np.add.at(reward, (self.term_type[seat], self.term_seq[seat]), coefficients)
        seq = self.sequence[seat]
        for i, (_, count, kind) in reversed(self.rows[seat].items()):
            best = max(reward[kind, seq[i, a]] for a in range(count))
            reward[kind, self.parents[seat][i]] += best
        return reward[:, 0]

    def solve(self, reach, selector=0, blueprint=None):
        reach = np.asarray(reach, dtype=float)
        if reach.shape != (len(self.roots), 2) or not np.isfinite(reach).all() or np.any(reach < 0):
            raise ValueError('invalid entry reaches')
        roots_mass = self.chance * np.prod(reach, axis=1)
        # Scale the LP up when a public state is rare. Preserve actual reaches
        # for the deviation messages, and never replace them with uniform ranges.
        scale = float(roots_mass.sum())
        matrix = self.matrix(reach) / scale if scale else self.matrix(reach)
        x, v0, c0 = self.plan(matrix, 0, selector)
        y, v1, c1 = self.plan(-matrix.T, 1, selector)
        slack = 0.
        if blueprint is not None:
            x, dx, sx = self.cap_plan(matrix, 0, v0, x, reach, blueprint)
            y, dy, sy = self.cap_plan(-matrix.T, 1, v1, y, reach, blueprint)
            c0, c1, slack = c0+dx, c1+dy, max(sx, sy)
        plans = (x, y)
        deviation = tuple(self.replies(s, plans[1-s], reach) for s in (0, 1))
        mass = tuple(np.bincount(self.entry[:, s], weights=self.chance*reach[:, 1-s],
                                minlength=self.type_sizes[s]) for s in (0, 1))
        # Nonzero own entry factors agree within each perfect-recall type.
        own = []
        for s in (0, 1):
            factors = np.zeros(self.type_sizes[s])
            factors[self.entry[:, s]] = reach[:, s]
            if not np.array_equal(factors[self.entry[:, s]], reach[:, s]):
                raise ValueError('own reach differs within an entry type')
            own.append(factors)
        bounds = (-float(own[1]@deviation[1]), float(own[0]@deviation[0]))
        if (bounds[1]-bounds[0] > 4e-8*max(scale, 1e-15)
                or abs(v0+v1) > 4e-8):
            raise RuntimeError(f'independent continuation best responses disagree: {bounds}, {scale}')
        rows = []
        for s, plan in enumerate(plans):
            for i, (_, count, _) in self.rows[s].items():
                row = np.maximum(0., [plan[self.sequence[s][i, a]] for a in range(count)])
                total = row.sum()
                rows.append((i, row/total if total else np.full(count, 1./count)))
        return LeafSolution(v0*scale, deviation, mass, tuple(rows), c0+c1, bounds, slack)
