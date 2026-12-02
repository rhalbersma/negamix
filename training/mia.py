# SPDX-License-Identifier: BSL-1.0
"""Reduced local signalling games for one-hand, two-seat cash-game Mia."""

from dataclasses import dataclass
from fractions import Fraction
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


RANKS = (31, 32, 41, 42, 43, 51, 52, 53, 54, 61, 62, 63, 64, 65,
         11, 22, 33, 44, 55, 66, 21)
TOP = len(RANKS)-1
MULTIPLICITIES = tuple(1 if r//10 == r % 10 else 2 for r in RANKS)
PROBABILITIES = np.array(MULTIPLICITIES) / 36
START = (-1, 3)


def states():
    """Topological backward-induction order; no arbitrary public prefixes."""
    return [(c, n) for c in reversed(range(TOP)) for n in range(1, 4)] + [START]


@dataclass(frozen=True)
class Turn:
    previous: int
    throws: int

    @property
    def first(self):
        return self.previous+1

    @property
    def claims(self):
        return TOP-self.previous

    @property
    def chance(self):
        return PROBABILITIES

    def challenge(self):
        actual = np.arange(len(RANKS))[:, None]
        claim = np.arange(self.first, TOP+1)
        return np.where(actual >= claim, 1., -1.) * np.where(claim == TOP, 1., .5)

    def counting(self):
        n, k = self.throws, self.claims
        sender_rows = n*21
        sender_actions = sender_rows*k+(n-1)*21
        receiver_rows = n*k
        receiver_actions = n*(2*k-1)
        return dict(sender_rows=sender_rows, sender_actions=sender_actions,
                    receiver_rows=receiver_rows, receiver_actions=receiver_actions,
                    variables=sender_actions+receiver_rows, equalities=sender_rows,
                    inequalities=receiver_actions)

    def continuation(self, values):
        return np.array([[-values[m, j] for m in range(self.first, TOP)] + [0]
                         for j in range(1, self.throws+1)])


def local_lp(turn, continuation):
    """Primal sender occupancy with one receiver-value variable per signal."""
    count = turn.counting()
    n, k = turn.throws, turn.claims
    nx, variables = count['sender_actions'], count['variables']
    challenge = turn.challenge()
    fr, fc, fv = [], [], []
    ur, uc, uv = [], [], []
    signals = np.arange(n*k).reshape(n, k)
    active = []
    edge = 0
    for j in range(n):
        for x in range(21):
            source = j*21+x
            for m in range(k):
                active.append((j, x, m))
                fr.append(source)
                fc.append(edge)
                fv.append(1.)
                signal = signals[j, m]
                ur.append(signal)
                uc.append(edge)
                uv.append(-challenge[x, m])
                if m != k-1:
                    ur.append(n*k+j*(k-1)+m)
                    uc.append(edge)
                    uv.append(-continuation[j, m])
                edge += 1
            if j+1 < n:
                active.append((j, x, k))
                fr.extend([source, *range((j+1)*21, (j+2)*21)])
                fc.extend([edge]*22)
                fv.extend([1., *(-turn.chance)])
                edge += 1
    assert edge == nx
    for j in range(n):
        for m in range(k):
            signal = signals[j, m]
            ur.append(signal)
            uc.append(nx+signal)
            uv.append(1.)
            if m != k-1:
                ur.append(n*k+j*(k-1)+m)
                uc.append(nx+signal)
                uv.append(1.)
    flow = coo_matrix((fv, (fr, fc)), shape=(count['equalities'], variables)).tocsr()
    upper = coo_matrix((uv, (ur, uc)), shape=(count['inequalities'], variables)).tocsr()
    supply = np.zeros(count['equalities'])
    supply[:21] = turn.chance
    objective = np.r_[np.zeros(nx), -np.ones(n*k)]
    started = perf_counter()
    res = linprog(objective, A_eq=flow, b_eq=supply, A_ub=upper, b_ub=np.zeros(upper.shape[0]),
                  bounds=[(0., None)]*nx+[(None, None)]*(n*k), method='highs',
                  options={'dual_feasibility_tolerance': 1e-10, 'primal_feasibility_tolerance': 1e-10})
    elapsed = perf_counter()-started
    if not res.success:
        raise RuntimeError(res.message)
    sender = np.zeros((n, 21, k+1))
    sender[tuple(np.array(active).T)] = np.maximum(0., res.x[:nx])
    for j in range(n):
        mass = sender[j].sum(1, keepdims=True)
        legal = k+int(j+1 < n)
        fallback = np.r_[np.ones(legal)/legal, np.zeros(k+1-legal)]
        sender[j] = np.divide(sender[j], mass, out=np.broadcast_to(fallback, sender[j].shape).copy(),
                              where=mass > 0.)
    receiver = -res.ineqlin.marginals[:n*k].reshape(n, k)
    receiver = np.clip(receiver, 0., 1.)
    receiver[:, -1] = 1.
    error = max(np.abs(flow@res.x-supply).max(), (upper@res.x).max())
    return -float(res.fun), (sender, receiver), dict(count, nonzeros=flow.nnz+upper.nnz,
                                                    highs_iterations=res.nit, solve_seconds=elapsed,
                                                    max_primal_residual=float(error))


def best_sender(turn, receiver, continuation, q):
    """Independent Bellman maximization against a fixed receiver."""
    chance_value = 0
    n, k = turn.throws, turn.claims
    sign = turn.challenge()
    if isinstance(q[0], Fraction):
        sign = np.vectorize(Fraction, otypes=[object])(sign)
    for j in range(n-1, -1, -1):
        outcomes = []
        for x in range(21):
            options = [receiver[j, m]*sign[x, m]+(1-receiver[j, m])*continuation[j, m]
                       for m in range(k)]
            if j+1 < n:
                options.append(chance_value)
            outcomes.append(max(options))
        chance_value = sum(w*v for w, v in zip(q, outcomes, strict=True))
    return chance_value


def best_receiver(turn, sender, continuation, q):
    """Independent signal masses and minimizing choice at each receiver row."""
    total = 0
    carry = 1
    n, k = turn.throws, turn.claims
    sign = turn.challenge()
    if isinstance(q[0], Fraction):
        sign = np.vectorize(Fraction, otypes=[object])(sign)
    for j in range(n):
        private_mass = [carry*w for w in q]
        for m in range(k):
            mass = sum(private_mass[x]*sender[j, x, m] for x in range(21))
            challenged = sum(private_mass[x]*sender[j, x, m]*sign[x, m] for x in range(21))
            total += challenged if m == k-1 else min(challenged, mass*continuation[j, m])
        carry = sum(private_mass[x]*sender[j, x, k] for x in range(21))
    return total


def as_exact(policy, sender):
    out = np.empty(policy.shape, dtype=object)
    if sender:
        for index in np.ndindex(policy.shape[:-1]):
            row = [Fraction(float(x)) for x in policy[index]]
            denominator = sum(row)
            out[index] = [x/denominator for x in row]
    else:
        for index in np.ndindex(policy.shape):
            out[index] = Fraction(float(policy[index]))
    return out


def best_response_interval(profile, exact=False):
    """Global exploitability against independently optimizing either physical seat."""
    q = tuple(Fraction(m, 36) for m in MULTIPLICITIES) if exact else PROBABILITIES
    upper, lower = {}, {}
    for c, n in states():
        turn = Turn(c, n)
        p, d = profile[c, n]
        if exact:
            p, d = as_exact(p, True), as_exact(d, False)
        # Accept swaps roles. At an upper-bound node the defender is fixed,
        # and at a lower-bound node the sender is fixed.
        upper[c, n] = best_sender(turn, d, turn.continuation(lower), q)
        lower[c, n] = best_receiver(turn, p, turn.continuation(upper), q)
    return lower[START], upper[START]


def equilibrium():
    values, profiles, work = {}, {}, {}
    for key in states():
        turn = Turn(*key)
        continuation = turn.continuation(values)
        value, profile, stats = local_lp(turn, continuation)
        p, d = profile
        lo = best_receiver(turn, p, continuation, PROBABILITIES)
        hi = best_sender(turn, d, continuation, PROBABILITIES)
        if max(abs(lo-value), abs(hi-value)) > 1e-9:
            raise AssertionError((key, lo, value, hi))
        values[key], profiles[key] = value, profile
        work[key] = dict(stats, independent_local_gap=float(hi-lo), value=value)
    return values, profiles, work


def profile_values(profile):
    """Value of the supplied profile to the next roller at each reduced entry."""
    values = {}
    for c, n in states():
        turn = Turn(c, n)
        p, d = profile[c, n]
        payoff = turn.challenge()
        continuation = turn.continuation(values)
        cprob = d[:, None, :]
        combined = cprob*payoff[None, :, :]+(1-cprob)*continuation[:, None, :]
        value = 0.
        carry = 1.
        for j in range(n):
            mass = carry*turn.chance[:, None]*p[j]
            value += float((mass[:, :-1]*combined[j]).sum())
            carry = float(mass[:, -1].sum())
        values[c, n] = value
    return values


def profile_value(profile):
    """Value to the first roller under the supplied strategies for both roles."""
    return profile_values(profile)[START]
