# SPDX-License-Identifier: BSL-1.0
"""S5b: compact strategic commitments. Exact typed counterfactual values at boundary states and LP witnesses.

For a boundary state b of the depth-limited search, a defending seat r (whose continuation below b is to be
reconstructed) and the opponent d = 1 - r:

    CFV_b(c) = sum over d's entry information sets j at or below b with private channel c of BR_d(j)
             + sum over terminals below b at which d's last own sequence lies above b, with channel c, of w_d x_r

where BR_d(j) is d's counterfactual best-response value (d's own reach excluded, chance and r's complete-profile
realization included) and w_d = (+-1) payoff x chance. These are the opponent's typed counterfactual values at b
(Burch et al.; Moravcik et al.), one scalar per opponent type.

Monotonicity (fixed trunk): d's best-response value against r's complete strategy is a maximum over d's trunk
strategies of a function that is non-decreasing in every CFV_b(c) (d's trunk reach is non-negative). Replacing r's
continuation at every b by one whose CFV_b(c) <= U_b(c) for all c therefore cannot raise d's best response above the
same expression with U in place of CFV, and with U = CFV(oracle) it cannot exceed the oracle's.

Witness LP at (b, r, U) (exact sequence form, HiGHS): variables r's sequence-form realization below b (anchored at
the deployed trunk), d's best-response values at its information sets below b, and a margin eps;
minimize eps s.t. CFV_b(c) - U_b(c) <= eps for every channel c (the max-margin gadget of Moravcik et al. / Brown and
Sandholm in counterfactual units). eps <= 0 is a per-type certificate that the reconstruction meets the commitment.
"""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from native_search import contiguous, load


LP_OPTIONS = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)


class Exact:
    def __init__(self, name):
        self.ns = ns = load()
        self.name = name
        info = ns.game_info(name)
        self.counts, self.seats, self.parents = info['counts'], info['seats'], info['parents']
        self.width = info['width']
        self.groups = info['groups']
        self.rows = len(self.counts)
        self.paths = [tuple(p) for p in info['paths']]
        term = ns.terminals(name)
        self.t_chance, self.t_payoff = term['chance'], term['payoff']
        self.t_seq = term['seq']                                  # [terminal, seat, (info, action)]
        self.order = sorted(range(self.rows), key=lambda i: len(self.paths[self.groups[i, 0]]))
        self.children = {}
        for i in range(self.rows):
            j, a = self.parents[i]
            if j >= 0:
                self.children.setdefault((int(j), int(a)), []).append(i)
        # public state of a terminal: the deeper of the two last own information sets
        depth = np.array([len(self.paths[self.groups[i, 0]]) for i in range(self.rows)])
        last = self.t_seq[:, :, 0]
        d0 = np.where(last[:, 0] >= 0, depth[np.maximum(last[:, 0], 0)], -1)
        d1 = np.where(last[:, 1] >= 0, depth[np.maximum(last[:, 1], 0)], -1)
        self.t_info = np.where(d0 >= d1, last[:, 0], last[:, 1])
        if np.any(self.t_info < 0):
            raise ValueError('terminal without any decision')
        self.lp_solves = 0
        self.lp_seconds = 0.

    def under(self, obs):
        """Rows and terminals at or below public state obs."""
        base = self.paths[obs]
        k = len(base)
        row = np.array([self.paths[self.groups[i, 0]][:k] == base for i in range(self.rows)])
        term = row[self.t_info]
        return row, term

    def realization(self, p, seat):
        """Sequence-form realization x_seat[i, a] of seat's rows (complete profile p)."""
        x = np.zeros((self.rows, self.width))
        for i in self.order:
            if self.seats[i] != seat:
                continue
            j, a = self.parents[i]
            x[i] = (1. if j < 0 else x[j, a]) * p[i]
        return x

    def terminal_reach(self, x, seat):
        info, act = self.t_seq[:, seat, 0], self.t_seq[:, seat, 1]
        return np.where(info >= 0, x[np.maximum(info, 0), np.maximum(act, 0)], 1.)

    def channel(self, i):
        return int(self.groups[i, 1])

    def opponent_values(self, p, obs, r, row=None, term=None, attach=None):
        """Typed counterfactual best-response values {channel: value} of d = 1 - r at boundary obs against p.

        With a dict `attach`, also records for every channel d's last own sequence above obs ((-1, -1): none), where
        the channel's value enters d's best response over the trunk."""
        if row is None:
            row, term = self.under(obs)
        d = 1 - r
        xr = self.terminal_reach(self.realization(contiguous(p), r), r)
        w = (1. if d == 0 else -1.) * self.t_payoff * self.t_chance * xr
        reward = np.zeros((self.rows, self.width))
        out = {}
        dinfo, dact = self.t_seq[:, d, 0], self.t_seq[:, d, 1]
        for t in np.flatnonzero(term):
            i = dinfo[t]
            if i >= 0 and row[i]:
                reward[i, dact[t]] += w[t]
            else:
                c = self.channel(i) if i >= 0 else -1
                out[c] = out.get(c, 0.) + w[t]
                if attach is not None:
                    attach[c] = (int(i), int(dact[t])) if i >= 0 else (-1, -1)
        value = {}
        for i in reversed(self.order):
            if self.seats[i] != d or not row[i]:
                continue
            q = [reward[i, a] + sum(value[c] for c in self.children.get((i, a), [])) for a in range(self.counts[i])]
            value[i] = max(q)
        for i, v in value.items():
            j, _ = self.parents[i]
            if j < 0 or not row[j]:
                c = self.channel(i)
                out[c] = out.get(c, 0.) + v
                if attach is not None:
                    attach[c] = (int(j), int(self.parents[i][1])) if j >= 0 else (-1, -1)
        return out

    def trunk_best_response(self, p, d, boundary, values):
        """d's best-response value over the trunk (rows above every boundary state in `boundary`) when the typed
        counterfactual value of channel c at boundary obs is values[obs][c] (r = 1 - d plays p in the trunk).
        With values = the exact typed values against p this equals d's exact best response to p (checked); with an
        upper bound it is an exact certificate for any continuation meeting the bound (monotonicity)."""
        p = contiguous(p)
        r = 1 - d
        below = np.zeros(self.rows, bool)
        term_below = np.zeros(len(self.t_payoff), bool)
        for o in boundary:
            row, term = self.under(o)
            below |= row
            term_below |= term
        xr = self.terminal_reach(self.realization(p, r), r)
        w = (1. if d == 0 else -1.) * self.t_payoff * self.t_chance * xr
        reward = np.zeros((self.rows, self.width))
        const = 0.
        dinfo, dact = self.t_seq[:, d, 0], self.t_seq[:, d, 1]
        for t in np.flatnonzero(~term_below):
            if dinfo[t] >= 0:
                reward[dinfo[t], dact[t]] += w[t]
            else:
                const += w[t]
        for o in boundary:
            attach = {}
            exact = self.opponent_values(p, o, r, attach=attach)
            for c in exact:
                j, a = attach[c]
                v = values[o].get(c, 0.)
                if j >= 0:
                    if below[j]:
                        raise ValueError('attachment below a boundary state')
                    reward[j, a] += v
                else:
                    const += v
        value = {}
        for i in reversed(self.order):
            if self.seats[i] != d or below[i]:
                continue
            value[i] = max(reward[i, a] + sum(value[c] for c in self.children.get((i, a), []) if not below[c])
                           for a in range(self.counts[i]))
        return const + sum(v for i, v in value.items() if self.parents[i][0] < 0)

    def witness(self, p, obs, r, bound, normalize=True, probe_scale=1.):
        """Max-margin LP at boundary obs for seat r's continuation against per-channel bounds.

        Returns (profile with r's rows below obs replaced, eps, info). With `normalize`, constraint rows are divided
        by r's realization mass entering obs (the LP is homogeneous in it); zero mass leaves r's rows uniform.
        `probe_scale` multiplies that mass and the bounds (the same problem at a tiny range: a numerical probe)."""
        t0 = perf_counter()
        p = contiguous(p)
        d = 1 - r
        row, term = self.under(obs)
        region = np.flatnonzero(row & (self.seats == r))
        rd = [int(i) for i in np.flatnonzero(row & (self.seats == d))]
        out = p.copy()
        x_full = self.realization(p, r)
        # anchors: realization of r's sequences below obs as variables, above it fixed by p
        var = {}
        for i in region:
            for a in range(self.counts[i]):
                var[(int(i), a)] = len(var)
        tr = self.t_seq[:, r]
        anchor = np.full(len(self.t_payoff), -1)
        coef = np.ones(len(self.t_payoff))
        for t in np.flatnonzero(term):
            i, a = tr[t]
            if i >= 0 and row[i]:
                anchor[t] = var[(int(i), int(a))]
            elif i >= 0:
                coef[t] = x_full[i, a] * probe_scale
            else:
                coef[t] = probe_scale
        entry_mass = 0.
        flow_rows, flow_cols, flow_vals, flow_rhs = [], [], [], []
        for k, i in enumerate(region):
            for a in range(self.counts[i]):
                flow_rows.append(k); flow_cols.append(var[(int(i), a)]); flow_vals.append(1.)
            j, a = self.parents[i]
            if j >= 0 and row[j]:
                flow_rows.append(k); flow_cols.append(var[(int(j), int(a))]); flow_vals.append(-1.)
                flow_rhs.append(0.)
            else:
                m = (1. if j < 0 else x_full[j, a]) * probe_scale
                flow_rhs.append(m)
                entry_mass = max(entry_mass, m)
        if not len(region):  # r does not act below obs: nothing to reconstruct
            return out, 0., dict(variables=0, constraints=0, mass=0., seconds=0.)
        scale = 1. / entry_mass if (normalize and entry_mass > 0.) else 1.
        if entry_mass <= 0.:  # r never enters: its continuation cannot affect any payoff
            for i in region:
                out[i] = 0.
                out[i, :self.counts[i]] = 1. / self.counts[i]
            return out, 0., dict(variables=0, constraints=0, mass=0., seconds=perf_counter() - t0)
        flow_rhs = [v * scale for v in flow_rhs]
        nx = len(var)
        vidx = {i: nx + k for k, i in enumerate(rd)}
        ne = nx + len(rd)
        nv = ne + 1
        w = (1. if d == 0 else -1.) * self.t_payoff * self.t_chance
        dinfo, dact = self.t_seq[:, d, 0], self.t_seq[:, d, 1]
        A_rows, A_cols, A_vals, b = [], [], [], []
        seq_terms = {}
        chan_terms = {}
        for t in np.flatnonzero(term):
            i = dinfo[t]
            key = (int(i), int(dact[t])) if (i >= 0 and row[i]) else None
            if key is not None:
                seq_terms.setdefault(key, []).append(t)
            else:
                chan_terms.setdefault(self.channel(i) if i >= 0 else -1, []).append(t)

        def linear(ts, k):
            const = 0.
            for t in ts:
                if anchor[t] >= 0:
                    A_rows.append(k); A_cols.append(int(anchor[t])); A_vals.append(w[t] * coef[t])
                else:
                    const += w[t] * coef[t] * scale
            return const

        k = 0
        for i in rd:
            for a in range(self.counts[i]):
                const = linear(seq_terms.get((i, a), []), k)
                for c in self.children.get((i, a), []):
                    A_rows.append(k); A_cols.append(vidx[c]); A_vals.append(1.)
                A_rows.append(k); A_cols.append(vidx[i]); A_vals.append(-1.)
                b.append(-const)
                k += 1
        entries = {}
        for i in rd:
            j, _ = self.parents[i]
            if j < 0 or not row[j]:
                entries.setdefault(self.channel(i), []).append(i)
        channels = sorted(set(entries) | set(chan_terms))
        for c in channels:
            const = linear(chan_terms.get(c, []), k)
            for i in entries.get(c, []):
                A_rows.append(k); A_cols.append(vidx[i]); A_vals.append(1.)
            A_rows.append(k); A_cols.append(ne); A_vals.append(-1.)
            b.append(bound.get(c, 0.) * probe_scale * scale - const)
            k += 1
        A = sparse.coo_matrix((A_vals, (A_rows, A_cols)), shape=(k, nv)).tocsr()
        Aeq = sparse.coo_matrix((flow_vals, (flow_rows, flow_cols)), shape=(len(region), nv)).tocsr()
        cost = np.zeros(nv)
        cost[ne] = 1.
        bounds = [(0, None)] * nx + [(None, None)] * (len(rd) + 1)
        res = linprog(cost, A_ub=A, b_ub=np.asarray(b), A_eq=Aeq, b_eq=np.asarray(flow_rhs), bounds=bounds,
                      method='highs', options=LP_OPTIONS)
        self.lp_solves += 1
        if res.status != 0:
            raise RuntimeError(res.message)
        x = res.x[:nx]
        for i in region:
            n = self.counts[i]
            xs = np.maximum([x[var[(int(i), a)]] for a in range(n)], 0.)
            out[i] = 0.
            out[i, :n] = xs / xs.sum() if xs.sum() > 1e-300 else 1. / n
        seconds = perf_counter() - t0
        self.lp_seconds += seconds
        return out, float(res.fun) / scale / probe_scale, dict(variables=nv, constraints=k + len(region), mass=entry_mass,
                                                  seconds=seconds, channels=len(channels))
