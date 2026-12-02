# SPDX-License-Identifier: BSL-1.0
"""D2: exact local minimax reduction per public state (the strategic refinement oracle of S3).

Ported from `training/machiavellian_audit.py` (`Audit.region_lp`, `Audit.flow`, `Audit.minimax`, `Audit.d2`) on
branch claude/machiavellian-audit, frozen at 5ec65fe (rhalbersma/negamix#84; same authors, BSL-1.0). The sequence-form
LP is unchanged; its inputs (terminal chance, payoff and last own sequences in depth-first order, information-set rows,
public states) come from the native search module instead of the mmd-offpath module, and the HiGHS call is the same.
Additions: failed LPs are recorded (NaN, with the message) instead of aborting, work is counted (LP solves, best
responses, wall time), and `pairwise` evaluates joint regions of two same-seat public states (interaction diagnostic).

    D2(o) = BR_d(sigma_r) - min over sigma_r' (equal to sigma_r off o) of BR_d(sigma_r')

with defender r = the seat acting at public state o and exploiter d = 1 - r. The defender's rows at o are free; its
continuation below o is held fixed behaviourally; the exploiter re-optimizes everywhere (dualized best response).
D2 >= 0, D2 = 0 at every state of an exact equilibrium, and D2 / 2 is the exploitability reduction available by
changing the rows at o alone (in half-NashConv units).
"""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from native_search import contiguous, load


class D2Oracle:
    def __init__(self, name):
        self.ns = ns = load()
        self.name = name
        info = ns.game_info(name)
        self.counts, self.seats, self.parents = info['counts'], info['seats'], info['parents']
        self.width = info['width']
        self.rows = len(self.counts)
        self.groups = info['groups']
        self.paths = info['paths']
        self.nobs = len(self.paths)
        term = ns.terminals(name)
        self.t_chance = term['chance']
        self.t_payoff0 = term['payoff']
        self.t_seq = np.transpose(term['seq'], (1, 0, 2))       # [seat, terminal, (info, action)] as in #84
        self.rows_of = [np.flatnonzero(self.seats == s) for s in (0, 1)]
        self.rows_at = [np.flatnonzero(self.groups[:, 0] == o) for o in range(self.nobs)]
        self.obs_seat = np.array([self.seats[r[0]] if len(r) else -1 for r in self.rows_at])
        self.children = {}
        for i in range(self.rows):
            pi_, pa = self.parents[i]
            if pi_ >= 0:
                self.children.setdefault((int(pi_), int(pa)), []).append(i)
        self.lp_solves = 0
        self.lp_failures = 0
        self.br_computations = 0
        self.seconds = 0.

    def work(self):
        return dict(lp_solves=self.lp_solves, lp_failures=self.lp_failures, br_computations=self.br_computations,
                    seconds=self.seconds)

    def br_values(self, p):
        self.br_computations += 1
        return self.ns.best_responses(self.name, contiguous(p))

    # -------------------------------------------------------------------------------- #84 LP, unchanged
    def region_lp(self, p, region):
        region = np.asarray(sorted(set(int(i) for i in region)))
        r = int(self.seats[region[0]])
        if not np.all(self.seats[region] == r):
            raise ValueError('region rows must belong to one seat')
        inR = np.zeros(self.rows, bool)
        inR[region] = True
        var = {}
        for i in region:
            for a in range(self.counts[i]):
                var[(int(i), a)] = len(var)
        anchor = np.full((self.rows, self.width), -1)
        coef = np.zeros((self.rows, self.width))
        row_anchor = np.full(self.rows, -1)
        row_coef = np.ones(self.rows)
        for i in self.rows_of[r]:
            pi_, pa = self.parents[i]
            if pi_ < 0:
                row_anchor[i], row_coef[i] = -1, 1.
            elif inR[pi_]:
                row_anchor[i], row_coef[i] = var[(int(pi_), int(pa))], 1.
            else:
                row_anchor[i], row_coef[i] = anchor[pi_, pa], coef[pi_, pa]
            for a in range(self.counts[i]):
                if inR[i]:
                    anchor[i, a], coef[i, a] = var[(int(i), a)], 1.
                else:
                    anchor[i, a], coef[i, a] = row_anchor[i], row_coef[i]*p[i, a]
        info, act = self.t_seq[r, :, 0], self.t_seq[r, :, 1]
        has = info >= 0
        t_anchor = np.where(has, anchor[np.where(has, info, 0), np.where(has, act, 0)], -1)
        t_coef = np.where(has, coef[np.where(has, info, 0), np.where(has, act, 0)], 1.)
        return dict(r=r, region=region, var=var, nvar=len(var), t_anchor=t_anchor, t_coef=t_coef,
                    row_anchor=row_anchor, row_coef=row_coef, inR=inR)

    def flow(self, L):
        rows, cols, vals, rhs = [], [], [], []
        for k, i in enumerate(L['region']):
            for a in range(self.counts[i]):
                rows.append(k); cols.append(L['var'][(int(i), a)]); vals.append(1.)
            if L['row_anchor'][i] >= 0:
                rows.append(k); cols.append(L['row_anchor'][i]); vals.append(-L['row_coef'][i])
                rhs.append(0.)
            else:
                rhs.append(L['row_coef'][i])
        return rows, cols, vals, rhs

    def minimax(self, p, region):
        """Exact min over the region of BR_d (dual LP): (min value, repaired profile, LP size)."""
        L = self.region_lp(p, region)
        r, d = L['r'], 1 - L['r']
        sign = 1. if d == 0 else -1.
        w = sign*self.t_payoff0*self.t_chance
        nx = L['nvar']
        drows = self.rows_of[d]
        vidx = {int(j): nx + k for k, j in enumerate(drows)}
        nv = nx + len(drows)
        dinfo, dact = self.t_seq[d, :, 0], self.t_seq[d, :, 1]
        seqid = np.where(dinfo >= 0, dinfo*self.width + dact, -1)
        nseq = self.rows*self.width
        const = np.zeros(nseq + 1)
        anc, cf = L['t_anchor'], L['t_coef']
        target = np.where(seqid >= 0, seqid, nseq)
        fixed = anc < 0
        np.add.at(const, target[fixed], (w*cf)[fixed])
        lin = sparse.coo_matrix(((w*cf)[~fixed], (target[~fixed], anc[~fixed])), shape=(nseq + 1, nx)).tocsr()
        A_rows, A_cols, A_vals, b = [], [], [], []
        k = 0
        for j in drows:
            for bb in range(self.counts[j]):
                s = j*self.width + bb
                A_rows.append(k); A_cols.append(vidx[int(j)]); A_vals.append(-1.)
                for c in self.children.get((int(j), bb), []):
                    A_rows.append(k); A_cols.append(vidx[int(c)]); A_vals.append(1.)
                row = lin.getrow(s)
                A_rows.extend([k]*row.nnz); A_cols.extend(row.indices.tolist()); A_vals.extend(row.data.tolist())
                b.append(-const[s])
                k += 1
        A = sparse.coo_matrix((A_vals, (A_rows, A_cols)), shape=(k, nv)).tocsr()
        c = np.zeros(nv)
        for j in drows:
            if self.parents[j][0] < 0:
                c[vidx[int(j)]] = 1.
        erow = lin.getrow(nseq)
        c[erow.indices] += erow.data
        er, ec, ev, erhs = self.flow(L)
        Aeq = sparse.coo_matrix((ev, (er, ec)), shape=(len(L['region']), nv)).tocsr()
        bounds = [(0, None)]*nx + [(None, None)]*len(drows)
        res = linprog(c, A_ub=A, b_ub=np.asarray(b), A_eq=Aeq, b_eq=np.asarray(erhs), bounds=bounds, method='highs')
        self.lp_solves += 1
        if res.status != 0:
            self.lp_failures += 1
            raise RuntimeError(res.message)
        return float(res.fun + const[nseq]), self.behavioural(p, L, res.x[:nx]), dict(variables=nv, constraints=k)

    def behavioural(self, p, L, x):
        out = p.copy()
        for i in L['region']:
            n = self.counts[i]
            xs = np.array([x[L['var'][(int(i), a)]] for a in range(n)])
            if xs.sum() > 1e-14:
                out[i, :n] = np.maximum(xs, 0.)/np.maximum(xs, 0.).sum()
        return out

    # -------------------------------------------------------------------------------- scores
    def d2(self, p, states=None):
        """D2 per public state (NaN where the state has no rows or the LP failed); failures listed."""
        t0 = perf_counter()
        p = contiguous(p)
        br = self.br_values(p)
        out = np.full(self.nobs, np.nan)
        failures = {}
        for o in (range(self.nobs) if states is None else states):
            rows = self.rows_at[o]
            if not len(rows):
                continue
            r = int(self.obs_seat[o])
            try:
                val, _, _ = self.minimax(p, rows)
            except RuntimeError as error:
                failures[int(o)] = str(error)
                continue
            out[o] = br[1 - r] - val
        self.seconds += perf_counter() - t0
        return out, failures

    def pairwise(self, p, states):
        """Joint D2 of same-seat pairs among `states` (region = rows at both): the reduction available by re-choosing
        both together, against the sum of the single-state reductions (interaction diagnostic)."""
        t0 = perf_counter()
        p = contiguous(p)
        br = self.br_values(p)
        single, _ = self.d2(p, states)
        out = []
        for a_i, a in enumerate(states):
            for b in states[a_i + 1:]:
                if self.obs_seat[a] != self.obs_seat[b] or not len(self.rows_at[a]) or not len(self.rows_at[b]):
                    continue
                r = int(self.obs_seat[a])
                try:
                    val, _, _ = self.minimax(p, np.concatenate([self.rows_at[a], self.rows_at[b]]))
                except RuntimeError as error:
                    out.append(dict(pair=[int(a), int(b)], failed=str(error)))
                    continue
                joint = br[1 - r] - val
                out.append(dict(pair=[int(a), int(b)], joint=joint, single=[float(single[a]), float(single[b])],
                                interaction=joint - float(single[a] + single[b])))
        self.seconds += perf_counter() - t0
        return out
