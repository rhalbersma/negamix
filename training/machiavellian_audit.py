# SPDX-License-Identifier: BSL-1.0
"""Machiavellian audit: optimizer-independent detection and repair of broken deterrents (docs/machiavellian-audit.md).

The detector uses only the current profile sigma, exact best responses computed from it, and the game. It never reads
observation numbers, an equilibrium or a reference policy.

For every public state o, the defender is the seat r acting at o and the exploiter is d = 1 - r, playing
tau = BR_d(sigma_r).

* D1, fixed exploiter ("local improvement against the exploiting opponent"), summed over r's information sets I at o:
    fixed continuation:  D1f(o) = sum_I x_r(I) [max_a q_tau(I, a) - sum_a sigma_r(a|I) q_tau(I, a)]
    re-optimized:        D1r(o) = sum_I x_r(I) [max_a Q*_tau(I, a) - sum_a sigma_r(a|I) q_tau(I, a)]
  q_tau are r's counterfactual action values against tau (the exploiter's and chance's reach weight them), with r's own
  continuation sigma_r below I (fixed), or r's best response to tau below I (Q*, re-optimized). x_r(I) is r's own reach.
  This is the improvement of u_r(., tau) when only o's rows (or o's subtree) change while tau stays fixed. It bounds the
  reduction of BR_d from above, but it need not vanish at an equilibrium: tau is one pure best response, which r could
  itself exploit.
* D2, re-optimizing exploiter (local minimax reduction): the exact reduction of the exploiter's best-response value when
  r's rows at o are re-chosen and the exploiter re-optimizes everywhere,
    D2(o) = BR_d(sigma_r) - min over sigma_r' (equal to sigma_r off o) of BR_d(sigma_r').
  r's continuation below o is held fixed behaviourally (D2), or re-optimized over r's whole subtree of o (D2sub).
  It is solved exactly as a sequence-form LP: r's region sequences are variables and the exploiter's best response is
  dualized. D2 >= 0, and D2 = 0 at every state of an exact equilibrium.
  Exploitability shares are reported in half-NashConv units: changing r's rows lowers exploitability by at most D/2.

Remedies on failing checkpoints:
  (a) ordinary continuation of dilated MMD, the control;
  (b) dilated MMD whose utility gradient for each seat is 0.99 x the gradient against the current opponent plus
      0.01 x the gradient against the opponent's exact best response, recomputed every `br_every` iterations. The mix
      is formed in sequence form (realization plans), so it is a gradient against a mixed opponent;
  (c) restricted minimax repair by double oracle. r is free only in the detector's region (r's rows in the subtree of
      the top D2 state); an LP minimizes the maximum over an archive of exploiting opponents; the exact best response
      to the repaired profile joins the archive; this repeats until it no longer improves.
"""

from argparse import ArgumentParser
import gzip
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from cpp_backend import contiguous
from mmd import Config, Mmd, checkpoints, normalize, random_policy
from tabular_offpath import Analysis, reference_policy

OUT = Path('results/machiavellian-audit')


class Audit:
    def __init__(self, name):
        self.an = an = Analysis(name)
        self.g = g = an.g
        h = g.native.history_arrays()
        term = np.flatnonzero(h['owners'] == -1)
        self.t_chance = h['chance'][term]
        self.t_payoff0 = h['payoff'][term]                 # seat-0 utility per terminal (native units)
        self.t_seq = h['seq'][:, term, :]                   # [seat, terminal, (info, action)]
        self.rows_of = [np.flatnonzero(g.seats == s) for s in (0, 1)]
        self.children = {}                                  # (row, action) -> child rows of the same seat
        for i in range(g.rows):
            pi_, pa = g.parents[i]
            if pi_ >= 0:
                self.children.setdefault((int(pi_), int(pa)), []).append(i)
        self.state_of_row = an.b.row_obs
        self.lp_solves = 0
        self.br_computations = 0

    # ----------------------------------------------------------------------------------------- basics
    def exploit(self, p):
        return self.g.exploit(p)

    def br_values(self, p):
        return self.g.best_responses(contiguous(p))

    def best_response(self, p, seat):
        self.br_computations += 1
        return self.an.best_response(p, seat)

    def own_reach(self, p):
        out = np.ones(self.g.rows)
        for i in range(self.g.rows):
            pi_, pa = self.g.parents[i]
            out[i] = 1. if pi_ < 0 else out[pi_]*p[pi_, pa]
        return out

    # ----------------------------------------------------------------------------------------- D1
    def d1(self, p):
        """Per public state: (D1 fixed continuation, D1 re-optimized continuation), defender = acting seat."""
        g, an = self.g, self.an
        fixed, reopt = np.zeros(an.nobs), np.zeros(an.nobs)
        x = self.own_reach(p)
        for r in (0, 1):
            d = 1 - r
            prof, _, _ = self.best_response(p, d)                    # (sigma_r, tau_d)
            _, q = g.native.counterfactual_values(contiguous(prof), r)
            _, qstar, _ = self.best_response(prof, r)                # r's best continuation against tau
            for i in self.rows_of[r]:
                n = g.counts[i]
                base = float(p[i, :n] @ q[i, :n])
                o = self.state_of_row[i]
                fixed[o] += x[i]*(q[i, :n].max() - base)
                reopt[o] += x[i]*(qstar[i, :n].max() - base)
        return fixed, reopt

    # ----------------------------------------------------------------------------------------- D2 (exact LP)
    def region_lp(self, p, region):
        """Sequence-form pieces for the defender r (seat of `region`) free on `region` rows, the rest fixed at p.
        Returns dict with variable index map and, per terminal, (variable index or -1, coefficient)."""
        g = self.g
        region = np.asarray(sorted(set(int(i) for i in region)))
        r = int(g.seats[region[0]])
        if not np.all(g.seats[region] == r):
            raise ValueError('region rows must belong to one seat')
        inR = np.zeros(g.rows, bool)
        inR[region] = True
        var = {}
        for i in region:
            for a in range(g.counts[i]):
                var[(int(i), a)] = len(var)
        # anchor (variable index or -1) and coefficient of each defender sequence
        anchor = np.full((g.rows, g.width), -1)
        coef = np.zeros((g.rows, g.width))
        row_anchor = np.full(g.rows, -1)
        row_coef = np.ones(g.rows)
        for i in self.rows_of[r]:
            pi_, pa = g.parents[i]
            if pi_ < 0:
                row_anchor[i], row_coef[i] = -1, 1.
            elif inR[pi_]:
                row_anchor[i], row_coef[i] = var[(int(pi_), int(pa))], 1.
            else:
                row_anchor[i], row_coef[i] = anchor[pi_, pa], coef[pi_, pa]
            for a in range(g.counts[i]):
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
        """Equality constraints sum_a x(I, a) = parent expression for region rows I."""
        g = self.g
        rows, cols, vals, rhs = [], [], [], []
        for k, i in enumerate(L['region']):
            for a in range(g.counts[i]):
                rows.append(k); cols.append(L['var'][(int(i), a)]); vals.append(1.)
            if L['row_anchor'][i] >= 0:
                rows.append(k); cols.append(L['row_anchor'][i]); vals.append(-L['row_coef'][i])
                rhs.append(0.)
            else:
                rhs.append(L['row_coef'][i])
        return rows, cols, vals, rhs

    def minimax(self, p, region):
        """Exact min over the region of BR_d (dual LP). Returns (min value, repaired profile, LP info)."""
        g = self.g
        L = self.region_lp(p, region)
        r, d = L['r'], 1 - L['r']
        sign = 1. if d == 0 else -1.
        w = sign*self.t_payoff0*self.t_chance                  # exploiter utility weight per terminal
        nx = L['nvar']
        drows = self.rows_of[d]
        vidx = {int(j): nx + k for k, j in enumerate(drows)}
        nv = nx + len(drows)
        dinfo, dact = self.t_seq[d, :, 0], self.t_seq[d, :, 1]
        # g_{Jb}(x) = const + lin . x ; empty-sequence terms go to the objective
        seqid = np.where(dinfo >= 0, dinfo*g.width + dact, -1)
        nseq = g.rows*g.width
        const = np.zeros(nseq + 1)
        lin_rows, lin_cols, lin_vals = [], [], []
        anc, cf = L['t_anchor'], L['t_coef']
        target = np.where(seqid >= 0, seqid, nseq)
        fixed = anc < 0
        np.add.at(const, target[fixed], (w*cf)[fixed])
        lin_rows = target[~fixed]
        lin_cols = anc[~fixed]
        lin_vals = (w*cf)[~fixed]
        lin = sparse.coo_matrix((lin_vals, (lin_rows, lin_cols)), shape=(nseq + 1, nx)).tocsr()
        # constraints: -v_J + sum_{J' in C(J,b)} v_J' + lin_{Jb} x <= -const_{Jb}
        A_rows, A_cols, A_vals, b = [], [], [], []
        k = 0
        for j in drows:
            for bb in range(g.counts[j]):
                s = j*g.width + bb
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
            if g.parents[j][0] < 0:
                c[vidx[int(j)]] = 1.
        erow = lin.getrow(nseq)
        c[erow.indices] += erow.data
        er, ec, ev, erhs = self.flow(L)
        Aeq = sparse.coo_matrix((ev, (er, ec)), shape=(len(L['region']), nv)).tocsr()
        bounds = [(0, None)]*nx + [(None, None)]*len(drows)
        res = linprog(c, A_ub=A, b_ub=np.asarray(b), A_eq=Aeq, b_eq=np.asarray(erhs), bounds=bounds, method='highs')
        self.lp_solves += 1
        if res.status != 0:
            raise RuntimeError(res.message)
        value = float(res.fun + const[nseq])
        return value, self.behavioural(p, L, res.x[:nx]), dict(variables=nv, constraints=k, region_rows=len(L['region']))

    def behavioural(self, p, L, x):
        out = p.copy()
        g = self.g
        for i in L['region']:
            n = g.counts[i]
            xs = np.array([x[L['var'][(int(i), a)]] for a in range(n)])
            tot = xs.sum()
            if tot > 1e-14:
                out[i, :n] = np.maximum(xs, 0.)/np.maximum(xs, 0.).sum()
        return out

    def d2(self, p, states=None, subtree=False):
        """Exact local minimax reduction per public state (defender = acting seat)."""
        an = self.an
        br = self.br_values(p)
        out = np.full(an.nobs, np.nan)
        for o in (range(an.nobs) if states is None else states):
            r = int(an.b.seat[o])
            if subtree:
                rows = [i for i in an.rows(an.subtree(o)) if self.g.seats[i] == r]
            else:
                rows = an.rows_at[o]
            if not len(rows):
                continue
            val, _, _ = self.minimax(p, rows)
            out[o] = br[1 - r] - val
        return out

    # ----------------------------------------------------------------------------------------- ranking
    def rank(self, p, lp=True, lp_states=None):
        e = self.exploit(p)
        f, ro = self.d1(p)
        rec = dict(exploit=e, d1_fixed=f.tolist(), d1_reopt=ro.tolist())
        if lp:
            rec['d2'] = self.d2(p, states=lp_states).tolist()
            rec['d2sub'] = self.d2(p, states=lp_states, subtree=True).tolist()
        return rec

    def top(self, values, k=10):
        v = np.nan_to_num(np.asarray(values, float), nan=-np.inf)
        order = np.argsort(-v, kind='stable')
        return [(int(o), self.an.labels[o], float(v[o])) for o in order[:k]]

    @staticmethod
    def rank_of(values, o):
        v = np.nan_to_num(np.asarray(values, float), nan=-np.inf)
        return int(1 + np.sum(v > v[o]))

    # ----------------------------------------------------------------------------------------- remedy (c)
    def double_oracle(self, p, region, rounds=50, tol=1e-12):
        """Restricted minimax over `region` against an expanding archive of exact exploiter best responses."""
        g = self.g
        L = self.region_lp(p, region)
        r, d = L['r'], 1 - L['r']
        sign = 1. if d == 0 else -1.
        w = sign*self.t_payoff0*self.t_chance
        anc, cf = L['t_anchor'], L['t_coef']
        nx = L['nvar']
        er, ec, ev, erhs = self.flow(L)
        cur = p.copy()
        archive, trace = [], []
        start = time.perf_counter()
        for k in range(rounds):
            prof, _, _ = self.best_response(cur, d)
            yreal = self.own_reach(prof)[:, None]*prof           # exploiter realization plan (its rows)
            dinfo, dact = self.t_seq[d, :, 0], self.t_seq[d, :, 1]
            yz = np.where(dinfo >= 0, yreal[np.where(dinfo >= 0, dinfo, 0), np.where(dinfo >= 0, dact, 0)], 1.)
            br_value = self.br_values(cur)[d]
            if archive and br_value <= trace[-1]['lp_value'] + tol:
                trace.append(dict(round=k, archive=len(archive), br_value=br_value, exploit=self.exploit(cur),
                                  lp_value=trace[-1]['lp_value'], converged=True))
                break
            wy = w*yz*cf
            cvec = np.zeros(nx)
            np.add.at(cvec, anc[anc >= 0], wy[anc >= 0])
            archive.append((cvec, float(wy[anc < 0].sum())))
            # min t s.t. c_k x + e_k <= t
            nv = nx + 1
            A = np.zeros((len(archive), nv))
            bub = np.zeros(len(archive))
            for m, (cv, ek) in enumerate(archive):
                A[m, :nx] = cv
                A[m, nx] = -1.
                bub[m] = -ek
            Aeq = sparse.coo_matrix((ev, (er, ec)), shape=(len(L['region']), nv)).tocsr()
            obj = np.zeros(nv)
            obj[nx] = 1.
            res = linprog(obj, A_ub=A, b_ub=bub, A_eq=Aeq, b_eq=np.asarray(erhs),
                          bounds=[(0, None)]*nx + [(None, None)], method='highs')
            self.lp_solves += 1
            cur = self.behavioural(p, L, res.x[:nx])
            trace.append(dict(round=k, archive=len(archive), lp_value=float(res.fun), br_value_before=br_value,
                              exploit=self.exploit(cur)))
        return cur, trace, time.perf_counter() - start


# --------------------------------------------------------------------------------------------- MMD with BR feedback
class MixedMmd:
    """Dilated MMD (simultaneous, copy magnet) in Python on the native primitives, with each seat's utility gradient
    taken against the sequence-form mixture (1 - lam) sigma_opp + lam BR_opp(sigma)."""

    def __init__(self, audit, cfg, state, lam=0., br_every=10):
        self.A, self.cfg, self.lam, self.br_every = audit, cfg, lam, br_every
        self.policy = contiguous(state['policy'].copy())
        self.log_policy = contiguous(state['log_policy'].copy())
        self.magnet = contiguous(state['magnet'].copy())
        with np.errstate(divide='ignore'):   # Euclidean magnets may hold exact zeros; their logs are unused
            lm = np.log(np.where(audit.g.legal, self.magnet, 1.))
        self.log_magnet = contiguous(np.where(audit.g.legal & np.isfinite(lm), lm, 0.))
        self.average = state['average'].copy()
        self.t = int(state['t'])
        self.traversals = 0
        self.br = None

    def mixed_opponent(self, p, brs, seat):
        """Behavioural strategy of `seat`'s opponent whose realization plan mixes p and its best response."""
        A = self.A
        d = 1 - seat
        out = p.copy()
        if self.lam == 0.:
            return out
        rows = A.rows_of[d]
        xp = A.own_reach(p)[:, None]*p
        xb = A.own_reach(brs[d])[:, None]*brs[d]
        xm = (1 - self.lam)*xp + self.lam*xb
        tot = xm[rows].sum(1, keepdims=True)
        out[rows] = np.where(tot > 0, xm[rows]/np.where(tot > 0, tot, 1.), p[rows])
        return out

    def step(self):
        A, cfg = self.A, self.cfg
        g = A.g
        eta, alpha = cfg.eta, cfg.alpha
        if self.lam > 0 and (self.br is None or self.t % self.br_every == 0):
            self.br = {d: A.best_response(self.policy, d)[0] for d in (0, 1)}
            self.traversals += 2
        grads = {}
        for seat in (0, 1):
            opp = self.mixed_opponent(self.policy, self.br, seat) if self.lam > 0 else self.policy
            grad, _ = g.native.sequence_values(contiguous(opp))
            self.traversals += 1
            grads[seat] = grad
            if self.lam == 0.:
                grads[1 - seat] = grad
                break
        new_p, new_lp = self.policy.copy(), self.log_policy.copy()
        for seat in (0, 1):
            _, gt = g.native.mmd_psi(self.policy, self.log_policy, seat, cfg.mirror)
            _, gr = g.native.mmd_psi(self.magnet, self.log_magnet, seat, cfg.mirror)
            ell = contiguous(-eta*grads[seat] - gt - alpha*eta*gr)
            pi, lpi, _ = g.native.mmd_prox(ell, 1. + alpha*eta, seat, cfg.mirror)
            rows = g.seats == seat
            new_p[rows] = pi[rows]
            if cfg.mirror == 'entropy':
                new_lp[rows] = lpi[rows]
        self.policy, self.log_policy = contiguous(new_p), contiguous(new_lp)
        self.t += 1
        if self.t % cfg.magnet_every == 0:
            self.magnet = self.policy.copy()
            self.log_magnet = self.log_policy.copy()
        self.average += A.own_reach(self.policy)[:, None]*self.policy


# --------------------------------------------------------------------------------------------- experiments
CONFIGS = {
    'dil-ent': Config(eta=3., alpha=.01, magnet='copy', magnet_every=167),
    'dil-euc': Config(mirror='euclidean', eta=.3, alpha=.1, magnet='copy', magnet_every=167),
}


def snapshot_points(total, per_decade):
    return sorted(set(checkpoints(total, per_decade)))


def detection_trajectories(audit, game, suspect, iterations, per_decade, starts, out, lp=True, pdcfr=0):
    """Re-run the archived configurations, auditing log-spaced snapshots."""
    rows = []
    for name, cfg in CONFIGS.items():
        for start in starts:
            init = None if start == 'uniform' else random_policy(audit.g.counts, audit.g.width, 1)
            solver = Mmd(audit.g, cfg, init=init)
            for t in snapshot_points(iterations, per_decade):
                solver.advance(t - solver.t)
                rows.append(audit_row(audit, solver.played(), f'{name} {start}', t, suspect, lp,
                                      average=solver.average_policy()))
                show(rows[-1])
            write(out / f'detection-{game}.jsonl.gz', rows)
    if pdcfr:
        g = audit.g
        p = contiguous(np.where(g.legal, 1., 0.)/g.legal.sum(1, keepdims=True))
        state = [p, contiguous(np.zeros_like(p)), contiguous(np.zeros_like(p)), contiguous(np.zeros_like(p))]
        t = 0
        for point in snapshot_points(pdcfr, 2):
            g.native.advance(*state, t, point, 'pdcfr+')
            t = point
            rows.append(audit_row(audit, state[0].copy(), 'pdcfr+ current', t, suspect, lp,
                                  average=normalize(state[2], g.counts)))
            show(rows[-1])
        write(out / f'detection-{game}.jsonl.gz', rows)
    return rows


def audit_row(audit, p, label, t, suspect, lp, average=None, states=None):
    start = time.perf_counter()
    lp0, br0 = audit.lp_solves, audit.br_computations
    rec = audit.rank(p, lp=lp, lp_states=states)
    e = rec['exploit']
    row = dict(label=label, t=t, exploit=e, exploit_average=audit.exploit(average) if average is not None else None,
               audit_seconds=time.perf_counter() - start, lp_solves=audit.lp_solves - lp0,
               br_computations=audit.br_computations - br0)
    for key in ('d1_fixed', 'd1_reopt', 'd2', 'd2sub'):
        if key not in rec:
            continue
        v = np.asarray(rec[key])
        row[key] = rec[key]
        row[f'{key}_top'] = audit.top(v, 5)
        row[f'{key}_suspect_rank'] = audit.rank_of(v, suspect)
        row[f'{key}_suspect'] = float(v[suspect])
        row[f'{key}_top_share'] = float(np.nanmax(v)/2/e) if e > 0 else None
    return row


def show(row):
    def part(k):
        if f'{k}_top' not in row:
            return ''
        o, lab, v = row[f'{k}_top'][0]
        return '%s top %d %s %.1e (%.0f%% of E) suspect #%d %.1e | ' % (
            k, o, lab, v, 100*(row[f'{k}_top_share'] or 0), row[f'{k}_suspect_rank'], row[f'{k}_suspect'])
    print('%-18s t %6d E %.2e | %s%s%s%s%.1fs' % (row['label'], row['t'], row['exploit'], part('d1_fixed'),
                                                  part('d1_reopt'), part('d2'), part('d2sub'), row['audit_seconds']),
          flush=True)


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + '\n')


def remedies(audit, game, label, state, suspect, iterations, out, br_every=10, record_every=None):
    """(a) continuation, (b) 1% BR-feedback MMD, (c) double-oracle restricted repair, from one failing state."""
    cfg = CONFIGS[label.split()[0]]
    results = {}
    p0 = normalize(state['policy'], audit.g.counts)
    rec0 = audit_row(audit, p0, f'{label} start', state['t'], suspect, lp=True)
    show(rec0)
    results['start'] = rec0
    record_every = record_every or max(1, iterations//20)
    for lam, name in ((0., 'a continuation'), (.01, 'b 1% BR feedback')):
        audit.br_computations = 0
        m = MixedMmd(audit, cfg, state, lam=lam, br_every=br_every)
        tr, t0 = [], time.perf_counter()
        tail = []
        for k in range(iterations):
            m.step()
            if (k + 1) % record_every == 0 or k + 1 == iterations:
                p = m.policy
                v = audit.d2(p, states=[suspect])
                tr.append(dict(t=m.t, exploit=audit.exploit(p),
                               exploit_average=audit.exploit(normalize(m.average, audit.g.counts)),
                               d2_suspect=float(v[suspect]), seconds=time.perf_counter() - t0))
            if k + 1 > .9*iterations and (k + 1) % cfg.magnet_every == 0:
                tail.append(audit.exploit(m.policy))
        final = audit_row(audit, m.policy, f'{label} {name}', m.t, suspect, lp=True)
        show(final)
        lt = np.log10(np.maximum(tail, 1e-300)) if tail else np.zeros(1)
        results[name] = dict(trace=tr, final=final, seconds=time.perf_counter() - t0, traversals=m.traversals,
                             history_visits=int(m.traversals*audit.g.histories),
                             br_computations=audit.br_computations, lam=lam, br_every=br_every,
                             tail=dict(epochs=len(tail), log10_std=float(lt.std()),
                                       max_over_min=float(10**(lt.max() - lt.min()))))
    # (c) region = defender rows in the subtree of the top D2 state; repeat for the next top states (budget 3)
    cur = p0.copy()
    regions = []
    t0 = time.perf_counter()
    audit.lp_solves = 0
    audit.br_computations = 0
    for k in range(3):
        d2 = audit.d2(cur)
        o = int(np.nanargmax(d2))
        if not d2[o] > 1e-12:
            break
        r = int(audit.an.b.seat[o])
        region = [i for i in audit.an.rows(audit.an.subtree(o)) if audit.g.seats[i] == r]
        before = audit.exploit(cur)
        cur, trace, secs = audit.double_oracle(cur, region)
        regions.append(dict(state=o, label=audit.an.labels[o], d2=float(d2[o]), region_rows=len(region),
                            exploit_before=before, exploit_after=audit.exploit(cur), archive=trace[-1]['archive'],
                            rounds=len(trace), seconds=secs, trace=trace))
        print('   (c) region %d %s d2 %.2e rows %d: E %.2e -> %.2e archive %d' % (
            o, audit.an.labels[o], d2[o], len(region), before, regions[-1]['exploit_after'], trace[-1]['archive']),
            flush=True)
    final = audit_row(audit, cur, f'{label} c double oracle', state['t'], suspect, lp=True)
    show(final)
    results['c double oracle'] = dict(regions=regions, final=final, seconds=time.perf_counter() - t0,
                                      lp_solves=audit.lp_solves, br_computations=audit.br_computations)
    (out / f'remedies-{game}-{label.replace(" ", "_")}.json').write_text(json.dumps(results, indent=1, default=float))
    return results


def leduc_state(path):
    d = np.load(path)
    return dict(policy=d['final_policy'], log_policy=d['final_log_policy'], magnet=d['final_magnet'],
                average=d['final_average'], t=int(d['final_t']))


def regenerate(audit, name, t, init=None):
    """Re-run an archived configuration to iteration t to recover its full state (not archived)."""
    s = Mmd(audit.g, CONFIGS[name], init=init)
    s.advance(t)
    return dict(policy=s.policy.copy(), log_policy=s.log_policy.copy(), magnet=s.magnet.copy(),
                average=s.average.copy(), t=t)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('detect-leduc', 'detect-ld6', 'controls', 'remedy-leduc', 'remedy-ld6',
                                          'neural-leduc', 'neural-ld6'))
    parser.add_argument('--iterations', type=int, default=20000)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == 'detect-leduc':
        a = Audit('leduc')
        detection_trajectories(a, 'leduc', 53, 200000, 3, ('uniform', 'random1'), OUT, pdcfr=20000)
    elif args.stage == 'detect-ld6':
        a = Audit('ld6')
        detection_trajectories(a, 'ld6', 2, 20000, 3, ('uniform',), OUT, pdcfr=2000)
    elif args.stage == 'controls':
        negative_controls()
    elif args.stage == 'remedy-leduc':
        a = Audit('leduc')
        for name, path in (('dil-ent', 'dil-ent_copy_a.01_e3'), ('dil-euc', 'dil-euc_copy_a.1_e.3')):
            state = leduc_state(f'results/mmd-offpath/checkpoints/leduc-long/{path}.npz')
            remedies(a, 'leduc', f'{name} uniform 200k', state, 53, args.iterations, OUT)
    elif args.stage in ('neural-leduc', 'neural-ld6'):
        neural([args.stage.split('-')[1]])
    elif args.stage == 'remedy-ld6':
        a = Audit('ld6')
        for name in ('dil-ent', 'dil-euc'):
            state = regenerate(a, name, 737)
            remedies(a, 'ld6', f'{name} uniform t737', state, 2, args.iterations, OUT, record_every=args.iterations//10)


NEURAL = {   # archived own-strategy failures (#64 Leduc, #71 LD6): (game, checkpoint, documented failing state)
    'leduc A seed 42 (#64)': ('leduc', 'results/negamix-nnue/q3/A-equal/leduc-42/checkpoint.pt.gz', 53),
    'leduc E t1e-4 seed 0 (#64)': ('leduc', 'results/negamix-nnue/q3/E-t1e-4/leduc-0/checkpoint.pt.gz', 50),
    'ld6 A seed 42 (#71)': ('ld6', 'results/ld6-nnue/A-factors/ld6-42/checkpoint.pt.gz', 2),
    'ld6 D seed 0 (#71)': ('ld6', 'results/ld6-nnue/D-factors/ld6-0/checkpoint.pt.gz', 2),
}


def neural(games):
    """Detection only, read-only: the deployed own-strategy policy of archived neural checkpoints."""
    import torch
    from nnue_mechanism import contexts, load
    from nnue_loop import snapshot_targets
    torch.set_num_threads(1)
    rows = []
    audits = {}
    for label, (game, path, suspect) in NEURAL.items():
        if game not in games or not Path(path).exists():
            continue
        run = load(Path(path))
        snap = snapshot_targets(run.game, run.snapshot_policy(), run.setup.tremble, run.setup)
        own, _, _, _ = contexts(run, snap)
        del run
        a = audits.setdefault(game, Audit(game))
        row = audit_row(a, normalize(own, a.g.counts), label, 0, suspect, lp=True)
        row['documented_state'] = suspect
        show(row)
        rows.append(row)
    write(OUT / f'neural-{"-".join(games)}.jsonl.gz', rows)


def negative_controls():
    """Converged references: Leduc PDCFR+ (20k average / current) and Q1; LD6 PDCFR+ and Q1."""
    rows = []
    for game, suspect, pols in (
            ('leduc', 53, {'pdcfr+ 20k average': lambda a: normalize(
                np.load('results/mmd-offpath/checkpoints/leduc/pdcfr+.npz')['average'], a.g.counts),
                           'pdcfr+ 20k current': lambda a: normalize(
                np.load('results/mmd-offpath/checkpoints/leduc/pdcfr+.npz')['current'], a.g.counts),
                           'q1 reference': lambda a: reference_policy()}),
            ('ld6', 2, {'pdcfr+ 20k current': lambda a: normalize(
                np.load('results/mmd-offpath/ld6/finals.npz')['pdcfr+_current'], a.g.counts),
                        'q1 reference 1e-6': lambda a: reference_policy('ld6')})):
        a = Audit(game)
        for label, f in pols.items():
            row = audit_row(a, f(a), f'{game} {label}', 0, suspect, lp=True)
            row['game'] = game
            show(row)
            rows.append(row)
    write(OUT / 'negative-controls.jsonl.gz', rows)


if __name__ == '__main__':
    main()
