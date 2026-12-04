# SPDX-License-Identifier: BSL-1.0
"""Fixture G2 (#124): feasibility and usefulness of interval caps at depth-limited frontiers, with EXACT
oracle-generated intervals (not neural confidence intervals). docs/g2-interval-caps.md.

For a fixed trunk profile and a depth-limited cut (balanced / unbalanced; KP13 and LP3):
  * reference continuation rho* = the LP-equilibrium continuation; B*_J = exact typed best-response value of seat i's
    boundary type J against rho*_{1-i} at the trunk's reach (counterfactual units);
  * oracle interval [vhat - e, vhat + e] containing B*_J, vhat = B* + e u (u ~ U[-1,1]); cap U_J = vhat + e;
    e_J = eta * M_J (degree-1 in rival reach) or eta * mean(M) (uniform, contrast);
  * re-solve: LP over the rival's continuation minimizing seat i's trunk certificate T_i(U) subject to the caps
    B_J(rho_{1-i}) <= U_J (search-audit S5.1: intervals as constraints); slack LP for feasibility;
  * checks: exact caps on the LP solution; validity BR_i <= T_i(U); usefulness T_i(U) <= T_i(B*) + maxplan sum (U - B*);
  * incompatible caps: individual per-type minima U^ind_J = min_rho B_J(rho) blended toward B*: joint slack vs lambda.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'c5'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'g1'))
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix
from c5_efg import Kuhn, Leduc
from c5_warm import efg
from g1_depth_limited import cut, boundary, Eval

class CapLP:
    def __init__(self, G, trunk, i, rival_trunk_beh):
        self.G, self.trunk, self.i = G, trunk, i; o = 1 - i; self.o = o
        self.bnd = set(boundary(G, trunk)[i])
        # rival realization of the trunk part (continuation part irrelevant for trunk sequences)
        full = {k: rival_trunk_beh[k] for k in range(len(G.iset[o]))}
        self.rfix = G.realization(o, full)
        self.Ai = G.A if i == 0 else -G.A.T.tocsr()
        self.nr = G.n[o]; self.nV = len(G.iset[i])
        self.rtrunk = np.zeros(self.nr, bool); self.rtrunk[0] = True
        for k, I in enumerate(G.iset[o]):
            if k in trunk[o]: self.rtrunk[I['seqs']] = True
        self.below = set()                                   # seat-i infosets at or below a boundary type
        for k in range(self.nV):
            if k in self.bnd: self.below.add(k)
            else:
                ps = G.iset[i][k]['parent']; pk = G.seq_iset[i][ps]
                if ps != 0 and pk in self.below: self.below.add(k)
    def solve(self, U, mode='min', target=None, M=None):
        """mode 'min': minimize T_i(U) s.t. caps; 'slack': minimize s s.t. B_J <= U_J + s M_J; 'one': minimize V_target
        (no caps). Returns (status, objective, rival realization)."""
        G, i, o = self.G, self.i, self.o
        nr, nV = self.nr, self.nV; ns = 1; N = nr + nV + ns
        rows, b_ub = [], []; Aub = lil_matrix((sum(len(I['seqs']) for I in G.iset[i]) + len(self.bnd), N))
        r = 0; Ai = self.Ai.tolil()
        for k, I in enumerate(G.iset[i]):
            for sq in I['seqs']:
                row = Ai.rows[sq]; dat = Ai.data[sq]
                for c, v in zip(row, dat): Aub[r, c] += v                      # g[sq] = Ai[sq,:] r
                const = 0.
                for K in G.children[i][sq]:
                    if K in self.bnd and k not in self.below and mode != 'brmin': const += U[K]   # trunk leaf: cap
                    else: Aub[r, nr + K] += 1.
                Aub[r, nr + k] -= 1.; b_ub.append(-const); r += 1
        for J in self.bnd:                                                     # caps
            if mode == 'one': b_ub.append(1e9); r += 1; continue
            Aub[r, nr + J] = 1.
            if mode == 'slack': Aub[r, N - 1] = -max(M[J], 1e-6 * max(M.values()))
            b_ub.append(U[J]); r += 1
        Aeq = lil_matrix((len(G.iset[o]) + nr, N)); b_eq = []; e = 0
        for k, I in enumerate(G.iset[o]):                                      # rival flow constraints
            if k in self.trunk[o]: continue
            for sq in I['seqs']: Aeq[e, sq] = 1.
            Aeq[e, I['parent']] -= 1.; b_eq.append(0.); e += 1
        for sq in range(nr):                                                    # fixed trunk part
            if self.rtrunk[sq]: Aeq[e, sq] = 1.; b_eq.append(self.rfix[sq]); e += 1
        Aeq = Aeq[:e]
        c = np.zeros(N)
        if mode in ('min', 'brmin'):
            row = Ai.rows[0]; dat = Ai.data[0]
            for cc, v in zip(row, dat): c[cc] += v
            for K in G.children[i][0]:
                if K in self.bnd and mode == 'min': pass
                else: c[nr + K] += 1.
        elif mode == 'slack': c[N - 1] = 1.
        else: c[nr + target] = 1.
        bounds = [(0, None)] * nr + [(None, None)] * nV + [((None, None) if mode == 'slack' else (0, 0))]
        res = linprog(c, A_ub=csr_matrix(Aub[:r]), b_ub=np.array(b_ub), A_eq=csr_matrix(Aeq), b_eq=np.array(b_eq),
                      bounds=bounds, method='highs')
        if res.status != 0: return res.status, None, None
        obj = res.fun
        if mode == 'min':
            obj += sum(U[K] for K in G.children[i][0] if K in self.bnd)
        return 0, obj, np.maximum(res.x[:nr], 0)

def trunk_cert(G, i, trunk, r_o, U):
    """T_i(U): seat i's trunk best-response value with leaves U at boundary types, actual payoffs elsewhere."""
    bnd = set(boundary(G, trunk)[i]); g = G.payoff_vec(i, r_o); V = np.zeros(len(G.iset[i])); q = g.copy()
    for k in range(len(G.iset[i]) - 1, -1, -1):
        I = G.iset[i][k]
        if k in bnd: V[k] = U[k]; continue
        if k not in trunk[i]: continue
        for sq in I['seqs']: q[sq] = g[sq] + sum(V[j] for j in G.children[i][sq])
        V[k] = float(q[I['seqs']].max())
    return g[0] + sum(V[j] for j in G.children[i][0])

def maxplan(G, i, trunk, leaf, own=None):
    """max over seat-i trunk plans (or the given own behaviour, on-policy) of sum_J reach(J) leaf[J]."""
    bnd = set(boundary(G, trunk)[i]); V = np.zeros(len(G.iset[i])); q = np.zeros(G.n[i])
    for k in range(len(G.iset[i]) - 1, -1, -1):
        I = G.iset[i][k]
        if k in bnd: V[k] = leaf.get(k, 0.); continue
        if k not in trunk[i]: continue
        for sq in I['seqs']: q[sq] = sum(V[j] for j in G.children[i][sq])
        V[k] = float(q[I['seqs']].max()) if own is None else float(own[k] @ q[I['seqs']])
    return sum(V[j] for j in G.children[i][0])

def run(name, gm, etas=(.01, .1)):
    G = efg(gm); ev = Eval(G); rng = np.random.default_rng(3)
    eq = [G.behaviour(p, G.equilibrium(p)) for p in (0, 1)]
    print(f'\n{name}', flush=True)
    for kind in ('balanced', 'unbalanced'):
        tr = cut(G, name, kind); bnds = boundary(G, tr)
        trunks = {'eq': eq,
                  'pert': [{k: (.8 * v + .2 * rng.dirichlet(np.ones(len(v))) if k in tr[p] else v) for k, v in eq[p].items()} for p in (0, 1)],
                  'tiny': [{k: ((v + 1e-6) / (v + 1e-6).sum() if k in tr[p] else v) for k, v in eq[p].items()} for p in (0, 1)]}
        print(f'  {kind}: boundary types per seat {len(bnds[0])}/{len(bnds[1])}; continuation infosets per seat'
              f' {len(G.iset[0]) - len(tr[0])}/{len(G.iset[1]) - len(tr[1])}', flush=True)
        for tk, tb in trunks.items():
            full = [G.realization(p, tb[p]) for p in (0, 1)]                     # trunk ⊕ rho*
            own = [G.realization(p, tb[p]) for p in (0, 1)]
            Bstar, Mass, Tref = [], [], []
            for i in (0, 1):
                _, _, V, Mm = ev.run(i, full[1 - i], tb[i], tr[i])
                Bstar.append({J: V[J] for J in bnds[i]}); Mass.append({J: Mm[J] for J in bnds[i]})
                Tref.append(trunk_cert(G, i, tr, full[1 - i], Bstar[i]))
            # reach statistics of boundary types
            stats = []
            for i in (0, 1):
                ownr = {J: own[i][G.iset[i][J]['parent']] for J in bnds[i]}
                z0 = sum(1 for J in bnds[i] if ownr[J] == 0); zt = sum(1 for J in bnds[i] if 0 < ownr[J] < 1e-4)
                m0 = sum(1 for J in bnds[i] if Mass[i][J] == 0); mt = sum(1 for J in bnds[i] if 0 < Mass[i][J] < 1e-4 * max(Mass[i].values()))
                stats.append(f'seat {i}: own reach 0/tiny {z0}/{zt}, rival mass 0/tiny {m0}/{mt}')
            print(f'    trunk {tk}: ' + '; '.join(stats) + f'; T(B*) = {Tref[0] + Tref[1]:.3e}', flush=True)
            for scheme in ('degree-1', 'uniform'):
                for eta in etas:
                    e, U = [None, None], [None, None]
                    for i in (0, 1):
                        if not bnds[i]: continue
                        mbar = np.mean([Mass[i][J] for J in bnds[i]])
                        e[i] = {J: eta * (Mass[i][J] if scheme == 'degree-1' else mbar) for J in bnds[i]}
                        U[i] = {J: Bstar[i][J] + e[i][J] * rng.uniform(-1, 1) + e[i][J] for J in bnds[i]}
                    for objective in ('min', 'brmin'):
                        out = []; cert = 0.; useful_ok = True; caps_ok = True; valid = True; feas = []; offshare = []
                        rho_new = [dict(tb[0]), dict(tb[1])]                   # default continuation: rho*
                        for i in (0, 1):
                            if not bnds[i]:
                                out.append(f'seat {i}: no boundary types (certificate = exact BR)'); continue
                            lp = CapLP(G, tr, i, tb[1 - i])
                            st, sl, _ = lp.solve(U[i], 'slack', M=Mass[i]); feas.append(sl if st == 0 else float('nan'))
                            st, Ti, rr = lp.solve(U[i], objective)
                            if st != 0: out.append(f'seat {i}: LP status {st}'); continue
                            o = 1 - i; bo = G.behaviour(o, rr)
                            bo = {k: (tb[o][k] if k in tr[o] else bo[k]) for k in range(len(G.iset[o]))}
                            ro = G.realization(o, bo); rho_new[o] = bo
                            _, _, V, _ = ev.run(i, ro, tb[i], tr[i])
                            caps_ok &= all(V[J] <= U[i][J] + 1e-7 * (1 + abs(U[i][J])) for J in bnds[i])
                            Tc = trunk_cert(G, i, tr, ro, U[i]); bri = G.br(i, ro)[0]
                            valid &= bri <= Tc + 1e-7
                            dU = {J: U[i][J] - Bstar[i][J] for J in bnds[i]}
                            mp = maxplan(G, i, tr, dU); op = maxplan(G, i, tr, dU, own=tb[i])
                            useful_ok &= Tc <= Tref[i] + mp + 1e-7
                            offshare.append((mp - op) / max(mp, 1e-300))
                            cert += Tc - bri
                        x0, y0 = G.realization(0, rho_new[0]), G.realization(1, rho_new[1])
                        nc = G.br(0, y0)[0] + G.br(1, x0)[0]; cert += nc
                        print(f'      {scheme:8s} eta={eta:<5} {"min T(U)" if objective == "min" else "min BR  "}:'
                              f' slack* {", ".join(f"{x:+.2e}" for x in feas)}; caps met {caps_ok};'
                              f' valid {valid}; useful {useful_ok}; NC {nc:.3e} <= T(U) {cert:.3e}'
                              f' (T(B*) {Tref[0] + Tref[1]:.3e}); off-path share {", ".join(f"{x:.2f}" for x in offshare)}'
                              + ('; ' + '; '.join(out) if out else ''), flush=True)
            # incompatible caps: individual minima, blended toward B*
            for i in (0, 1):
                if not bnds[i]: continue
                lp = CapLP(G, tr, i, tb[1 - i]); ind = {}
                for J in bnds[i]:
                    st, v, _ = lp.solve(Bstar[i], 'one', target=J); ind[J] = v if st == 0 else Bstar[i][J]
                gap = sum(Bstar[i][J] - ind[J] for J in bnds[i])
                row = []
                for lam in (0., .25, .5, .75, 1.):
                    U = {J: lam * Bstar[i][J] + (1 - lam) * ind[J] for J in bnds[i]}
                    st, s, _ = lp.solve(U, 'slack', M=Mass[i]); row.append(f'λ={lam}: {s:+.2e}' if st == 0 else f'λ={lam}: st{st}')
                print(f'      incompatible caps, seat {i} (individual minima; total gap to B* {gap:.2e}): joint slack* '
                      + ', '.join(row), flush=True)

if __name__ == '__main__':
    which = sys.argv[1:] or ['KP13', 'LP3']
    if 'KP13' in which: run('KP13', Kuhn(13))
    if 'LP3' in which: run('LP3', Leduc())
