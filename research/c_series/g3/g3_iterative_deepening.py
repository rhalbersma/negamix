# SPDX-License-Identifier: BSL-1.0
"""Fixture G3 (#124): iterative deepening with valid reuse under exact #88. docs/g3-iterative-deepening.md.

A depth-limited alternating #88 run (G1 machinery, exact typed-best-response leaves, CFR-D-style continuation re-solved
every round by K warm-started #88 iterations) deepens its trunk at round tau. Four arms at the deepening:

  cold      everything discarded (state, ledger, averages); clock restarts; new segment only
  reset+Q   clock restarts, trunk optimizer state (Q, Z) transported; averages and ledger restart
            (Theorem A: d_0 = 0 erases Q at the first update, so only Z's first policy survives)
  continue  nothing restarted: Q, Z, ledger, averages, clock continue; whole-history certificate (Theorem G2(a))
  reset+avg clock restarts, Q erased; the complete realization average is transported with fictitious weight W_tau and
            its historical ledger (Theorem G2(b), lambda = 1)

Every round records the certified bound (Theorem G1 / G2, exact leaves so D = 0), the accepted bound (best certified
deployment so far, anytime semantics), the exact NC (measurement only, not charged) and cumulative work in node
visits:
  trunk      2 x (trunk terminals + boundary leaf reads) per round
  oracle     2 x continuation terminals per round (exact BR leaves; a network replaces this in deployment)
  resolve    K x 2 x continuation terminals per round (the per-round continuation re-solve)
  accumulate own-sequence count of both seats per round (per-round continuation: full complete-profile accumulation)
  certify    trunk sequences per round (ledger; Gamma is free)
  transport  one-off copies at tau (Q, Z or ledger + averages), in sequences
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'c5'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'g1'))
import numpy as np
from c5_efg import Kuhn, Leduc
from c5_warm import efg
import g1_depth_limited as g1
from g1_depth_limited import cut, boundary, Eval, DL, Resolve, eq_rho

def region_counts(G, trunk):
    nt = 0; nc = 0
    for cp, s0, s1, u, pub in G.terms:
        i0, i1 = G.seq_iset[0][s0], G.seq_iset[1][s1]
        if (s0 == 0 or i0 in trunk[0]) and (s1 == 0 or i1 in trunk[1]): nt += 1
        else: nc += 1
    bnd = boundary(G, trunk)
    seqs_t = sum(len(G.iset[p][i]['seqs']) for p in (0, 1) for i in trunk[p])
    return dict(trunk_terms=nt, cont_terms=nc, bnd=len(bnd[0]) + len(bnd[1]), trunk_seqs=seqs_t, all_seqs=G.n[0] + G.n[1])

class Work:
    def __init__(self): self.parts = dict(trunk=0, oracle=0, resolve=0, accumulate=0, certify=0, transport=0)
    def round(self, c, k):
        self.parts['trunk'] += 2 * (c['trunk_terms'] + c['bnd']); self.parts['oracle'] += 2 * c['cont_terms']
        self.parts['resolve'] += k * 2 * c['cont_terms']; self.parts['accumulate'] += c['all_seqs']
        self.parts['certify'] += c['trunk_seqs']
    def total(self): return sum(self.parts.values())

def run(name, gm, tau, T, k, thresholds):
    G = efg(gm); ev = Eval(G); rng = np.random.default_rng(1)
    trA = cut(G, name, 'unbalanced' if name == 'KP13' else 'balanced')
    trB = cut(G, name, 'balanced' if name == 'KP13' else 'unbalanced')
    trB = [trA[p] | trB[p] for p in (0, 1)]
    cA, cB = region_counts(G, trA), region_counts(G, trB)
    print(f'\n{name}: deepen at round {tau} of {T}; CFR-D continuation, K = {k}; trunk terminals {cA["trunk_terms"]} -> '
          f'{cB["trunk_terms"]}, continuation terminals {cA["cont_terms"]} -> {cB["cont_terms"]}', flush=True)
    res = {}
    for arm in ('cold', 'reset+Q', 'continue', 'reset+avg', 'A only', 'B only'):
        start = trB if arm == 'B only' else trA
        s = DL(G, ev, start, eq_rho(G, rng, 0.), 'exact', 0., np.random.default_rng(7))
        s.resolver = Resolve(G, ev, start, k); work = Work(); old = None; trace = []; acc = np.inf
        for t in range(1, T + 1):
            if t == tau + 1 and arm not in ('A only', 'B only'):
                s.set_trunk(trB); s.resolver = Resolve(G, ev, trB, k)
                ntr = cB['trunk_seqs']
                if arm == 'cold':
                    s.reset_state(); s.sum_xf[:] = 0; s.sum_x[:] = 0; s.sum_y[:] = 0; s.Wsum = 0.; s.Gam = 0.; s.Def = 0.
                elif arm == 'reset+Q':
                    Q = [{i: q.copy() for i, q in s.Q[p].items()} for p in (0, 1)]
                    Z = [{i: z.copy() for i, z in s.Z[p].items()} for p in (0, 1)]
                    s.reset_state(); s.Q, s.Z = Q, Z
                    for p in (0, 1):
                        for i in s.trunk[p]:
                            for D in (s.Q, s.Z): D[p].setdefault(i, np.zeros(len(G.iset[p][i]['seqs'])))
                    s.sum_xf[:] = 0; s.sum_x[:] = 0; s.sum_y[:] = 0; s.Wsum = 0.; s.Gam = 0.; s.Def = 0.
                    work.parts['transport'] += 2 * ntr
                elif arm == 'reset+avg':
                    old = dict(xf=s.sum_xf.copy(), y=s.sum_y.copy(), W=s.Wsum, G=s.Gam + s.Def,
                               L=[{i: l.copy() for i, l in s.L[p].items()} for p in (0, 1)])
                    s.reset_state(); s.sum_xf[:] = 0; s.sum_x[:] = 0; s.sum_y[:] = 0; s.Wsum = 0.; s.Gam = 0.; s.Def = 0.
                    s.Lold, s.lam = old['L'], 1.
                    work.parts['transport'] += ntr + cA['all_seqs']
            s.step(); work.round(cB if arm == 'B only' or (t > tau and arm != 'A only') else cA, k)
            if old is not None:
                Wt = old['W'] + s.Wsum; xf = (old['xf'] + s.sum_xf) / Wt; y = (old['y'] + s.sum_y) / Wt
                B = (s.ledger() + old['G'] + s.Gam + s.Def) / Wt
            else:
                Wt = s.Wsum; xf, y = s.sum_xf / Wt, s.sum_y / Wt; B = (s.ledger() + s.Gam + s.Def) / Wt
            nc = G.nashconv(xf, y); assert nc <= B + 1e-9 * (1 + abs(B)), (arm, t, nc, B)
            acc = min(acc, B); trace.append((t, work.total(), B, acc, nc))
        res[arm] = (trace, dict(work.parts))
    # report
    for arm, (trace, parts) in res.items():
        post = [r for r in trace if r[0] > tau] if arm not in ('A only', 'B only') else trace
        hit = []
        for th in thresholds:
            w = next((r[1] for r in post if r[3] <= th), None); hit.append('-' if w is None else f'{w / 1e3:.0f}k')
        tot = sum(parts.values())
        share = ', '.join(f'{k} {v / tot:.0%}' for k, v in parts.items() if v)
        print(f'   {arm:9s}: bound at tau+1 {post[0][2]:.2e}, final bound {post[-1][2]:.2e} (accepted {post[-1][3]:.2e},'
              f' NC {post[-1][4]:.2e}); accepted bound <= {thresholds}: work {hit}; total {tot / 1e3:.0f}k [{share}]',
              flush=True)
    return res

if __name__ == '__main__':
    which = sys.argv[1:] or ['KP13', 'LP3']
    if 'KP13' in which: run('KP13', Kuhn(13), 60, 300, 8, (1e-3, 1e-5, 1e-7))
    if 'LP3' in which: run('LP3', Leduc(), 50, 200, 8, (0.25, 0.21, 0.2))
