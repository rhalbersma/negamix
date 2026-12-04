# SPDX-License-Identifier: BSL-1.0
"""G5-EQ part C: S1 (#137 Sim, unchanged) with three exact-equilibrium selections, each followed by the #137
counterfactual completion: orig (CompletedLP, #139), secondary (fixed generic functional over Y*), proximal
(min L1 distance to the previous continuation realization over Y*, secondary tie-break). LD4 primary, LP3 control."""
import sys, json, time
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g1', 'g4', 'g5', 'g5x', 'g5r', 'g5rr'): sys.path.insert(0, str(here.parent / d))
sys.path.insert(0, str(here))
import numpy as np
from c5_efg import Leduc
from c5_warm import efg
from ld4_game import LD4
from g1_depth_limited import Eval
from g5_selective_schedules import design, Costs
from g5x_diagnostics import slope
from g5r_reference import Sim, CompletedLP
from g5eq_select import SelectingLP

GAMES = {'LD4': (LD4, 160, 'g5rr/g5rr_LD4.json'), 'LP3': (Leduc, 200, 'g5rr/g5rr_LP3.json')}
TH = (0.3, 0.2, 0.1, 0.05)

def run(name, mode):
    gm, T, refp = GAMES[name]; G = efg(gm()); ev = Eval(G); S, _, _ = design(name, G); trunk = [set(S[0]), set(S[1])]
    c = Costs(G).counts(trunk); s = Sim(G, ev, trunk, 'S1')
    s.resolver = CompletedLP(G, ev, trunk) if mode == 'orig' else SelectingLP(G, ev, trunk, mode)
    cont = [[sq for sq in range(1, G.n[p]) if G.seq_iset[p][sq] not in trunk[p]] for p in (0, 1)]
    rows, acc, wa, wi, prev, smot, eqe = [], np.inf, 0., 0., None, [], []
    for t in range(1, T + 1):
        s.step()
        wa += 2 * (c['tt'] + c['bnd']) + 2 * c['ct'] + 2 * c['ct'] + 2 * c['ct'] + c['all'] + c['ts']
        wi += 2 * (c['tt'] + c['bnd']) + 2 * c['bnd'] + 2 * c['bnd'] + c['ts'] + c['bnd'] + c['ts']
        Wt = s.Wsum; L = s.ledger(); Dc = s.dcum(); xa, ya = s.avg()
        B = (L + s.Gam + s.Def) / Wt; Bc = (L + s.Gam + Dc) / Wt; nc = G.nashconv(xa, ya)
        assert nc <= Bc + 1e-9 * (1 + abs(Bc)) and Bc <= B + 1e-9 * (1 + abs(B)), (name, mode, t, nc, Bc, B)
        acc = min(acc, Bc); rows.append((t, wa, wi, nc, Bc, B, acc, L / Wt, s.Gam / Wt, s.Def / Wt, Dc / Wt))
        cur = [s.rho[p] for p in (0, 1)]
        if prev is not None:   # strategy motion of the continuation behaviour, realization-weighted at uniform trunk
            m = 0.
            for p in (0, 1):
                ra = G.realization(p, {**{i: np.full(len(G.iset[p][i]['seqs']), 1. / len(G.iset[p][i]['seqs'])) for i in trunk[p]}, **prev[p]})
                rb = G.realization(p, {**{i: np.full(len(G.iset[p][i]['seqs']), 1. / len(G.iset[p][i]['seqs'])) for i in trunk[p]}, **cur[p]})
                m += float(np.abs(rb[cont[p]] - ra[cont[p]]).sum())
            smot.append(m)
        prev = cur
    ref = None
    if mode == 'orig':
        r0 = [o for o in json.load(open(here.parent / refp)) if o['kind'] == 'S1'][0]['rows']
        ref = all(a[3] == b[3] and a[4] == b[4] for a, b in zip(rows, r0))
    rs = s.resolver; half = [r for r in rows if r[0] > T // 2]; ts = [r[0] for r in half]; n = len(s.pe) // 2
    return dict(name=name, mode=mode, T=T, rows=[list(map(float, r)) for r in rows], identical_to_139=ref,
                n_lp=rs.n_lp, fallbacks=getattr(rs, 'fallbacks', 0), lp_secs=rs.secs, n_completed=rs.n_completed, comp_secs=rs.comp_secs,
                eq_err_max=float(np.max(np.abs(rs.eq_err))) if getattr(rs, 'eq_err', None) else None,
                pe=float(np.mean(s.pe[n:])), tm=float(np.mean(s.tm[n:])), smot=float(np.mean(smot[n:])),
                slopes={k: slope(ts, [r[j] for r in half]) for k, j in (('NC', 3), ('bound', 4), ('ledger', 7))},
                hits=[next((r[0] for r in rows if r[6] <= th), None) for th in TH])

if __name__ == '__main__':
    res = []
    for name in sys.argv[1:] or ['LD4', 'LP3']:
        for mode in ('orig', 'secondary', 'proximal'):
            o = run(name, mode); res.append(o); r = o['rows'][-1]
            print(f"{name} {mode:9s}: NC {r[3]:.3e}  bound {r[4]:.3e}  accepted {r[6]:.3e}  ledger/W {r[7]:.3e}  Gamma/W {r[8]:.1e}"
                  f"  D/W {r[9]:.1e}; target motion {o['tm']:.3e}, strategy motion {o['smot']:.3e}, pred.err {o['pe']:.3e};"
                  f" slopes " + ', '.join(f"{k} {v:+.2f}" for k, v in o['slopes'].items()), flush=True)
            print(f"      rounds to accepted {TH}: {o['hits']}; LPs {o['n_lp']} ({o['lp_secs']:.1f} s), completed {o['n_completed']}"
                  f" ({o['comp_secs']:.1f} s); max |selected equilibrium error| {o['eq_err_max']}; tie-break fallbacks {o['fallbacks']}; identical to #139: {o['identical_to_139']}", flush=True)
        json.dump([o for o in res if o['name'] == name], open(here / f'g5eq_arms_{name}.json', 'w'))
