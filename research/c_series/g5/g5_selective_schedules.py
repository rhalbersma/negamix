# SPDX-License-Identifier: BSL-1.0
"""Fixture G5 (#124): selective search schedules under exact certification. docs/g5-selective-schedules.md.

Depth-limited alternating #88 (G1 machinery) with a CFR-D continuation re-solved every round (K inner #88 iterations).
A trunk is a base cut S plus a set of expansion units (public subtrees, both seats). Schedules:

  balanced-shallow  S, fixed
  balanced-deep     S + all units, fixed (KP13 and LP3: the full game, plain #88, reference)
  unbalanced        S + a fixed half of the units
  deepening         S, then S + all units at T/4
  late-branch       S for T/4 rounds, then expand the half of the available units with the largest entry mass
                    (re-search)
  late-branch-rev   the same with the reverse ordering (ordering control)
  repair            certificate-driven: every T/6 rounds expand the unit with the largest continuation gap
                    sum_J (B_J - on-policy value at J); above a budget of half the units, shrink the trunk unit
                    with the smallest ledger share
  expand-shrink     S -> S + all units at T/3 -> unbalanced at 2T/3 (explicit shrinking test)

Every frontier change restarts the strategic clock (state, ledger, averages), re-initializes the continuation solver
(G4) and keeps the certified incumbent (accepted bound, anytime). Every round asserts NC <= certified bound.

Leaf families: exact (exact typed best-response leaves) and caps (synthetic sound caps: exact + eps (|xi_J| + 1/2) M_J,
eps = 0.05, so leaves upper-bound the best response and D = 0).

Cost models (node visits), recorded side by side on the same trajectory:
  actual     trunk 2 (trunk terminals + boundary) + oracle 2 cont terminals + resolve 2K cont terminals
             + accumulate all sequences + certify trunk sequences (+ ranking passes for selective schedules)
  idealized  COUNTERFACTUAL: a leaf (value and continuation) costs one unit per boundary type and seat; trunk and
             certification as actual; accumulation over trunk sequences and boundary types only.
"""
import sys, json
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g1', 'g4'): sys.path.insert(0, str(here.parent / d))
import numpy as np
from c5_efg import Kuhn, Leduc
from c5_warm import efg
from ld4_game import LD4
from g1_depth_limited import boundary, Eval, DL, Resolve, eq_rho

def nb(u): return 0 if u == '' else len(u.split(','))

def design(name, G):
    """Base cut S and units (name, rows per seat, prerequisite unit or None); the unbalanced half."""
    def rows(pred): return [frozenset(i for i in range(len(G.iset[p])) if pred(G.iset_pub[p][i])) for p in (0, 1)]
    if name == 'KP13':
        S = rows(lambda u: u == '')
        U = [('c', rows(lambda u: u == 'c'), None), ('b', rows(lambda u: u == 'b'), None),
             ('cb', rows(lambda u: u == 'cb'), 'c')]
        return S, U, ['c', 'cb']
    if name == 'LP3':
        S = rows(lambda u: '/' not in u)
        U = [(f'board{r}', rows(lambda u, r=r: '/' in u and f'[{r}]' in u), None) for r in range(3)]
        return S, U, ['board0']
    S = rows(lambda u: nb(u) < 2)
    U = [(f'first{b}', rows(lambda u, b=b: nb(u) == 2 and u.split(',')[0] == str(b)), None) for b in range(8)]
    U = [x for x in U if x[1][0] or x[1][1]]
    return S, U, [x[0] for x in U[:len(U) // 2]]

class Costs:
    def __init__(self, G): self.G = G; self.cache = {}
    def counts(self, trunk):
        key = (frozenset(trunk[0]), frozenset(trunk[1]))
        if key not in self.cache:
            G = self.G; nt = nc = 0
            for cp, s0, s1, u, pub in G.terms:
                i0, i1 = G.seq_iset[0][s0], G.seq_iset[1][s1]
                if (s0 == 0 or i0 in trunk[0]) and (s1 == 0 or i1 in trunk[1]): nt += 1
                else: nc += 1
            bnd = boundary(G, trunk); nbd = len(bnd[0]) + len(bnd[1])
            ts = sum(len(G.iset[p][i]['seqs']) for p in (0, 1) for i in trunk[p])
            self.cache[key] = dict(tt=nt, ct=nc, bnd=nbd, ts=ts, all=G.n[0] + G.n[1])
        return self.cache[key]
    def round(self, trunk, k):
        c = self.counts(trunk)
        act = dict(trunk=2 * (c['tt'] + c['bnd']), oracle=2 * c['ct'], resolve=2 * k * c['ct'], accumulate=c['all'],
                   certify=c['ts'])
        ide = dict(trunk=2 * (c['tt'] + c['bnd']), oracle=2 * c['bnd'], resolve=0,
                   accumulate=(c['ts'] + c['bnd']) if c['ct'] else c['all'], certify=c['ts'])
        return act, ide
    def ranking(self, trunk, passes):
        c = self.counts(trunk); return passes * (c['tt'] + c['ct']), passes * (c['tt'] + c['bnd'])

def run(name, gm, family, sched, T, k, eps=.05):
    G = efg(gm); ev = Eval(G); S, U, half = design(name, G); units = {u: (r, pre) for u, r, pre in U}
    cost = Costs(G)
    def trunk_of(active): return [set(S[p]).union(*[units[u][0][p] for u in active]) for p in (0, 1)]
    allu = [u for u, _, _ in U]
    start = {'balanced-deep': allu, 'unbalanced': half}.get(sched, [])
    active = list(start); trunk = trunk_of(active)
    mode = 'exact' if family == 'exact' else 'bias+'
    s = DL(G, ev, trunk, eq_rho(G, np.random.default_rng(1), 0.), mode, eps if mode != 'exact' else 0.,
           np.random.default_rng(7))
    s.resolver = Resolve(G, ev, trunk, k)
    wa = dict(trunk=0, oracle=0, resolve=0, accumulate=0, certify=0, ranking=0)
    wi = dict(wa); acc = np.inf; acc_nc = np.nan; trace = []; events = []
    budget = (len(allu) + 1) // 2

    def restart(new_active, why):
        nonlocal active, trunk
        active = list(new_active); trunk = trunk_of(active)
        s.set_trunk(trunk); s.reset_state()
        s.sum_xf[:] = 0; s.sum_x[:] = 0; s.sum_y[:] = 0; s.Wsum = 0.; s.Gam = 0.; s.Def = 0.
        s.resolver = Resolve(G, ev, trunk, k)
        events.append((s_round, why, sorted(active)))

    def unit_scores():
        """Continuation gap per available unit and ledger share per removable trunk unit (average profile)."""
        W = s.Wsum; avg = [s.sum_xf / W, s.sum_y / W]
        beh = [G.behaviour(p, avg[p]) for p in (0, 1)]; gap = {}
        for i in (0, 1):
            r_o = avg[1 - i]
            _, _, Vb, M = ev.run(i, r_o, beh[i], trunk[i]); _, _, Vo, _ = ev.run(i, r_o, beh[i], trunk[i], onpolicy=True)
            for J in boundary(G, trunk)[i]:
                for u in allu:
                    if u not in active and J in units[u][0][i]: gap[u] = gap.get(u, 0.) + (Vb[J] - Vo[J])
        mass = {}
        for i in (0, 1):
            _, _, _, M = ev.run(i, avg[1 - i], beh[i], trunk[i])
            for J in boundary(G, trunk)[i]:
                for u in allu:
                    if u not in active and J in units[u][0][i]: mass[u] = mass.get(u, 0.) + M[J]
        share = {}
        for u in active:
            if any(units[v][1] == u and v in active for v in allu): continue
            share[u] = sum(max(0., float(s.L[p][r].max())) for p in (0, 1) for r in units[u][0][p]) / W
        avail = [u for u in allu if u not in active and (units[u][1] is None or units[u][1] in active)]
        return {u: gap.get(u, 0.) for u in avail}, {u: mass.get(u, 0.) for u in avail}, share

    s_round = 0
    for t in range(1, T + 1):
        s_round = t
        # ---- schedule decisions (before round t)
        if sched == 'deepening' and t == T // 4 + 1: restart(allu, 'deepen')
        if sched == 'expand-shrink':
            if t == T // 3 + 1: restart(allu, 'expand')
            if t == 2 * T // 3 + 1: restart(half, 'shrink')
        if sched in ('late-branch', 'late-branch-rev') and t == T // 4 + 1:
            _, mass, _ = unit_scores(); ra, ri = cost.ranking(trunk, 1); wa['ranking'] += ra; wi['ranking'] += ri
            order = sorted(mass, key=lambda u: -mass[u])
            if sched == 'late-branch-rev': order = order[::-1]
            chosen = order[:max(1, len(order) // 2)]          # half of the available units, by entry mass
            for u in list(chosen):
                pre = units[u][1]
                if pre and pre not in chosen: chosen.append(pre)
            restart(chosen, 'expand ' + ','.join(chosen))
        if sched == 'repair' and t > 1 and (t - 1) % (T // 6) == 0 and t <= T - T // 6:
            gap, _, share = unit_scores(); ra, ri = cost.ranking(trunk, 2); wa['ranking'] += ra; wi['ranking'] += ri
            new = list(active); why = []
            if gap:
                u = max(gap, key=gap.get)
                if gap[u] > 0: new.append(u); why.append(f'+{u} (gap {gap[u]:.2e})')
            if len(new) > budget:
                cand = {u: v for u, v in share.items() if u in new}
                if cand:
                    u = min(cand, key=cand.get); new.remove(u); why.append(f'-{u} (share {cand[u]:.2e})')
            if new != active: restart(new, '; '.join(why))
        # ---- round
        s.step()
        a, i_ = cost.round(trunk, k)
        for key in a: wa[key] += a[key]; wi[key] += i_[key]
        W = s.Wsum; B = (s.ledger() + s.Gam + s.Def) / W
        nc = G.nashconv(s.sum_xf / W, s.sum_y / W); assert nc <= B + 1e-9 * (1 + abs(B)), (name, sched, t, nc, B)
        if B < acc: acc, acc_nc = B, nc
        trace.append((t, sum(wa.values()), sum(wi.values()), B, acc, nc, acc_nc))
    return dict(trace=trace, events=events, wa=wa, wi=wi, trunk_rows=[len(trunk[0]), len(trunk[1])])

SCHEDS = ('balanced-shallow', 'balanced-deep', 'unbalanced', 'deepening', 'late-branch', 'late-branch-rev', 'repair',
          'expand-shrink')
GAMES = {'KP13': (Kuhn(13), 300), 'LP3': (Leduc(), 200), 'LD4': (LD4(), 160)}

def diag(name, ks=(32, 128), scheds=('balanced-shallow',)):
    """Diagnostic: continuation-solve inexactness. The same schedules with more inner #88 iterations per round."""
    gm, T = GAMES[name]; out = {}
    for sc in scheds:
        for k in ks:
            r = run(name, gm, 'exact', sc, T, k); out[f'{name}|exact|{sc}|K{k}'] = r; tr = r['trace'][-1]
            print(f'{name} diag {sc:16s} K {k:3d} work actual {tr[1] / 1e3:8.0f}k idealized {tr[2] / 1e3:7.0f}k'
                  f' accepted {tr[4]:.2e} (NC {tr[6]:.2e})', flush=True)
    json.dump(out, open(here / f'g5_diag_{name}.json', 'w'))

if __name__ == '__main__':
    if sys.argv[1:2] == ['diag']:
        for name in sys.argv[2:]: diag(name)
        sys.exit()
    which = sys.argv[1:] or list(GAMES)
    for name in which:
        gm, T = GAMES[name]; out = {}
        for fam in ('exact', 'caps'):
            for sc in SCHEDS:
                r = run(name, gm, fam, sc, T, 8); out[f'{name}|{fam}|{sc}'] = r
                tr = r['trace'][-1]
                print(f'{name} {fam:5s} {sc:16s} work actual {tr[1] / 1e3:8.0f}k idealized {tr[2] / 1e3:7.0f}k'
                      f' accepted {tr[4]:.2e} (NC {tr[6]:.2e}) events {len(r["events"])}', flush=True)
        json.dump(out, open(here / f'g5_traces_{name}.json', 'w'))       # one file per game: resumable batches
