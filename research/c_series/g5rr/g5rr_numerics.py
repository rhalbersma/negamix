# SPDX-License-Identifier: BSL-1.0
"""G5-R part B (docs/g5r-consolidation.md): S0/S1/A1 replication on LP3 with seed 42, and extension to LD4 on the
balanced-shallow frontier (trunk rows for both seats), against depth-limited and full-depth #88 controls.

Imports g5r (#137) unchanged; the arm loop is restated here only to thread the seed and to add the LD4 game and the
independent Codex-LP NashConv check. LD4 rules come from the engine's LD4, verified isomorphic to Codex's pinned
reference (codex_ld4.py) before any run."""
import sys, json, time
from pathlib import Path
here = Path(__file__).resolve().parent
for d in ('c5', 'g1', 'g4', 'g5', 'g5x', 'g5r'): sys.path.insert(0, str(here.parent / d))
sys.path.insert(0, str(here))
import numpy as np
from c5_efg import Leduc
from c5_warm import efg
from ld4_game import LD4
from g1_depth_limited import Eval, DL, eq_rho, W
from g5_selective_schedules import design, Costs
from g5x_diagnostics import slope
from g5r_reference import Sim, A1, CompletedLP
from codex_ld4 import Bridge

GAMES = {'LP3': (Leduc, 200), 'LD4': (LD4, 160)}
TH = {'LP3': (0.3, 0.2, 0.1, 0.05), 'LD4': (0.3, 0.2, 0.1, 0.05)}

def run(name, kind, seed, bridge=None):
    gm, T = GAMES[name]; G = efg(gm()); ev = Eval(G); S, _, _ = design(name, G)
    full = kind == 'full#88'
    trunk = [set(range(len(G.iset[p]))) for p in (0, 1)] if full else [set(S[0]), set(S[1])]
    cost = Costs(G); c = cost.counts(trunk); solves = 2 if kind == 'A1' else (0 if full else 1)
    if kind in ('A1', 'full#88'):
        cls = A1 if kind == 'A1' else DL
        kw = dict(learn='onpolicy') if kind == 'A1' else {}
        s = cls(G, ev, trunk, eq_rho(G, np.random.default_rng(seed), 0.), 'exact', 0., np.random.default_rng(seed + 6), **kw)
        s.resolver = CompletedLP(G, ev, trunk) if kind == 'A1' else None
    else: s = Sim(G, ev, trunk, kind)
    rows = []; acc = np.inf; wa = wi = 0.; t0 = time.perf_counter(); checks = []
    for t in range(1, T + 1):
        s.step()
        if full:                                   # plain full-game #88: no continuation, no leaves
            a, i_ = cost.round(trunk, 0); wa += sum(a.values()); wi += sum(i_.values())
        else:
            wa += 2 * (c['tt'] + c['bnd']) + 2 * c['ct'] + 2 * c['ct'] + solves * 2 * c['ct'] + c['all'] + c['ts']
            wi += 2 * (c['tt'] + c['bnd']) + 2 * c['bnd'] + solves * 2 * c['bnd'] + c['ts'] + c['bnd'] + c['ts']
        Wt = s.Wsum; L = s.ledger()
        Dc = s.dcum() if hasattr(s, 'dcum') else 0.
        if kind == 'A1' or full: xa, ya = s.sum_xf / Wt, s.sum_y / Wt
        else: xa, ya = s.avg()
        B = (L + s.Gam + s.Def) / Wt; Bc = (L + s.Gam + Dc) / Wt if not full else B
        nc = G.nashconv(xa, ya)
        assert nc <= Bc + 1e-9 * (1 + abs(Bc)) and Bc <= B + 1e-9 * (1 + abs(B)), (name, kind, t, nc, Bc, B)
        if bridge is not None and (t % (T // 4) == 0):
            ncx = bridge.nashconv(xa, ya); checks.append((t, nc, ncx)); assert abs(ncx - nc) <= 1e-6, (t, nc, ncx)              # LP tolerance-limited; max reported
        acc = min(acc, Bc); rows.append((t, wa, wi, nc, Bc, B, acc, L / Wt, s.Gam / Wt, s.Def / Wt, Dc / Wt))
    half = [r for r in rows if r[0] > T // 2]; ts = [r[0] for r in half]
    rs = getattr(s, 'resolver', None); n = len(getattr(s, 'pe', [])) // 2
    return dict(name=name, kind=kind, seed=seed, T=T, rows=rows, secs=time.perf_counter() - t0, codex_checks=checks,
                n_lp=getattr(rs, 'n_lp', 0), lp_secs=getattr(rs, 'secs', 0.), n_completed=getattr(rs, 'n_completed', 0),
                comp_secs=getattr(rs, 'comp_secs', 0.),
                pe=float(np.mean(s.pe[n:])) if getattr(s, 'pe', None) else float('nan'),
                tm=float(np.mean(s.tm[n:])) if getattr(s, 'tm', None) else float('nan'),
                slopes={k: slope(ts, [r[j] for r in half]) for k, j in (('NC', 3), ('bound', 4), ('ledger', 7))},
                hits={m: [next((r[col] for r in rows if r[6] <= th), None) for th in TH[name]] for col, m in ((1, 'actual'), (2, 'idealized'))})

def g5_control(name):
    """Existing G5 depth-limited K8 control (balanced-shallow, exact BR leaves) from #133's traces."""
    tr = json.load(open(here.parent / 'g5' / f'g5_traces_{name}.json'))[f'{name}|exact|balanced-shallow']['trace']
    rows = [(r[0], r[1], r[2], r[5], r[3], r[3], r[4], np.nan, np.nan, np.nan, np.nan) for r in tr]
    T = len(rows); half = [r for r in rows if r[0] > T // 2]; ts = [r[0] for r in half]
    return dict(name=name, kind='K8 control (#133)', rows=rows, slopes={k: slope(ts, [r[j] for r in half]) for k, j in (('NC', 3), ('bound', 4))},
                hits={m: [next((r[col] for r in rows if r[6] <= th), None) for th in TH[name]] for col, m in ((1, 'actual'), (2, 'idealized'))},
                n_lp=0, lp_secs=0., n_completed=0, comp_secs=0., pe=float('nan'), tm=float('nan'))

def matched(runs, col, fracs=(0.25, 0.5, 1.0)):
    mn = min(o['rows'][-1][col] for o in runs); out = {}
    for o in runs:
        vals = []
        for f in fracs:
            row = None
            for r in o['rows']:
                if r[col] <= f * mn: row = r
                else: break
            vals.append((row[6], row[3]) if row else (np.nan, np.nan))
        out[o['kind']] = vals
    return mn, out

def report(o):
    r = o['rows'][-1]; fmt = lambda h: ', '.join('-' if x is None else f'{x / 1e3:.0f}k' for x in h)
    print(f"  {o['kind']:18s} NC {r[3]:.3e}  bound {r[4]:.3e}  accepted {r[6]:.3e}  ledger/W {r[7]:.3e}  Gamma/W {r[8]:.1e}"
          f"  D/W {r[9]:.1e}; slopes " + ', '.join(f"{k} {v:+.2f}" for k, v in o['slopes'].items()), flush=True)
    print(f"      pred.err {o['pe']:.3e}  target motion {o['tm']:.3e}; LP {o['n_lp']} ({o['lp_secs']:.1f} s), completed"
          f" {o['n_completed']} ({o['comp_secs']:.2f} s); to {TH[o['name']]}: actual {fmt(o['hits']['actual'])}; CF {fmt(o['hits']['idealized'])}", flush=True)

if __name__ == '__main__':
    part = sys.argv[1]; res = []
    if part == 'LP3':
        prev = {o['kind']: o for o in json.load(open(here.parent / 'g5r' / 'g5r_stage2_LP3.json'))}
        for kind in ('S0', 'S1', 'A1'):
            o = run('LP3', kind, 42); report(o)
            same = all(np.allclose(a[3:7], b[3:7], rtol=0, atol=0) for a, b in zip(o['rows'], prev[kind]['rows']))
            print(f"      seed 42 vs #137 (seed 1): bit-identical NC/bounds in all {len(o['rows'])} rounds: {same}", flush=True)
            o['identical_to_137'] = bool(same); res.append(o)
    else:
        G = efg(LD4()); br = Bridge(G); iso = br.check_isomorphic()
        print(f"LD4 vs Codex pinned {br.game.nodes} : payoff isomorphism max error {iso[0]}, nnz {iso[1]}/{iso[2]}", flush=True)
        for kind in ('full#88', 'S0', 'S1', 'A1'):
            o = run('LD4', kind, 42, br); report(o)
            print(f"      Codex-LP NashConv checks (t, engine, Codex): " + '; '.join(f'{t} {a:.6e} {b:.6e}' for t, a, b in o['codex_checks']), flush=True)
            res.append(o)
        res.append(g5_control('LD4')); report(res[-1])
        for col, model in ((1, 'actual'), (2, 'idealized (CF)')):
            mn, m = matched(res, col)
            print(f"  matched {model} work, budgets 0.25/0.5/1.0 x {mn / 1e3:.0f}k: (accepted / NC)", flush=True)
            for k, v in m.items(): print(f"      {k:18s} " + '  '.join(f'{a:.3e}/{b:.2e}' for a, b in v), flush=True)
    for o in res: o['rows'] = [list(map(float, r)) for r in o['rows']]
    json.dump(res, open(here / f'g5rr_{part}.json', 'w'))
