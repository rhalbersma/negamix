# SPDX-License-Identifier: BSL-1.0
"""SL DIAGNOSTICS (not RL) for the V-head target contract of docs/lp3-consistent-gpi.md.

On small fixed LP3 fixtures (public state o, beliefs r), the contract target is the equilibrium continuation
conditional value vector of the remaining game: for each own type, the best-response CFV against the opponent's
equilibrium strategy (for positive-range types this equals the equilibrium CFV; for zero-range types it is the
explicit convention). Fixture targets are computed by PRIVILEGED solvers (sequence-form LP, long exact full-depth
PDCFR+) because this is labelled SL; none of this is used by the RL arms.

1. Consistency: the contract vector across equilibrium selections (LP vertex; PDCFR+ average from a cold start and
   from random warm starts) - unique for positive range, convention-stable for zero range; contrasted with the
   policy-evaluation value of the selected profile for zero-range types (the non-contract alternative).
2. Fit: a fresh PVB NNUE (unchanged architecture, the loop's value loss, Adam lr 1e-2) regressed onto the LP
   contract targets; train/held-out errors split by positive and zero range.

python lp3_target_contract_sl.py --out ../results/lp3-consistent-gpi/sl
"""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from lp3_solver_audit import EquilibriumContinuation, load_model
from pvb_rl_loop import NNUEModel, zero_ply_policy
from pvb_rl_search import PublicGame, Search
from negamix_nnue import weighted_mean

CKPT = Path(__file__).resolve().parent.parent / 'results' / 'rl-reboot' / 's_e'


def random_rows(s, seed):
    """Random initial profile (Dirichlet rows on legal actions): a different PDCFR+ starting point."""
    rng = np.random.default_rng(seed)
    p = np.zeros((len(s.glob), s.g.width))
    for i, n in enumerate(s.counts):
        p[i, :n] = rng.dirichlet(np.ones(n))
    return p


def fixtures(g, draws, seed=0):
    """(obs, ranges, source) on every round-1 public state and every round-2 subgame root."""
    r1 = [o for o in range(g.N) if g.obs_round[o] == 0]
    r2 = round2_roots(g)
    obs = r1 + r2
    out = []
    for name, path, s in (('g128_ri_s0', CKPT / 'g128_ri_s0' / 'model.pt.gz', 0), ('init_s42', None, 42)):
        p0 = zero_ply_policy(g, load_model(g, path, s))[0]
        R = g.bench.inputs(p0)
        out += [(o, R[o].copy(), f'zero-ply {name}') for o in obs]
    rng = np.random.default_rng(seed)
    for d in range(draws):
        for o in obs:
            r = rng.uniform(.1, 1., (2, g.T))
            for s in (0, 1):
                r[s, rng.integers(g.T)] = 0.          # one zero-range type per seat
            out.append((o, r * g.type_mask[o], f'random {d}'))
    return out


def round2_roots(g):
    """Round-2 subgame roots: round-2 public states whose root histories follow a chance node (the board card)."""
    par = {}
    for h in range(len(g.owners)):
        for c in g.children[h]:
            if c >= 0:
                par[int(c)] = h
    return [o for o in range(g.N) if g.obs_round[o] == 1
            and any(g.owners[par[h]] == -2 for h, _, _ in g.roots[o] if h in par)]


def fast_pdcfr(lt, ranges, iterations, p0):
    """Exact full-depth PDCFR+ (C++ retained kernel, the same seat update and t^5 average as Search.run) driven by
    the vectorized LocalTree evaluation; returns the realization-average profile. SL fixture solver only."""
    from cfr_optimizer import SCHEDULES, apply_seat
    from pvb_rl_search import NATIVE
    from generic_neural_tree import policy as normalize_rows
    s = lt.s
    nI, width = len(s.glob), s.g.width
    state = (np.ascontiguousarray(p0.copy()), np.zeros((nI, width)), np.zeros((nI, width)), np.zeros((nI, width)))
    dec = np.flatnonzero(lt.kind == 0)
    sch = SCHEDULES['pdcfr+']
    for t in range(1, iterations + 1):
        for seat in (0, 1):
            reach = lt.forward(state[0], ranges)
            v, _ = lt.values(seat, state[0], None)
            mine = dec[lt.actor[dec] == seat]
            cv = np.where(lt.child[mine] >= 0, v[np.maximum(lt.child[mine], 0)], 0.)
            q = np.zeros((nI, width))
            np.add.at(q, lt.linfo[mine], (lt.wchance[mine] * reach[mine, 1 - seat])[:, None] * cv)
            weighted = np.ascontiguousarray(state[0] * reach[s.reps, s.seats][:, None])
            if NATIVE is not None:
                NATIVE.retained.apply_seat(*state, q, weighted, s.counts, s.seats, seat, 'pdcfr+', t, t, 1.)
            else:
                apply_seat(*state, q, weighted, s.counts, s.seats, seat, sch.kind, sch.alpha, sch.beta, sch.gamma,
                           sch.damping, t, t)
    return normalize_rows(state[2], s.counts)


def contract(s, profile, ranges):
    """Root contract vectors of `profile` in a full-depth search: (br CFV, policy CFV, vmask), 1/scale units."""
    avg = np.ascontiguousarray(profile)
    s.target, s.stats = 'fixture profile', dict(iterations=0, frontier_calls=0, frontier_rows=0,
                                                frontier_history_evals=0)
    rec = [r for r in s._records(None, ranges, avg, br=True) if r['kind'] == 'root'][0]
    return rec['values_br'], rec['values'], rec['vmask']


def run(cfg):
    g = PublicGame('lp3')
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    if cfg.fit_only:
        with gzip.open(out / 'fixtures.json.gz', 'rt') as f:
            return finish(g, json.load(f), cfg, out)
    fx = fixtures(g, cfg.draws)
    eq = EquilibriumContinuation(g)
    rows = []
    t0 = perf_counter()
    for j, (o, r, src) in enumerate(fx):
        s = Search(g, o, None)
        sel = {}
        U, p = eq.solve(o, r)                       # LP vertex equilibrium (HiGHS), BR values per type
        assert np.array_equal(eq.form(o).lt.s.glob, s.glob)          # same local infoset order
        sel['lp'] = contract(s, p, r)
        np.testing.assert_allclose(sel['lp'][0][sel['lp'][2]], (U / g.scale)[sel['lp'][2]], atol=1e-7)
        lt = eq.form(o).lt
        for name, seed in (('pdcfr_cold', None), ('pdcfr_warm1', 1), ('pdcfr_warm2', 2)):
            p0 = g.uniform()[s.glob] if seed is None else random_rows(s, seed)
            sel[name] = contract(s, fast_pdcfr(lt, r, cfg.iterations, p0), r)
        mask = sel['lp'][2]
        zero = (r <= 0) & mask
        pos = (r > 0) & mask
        br = np.stack([v[0] for v in sel.values()])
        pv = np.stack([v[1] for v in sel.values()])
        rows.append(dict(obs=int(o), round=int(g.obs_round[o]), source=src, ranges=r.tolist(),
                         target_lp=sel['lp'][0].tolist(), vmask=mask.tolist(),
                         spread_br_pos=float((br.max(0) - br.min(0))[pos].max()) if pos.any() else 0.,
                         spread_br_zero=float((br.max(0) - br.min(0))[zero].max()) if zero.any() else None,
                         spread_policy_zero=float((pv.max(0) - pv.min(0))[zero].max()) if zero.any() else None,
                         br_minus_policy_zero_lp=float((sel['lp'][0] - sel['lp'][1])[zero].max())
                         if zero.any() else None,
                         pdcfr_br_vs_lp_pos=float(np.abs(br[1:] - br[0])[:, pos].max()) if pos.any() else 0.))
        if j % 20 == 0:
            print(j, len(fx), f'{perf_counter() - t0:.0f}s', rows[-1]['spread_br_pos'], rows[-1]['spread_br_zero'],
                  rows[-1]['spread_policy_zero'], flush=True)
    with gzip.open(out / 'fixtures.json.gz', 'wt') as f:
        json.dump(rows, f)
    finish(g, rows, cfg, out)


def finish(g, rows, cfg, out):
    summary = dict(n_fixtures=len(rows), iterations=cfg.iterations, consistency=consistency(rows))
    summary['fit'] = [fit(g, rows, seed, cfg.fit_steps) for seed in (0, 42)]
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def consistency(rows):
    def stat(key, sel=lambda r: True):
        v = [r[key] for r in rows if r[key] is not None and sel(r)]
        return dict(n=len(v), mean=float(np.mean(v)) if v else None, max=float(np.max(v)) if v else None)
    out = {}
    for label, sel in (('all', lambda r: True), ('round1', lambda r: r['round'] == 0),
                       ('round2', lambda r: r['round'] == 1)):
        out[label] = {k: stat(k, sel) for k in ('spread_br_pos', 'spread_br_zero', 'spread_policy_zero',
                                                 'br_minus_policy_zero_lp', 'pdcfr_br_vs_lp_pos')}
    return out


def fit(g, rows, seed, steps):
    """SL: fresh PVB NNUE regressed (Huber, the loop's value loss) onto the LP contract vectors. Held out: the
    last random belief draw."""
    torch.manual_seed(seed)
    model = NNUEModel(g, seed)
    test = [r for r in rows if r['source'] == max(x['source'] for x in rows if x['source'].startswith('random'))]
    train = [r for r in rows if r not in test]

    def tensors(rs):
        return (np.array([r['obs'] for r in rs]), torch.tensor([r['ranges'] for r in rs], dtype=torch.float64),
                torch.tensor([r['target_lp'] for r in rs], dtype=torch.float64),
                torch.tensor([r['vmask'] for r in rs]))
    tr, te = tensors(train), tensors(test)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        v = model(tr[0], tr[1])['values']
        loss = weighted_mean(F.huber_loss(v, tr[2], reduction='none'), tr[3].double())
        loss.backward()
        opt.step()

    @torch.no_grad()
    def err(t):
        v = model(t[0], t[1])['values']
        e = (v - t[2]).abs()
        zero = (t[1] <= 0) & t[3]
        pos = (t[1] > 0) & t[3]
        return dict(mae_pos=float(e[pos].mean()), max_pos=float(e[pos].max()),
                    mae_zero=float(e[zero].mean()) if zero.any() else None,
                    max_zero=float(e[zero].max()) if zero.any() else None)
    return dict(seed=seed, steps=steps, n_train=len(train), n_test=len(test), train=err(tr), test=err(te))


if __name__ == '__main__':
    ap = ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--draws', type=int, default=6)
    ap.add_argument('--iterations', type=int, default=512)
    ap.add_argument('--fit-steps', type=int, default=2000)
    ap.add_argument('--fit-only', action='store_true', help='reuse fixtures.json.gz, redo summary and fit')
    run(ap.parse_args())
