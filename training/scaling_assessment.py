# SPDX-License-Identifier: BSL-1.0
"""S5c: does any reconstruction change asymptotic memory? Stored bytes as functions of rows and rounds.

For each game and horizon (full depth as reference) the row counts that determine every component are measured:
N rows (all), P prefix rows, B = N - P rows below the horizon, max_b rows below one boundary state, T = sum over
boundary states of both seats' types, and the measured native byte counts (8-byte doubles, width w):

* full depth          PDCFR+ tables 4 N w;
* prefix              4 P w;
* last continuation   B w per seat-agnostic policy table (needed by any rule that reuses continuations);
* solver tables       4 B w as implemented (all states allocated), 4 max_b w one state at a time (accounted);
* oracle              B w;
* replay log          ~ R x (bytes per round) (S5a);
* commitments         (T + 2 x states) doubles (S5b running bound);
* topology            evaluator topology, procedural and materialized (a representation choice).

The always-solve rule with the running commitment (no persistent continuation at all) is then run to show what the
one asymptotic option costs in search work and what it guarantees.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from compact_commitments import Exact
from native_search import load

CONFIGS = [('kuhn', ('d1', 'full')), ('kuhn13', ('d1', 'd2', 'full')), ('leduc', ('d2', 'round', 'd4', 'd5', 'full')),
           ('ld6', ('d1', 'd2', 'd4', 'full'))]
ALWAYS = [('kuhn', 'd1', 1024), ('kuhn13', 'd1', 1024), ('leduc', 'd2', 1024), ('leduc', 'round', 1024),
          ('leduc', 'd4', 1024), ('ld6', 'd4', 32)]


def counts(ns, game, horizon):
    info = ns.game_info(game)
    N, w = len(info['counts']), info['width']
    out = dict(game=game, horizon=horizon, rows=N, width=w)
    if horizon == 'full':
        s = ns.Search(game, 'procedural', 'full', 'profile')
        out.update(prefix_rows=N, rows_below=0, boundary_states=0, types=0, max_state_rows=0,
                   full_strategic=s.memory()['strategic'], prefix_strategic=s.memory()['strategic'])
        return out
    kw = dict(nested_iterations=8, adaptive=dict(rule=-1, commitments=True))
    E = Exact(game)
    for topology in ('procedural', 'materialized'):
        s = ns.Search(game, topology, horizon, 'nested', **kw)
        m = s.memory()
        out[f'evaluator_topology_{topology}'] = m['evaluator_topology']
        out[f'prefix_topology_{topology}'] = m['topology']
    s.advance(1)
    sinfo = s.info()
    P = sinfo['rows']
    boundary = sinfo['boundary']
    per_state = [int(np.sum(E.under(b['observation'])[0])) for b in boundary]
    out.update(prefix_rows=P, rows_below=N - P, boundary_states=len(boundary),
               types=int(sum(sum(b['types']) for b in boundary)), max_state_rows=max(per_state),
               sum_state_rows=sum(per_state), prefix_strategic=m['strategic'], oracle=m['continuation_average'],
               solver_tables=m['evaluator_strategic'] - m['continuation_average'],
               commitments=s.replay_info()['commitment_bytes'])
    return out


def always(ns, game, horizon, rounds):
    """Always-solve with the running commitment versus the fixed reference rule (oracle deployment)."""
    E = Exact(game)
    it = 32 if game == 'ld6' else 256
    low = 4 if game == 'ld6' else 16
    out = dict(game=game, horizon=horizon, rounds=rounds)
    for name, adaptive in (('always', dict(rule=-1, commitments=True)),
                           ('fixed', dict(rule=0, low=low, check=low, tolerance=1e-2, commitments=True))):
        s = ns.Search(game, 'materialized', horizon, 'nested', nested_iterations=it, adaptive=adaptive)
        t0 = perf_counter()
        s.advance(rounds)
        seconds = perf_counter() - t0
        oracle = s.stitch_accumulated()
        boundary = s.info()['boundary']
        commits = s.commitments()
        p = oracle.copy()
        bounds = {}
        for k, b in enumerate(boundary):
            o = b['observation']
            row, _ = E.under(o)
            for r in (0, 1):
                ub = commits[k][f'bound{r}'] / commits[k][f'weight{r}']
                U = {int(c): float(ub[t]) for t, c in enumerate(b[f'channels{1 - r}'])}
                bounds[(o, r)] = U
                q, _, _ = E.witness(oracle, o, r, U)
                p[row & (E.seats == r)] = q[row & (E.seats == r)]
        obs = [b['observation'] for b in boundary]
        cert = [E.trunk_best_response(oracle, d, obs, {o: bounds[(o, 1 - d)] for o in obs}) for d in (0, 1)]
        w = s.work()
        out[name] = dict(seconds=seconds, nested_histories=w['nested_histories'],
                         total_histories=w['nested_histories'] + w['histories'] + w['provisional_histories'],
                         exploit_oracle=ns.exploit(game, oracle), exploit_gadget_running=ns.exploit(game, p),
                         certificate=sum(cert) / 2)
    print(out, flush=True)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    rows = [counts(ns, game, h) for game, hs in CONFIGS for h in hs]
    for r in rows:
        print(r, flush=True)
    result = dict(memory=rows, always=[])
    Path(args.output).write_text(json.dumps(result, indent=1) + '\n')
    for game, horizon, rounds in ALWAYS:
        result['always'].append(always(ns, game, horizon, rounds))
        Path(args.output).write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
