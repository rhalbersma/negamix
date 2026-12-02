# SPDX-License-Identifier: BSL-1.0
"""S6b: neural continuation reconstruction under the S4 fixed-rule acceptance (exact ranged gap <= tau = 1e-2).

Modes (all with S5 running commitments and the materialized oracle as diagnostics; neither changes a trajectory):
  always     S5 always-solve reference (fixed nested budget, no tolerance)
  stored     1: the S4 fixed rule: provisional reuse of the stored previous continuation, then a corrective solve
                 (first check at n0, chunks to the maximum)
  cold       2: the same rule without reuse and with `forget` (no stored continuation, no range cache)
  check      3a: the network's reconstructed continuation is checked exactly; on rejection a cold corrective solve
  init       3: as check, and the corrective solve starts from the reconstructed policy (initial current policy only;
                 regrets, average, innovation and clock of a fresh solve)
  values     4: as init, and on acceptance the boundary values are the value head's, which must also lie within tau of
                 the candidate's exact typed best-response values (ranged); otherwise re-search
  cold-cache diagnostic: cold with the bitwise range cache (isolates re-solving states whose ranges did not change,
                 e.g. unreached ones, which no cache-free mode can skip)
Every neural mode runs with `forget`: nothing but the network carries a continuation across updates.

Work is in history visits: prefix backups + nested solves + exact checks (provisional and candidate best-response
passes). Network work is counted separately (provider calls, queries, forwards, public states evaluated, seconds).
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_search import load
from neural_boundary import CHECKPOINTS, FrozenNetwork, Provider

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = [('kuhn', 'd1', 1024, 0), ('kuhn13', 'd1', 1024, 1), ('leduc', 'round', 1024, 0), ('leduc', 'd2', 1024, 0),
           ('leduc', 'd4', 1024, 0), ('leduc', 'd5', 1024, 0), ('leduc', 'round', 1024, 1), ('ld6', 'd2', 32, 0),
           ('ld6', 'd4', 32, 0), ('ld6', 'd4', 32, 1)]
MODES = {
    'always': dict(rule=-1),
    'stored': dict(),
    'cold': dict(reuse=False, forget=True),
    'check': dict(neural=True, forget=True),
    'init': dict(neural=True, neural_init=True, forget=True),
    'values': dict(neural=True, neural_init=True, neural_values=True, forget=True),
    'cold-cache': dict(reuse=False),   # diagnostic: cold, but the bitwise range cache kept (a stored continuation)
    'compat4': dict(neural=True, neural_init=True, forget=True, regret_scale=4., clock=4),     # S7e
    'compat16': dict(neural=True, neural_init=True, forget=True, regret_scale=16., clock=16),  # S7e
}
KINDS = ('reuse_accepted', 'early_accepted', 'max_satisfied', 'max_exhausted', 'max_untested', 'unreached', 'cache',
         'neural_accepted')


def settings(game):
    return (32, 4) if game == 'ld6' else (256, 16)


def quantiles(x, q=(.1, .5, .9)):
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, q)] if len(x) else None


def run_mode(ns, net, game, horizon, rounds, mode):
    iterations, low = settings(game)
    adaptive = dict(rule=0, low=low, check=low, tolerance=1e-2, commitments=True)
    adaptive.update(MODES[mode])
    search = ns.Search(game, 'materialized', horizon, 'nested', nested_iterations=iterations, adaptive=adaptive)
    provider = None
    if adaptive.get('neural'):
        provider = Provider(net, search)
        search.set_neural(provider)
        net.forwards = net.states_evaluated = 0
        net.seconds = 0.
    t0 = perf_counter()
    search.advance(rounds)
    seconds = perf_counter() - t0
    oracle = search.stitch_accumulated()
    w = search.work()
    total = w['histories'] + w['nested_histories'] + w['provisional_histories']
    log = search.evaluation_log()
    kind, gap, tol = log['kind'], log['gap'], log['tolerance']
    counts = {k: int(np.sum(kind == i)) for i, k in enumerate(KINDS)}
    ex = gap[kind == 3]
    out = dict(mode=mode, seconds=seconds, exploit=ns.exploit(game, oracle), work=w, total_histories=total,
               outcomes=counts, evaluations=int(len(kind)),
               exhausted_residual=None if not len(ex) else dict(q50=float(np.median(ex)), max=float(ex.max())),
               memory=search.memory(), neural_peak_bytes=search.neural_peak_bytes())
    if provider is not None:
        nl = search.neural_log()
        r, g, d, ok = nl['round'], nl['gap'], nl['discrepancy'], nl['accepted']
        thirds = []
        for lo, hi in ((1, max(2, rounds//8)), (max(2, rounds//8), rounds//2), (rounds//2, rounds + 1)):
            m = (r >= lo) & (r < hi)
            thirds.append(dict(rounds=[int(lo), int(hi) - 1], candidates=int(m.sum()),
                               accepted=float(ok[m].mean()) if m.any() else None, gap=quantiles(g[m]),
                               discrepancy=quantiles(d[m])))
        per_obs = {}
        for o in np.unique(nl['observation']):
            m = nl['observation'] == o
            per_obs[int(o)] = dict(candidates=int(m.sum()), accepted=float(ok[m].mean()), gap=quantiles(g[m]),
                                   discrepancy=quantiles(d[m]))
        out['neural'] = dict(provider_calls=provider.calls, queries=provider.queries, provider_seconds=provider.seconds,
                             forwards=net.forwards, states_evaluated=net.states_evaluated, network_seconds=net.seconds,
                             by_round=thirds, by_observation=per_obs)
    rows_below = {}
    for k, b in enumerate(search.info()['boundary']):
        rows_below[int(b['observation'])] = int(len(search.continuation_rows()[k]))
    out['rows_below_state'] = rows_below
    out['commitments'] = [dict(bound0=c['bound0'].tolist(), bound1=c['bound1'].tolist(), weight0=c['weight0'],
                               weight1=c['weight1']) for c in search.commitments()]
    print(game, horizon, mode, f"exploit {out['exploit']:.5g} work {total:.4g} {seconds:.1f}s", counts,
          {k: w[k] for k in ('neural_calls', 'neural_candidates', 'neural_accepted', 'neural_value_rejections')},
          flush=True)
    return out, oracle


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='directory')
    parser.add_argument('--only', default=None, help='game:horizon:checkpoint')
    args = parser.parse_args()
    ns = load()
    out = Path(args.output)
    (out / 'profiles').mkdir(parents=True, exist_ok=True)
    nets = {}
    for game, horizon, rounds, ck in CONFIGS:
        tag = f'{game}-{horizon}-ck{ck}'
        if args.only and args.only != f'{game}:{horizon}:{ck}':
            continue
        rows, profiles = [], {}
        if (out / f'{tag}.json').exists():   # add missing modes only
            rows = json.loads((out / f'{tag}.json').read_text())['runs']
            profiles = dict(np.load(out / 'profiles' / f'{tag}.npz'))
        done = {r['mode'] for r in rows}
        if all(m in done for m in MODES):
            continue
        path = CHECKPOINTS[game][ck]
        if path not in nets:
            nets[path] = FrozenNetwork(ROOT/path)
        net = nets[path]
        for mode in MODES:
            if mode in done:
                continue
            row, oracle = run_mode(ns, net, game, horizon, rounds, mode)
            rows.append(row)
            profiles[mode] = oracle
        np.savez_compressed(out / 'profiles' / f'{tag}.npz', **profiles)
        (out / f'{tag}.json').write_text(json.dumps(dict(game=game, horizon=horizon, rounds=rounds, checkpoint=path,
                                                         runs=rows), indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
