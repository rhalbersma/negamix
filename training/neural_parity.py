# SPDX-License-Identifier: BSL-1.0
"""S6a: frozen-network parity for the native boundary contract.

Per checkpoint (the strategy snapshot behind its last targets is the teacher context):
* forward parity: the training code path (one forward over every public state, `FrozenNetwork.forward_all`) against
  the search path (per-state subsets, as the boundary evaluator and the reconstruction call it), same ranges;
* unit parity: native typed fixed-profile boundary values with the snapshot as blueprint and prefix against the
  procedural training targets (`game.targets`, conditional values / scale) times scale;
* network error in native units at the boundary states of one cut, teacher contexts, split by the own range of the
  type (regular, tiny < 1e-6 of the seat's maximum, zero) over types with counterfactual mass;
* exact ranged saddle gap of the reconstructed continuation at the teacher contexts (and of the snapshot's own
  continuation, the perfect-imitation reference);
* inference cost: parameters, bytes, seconds per forward and per public state, Python provider overhead.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_search import contiguous, load
from neural_boundary import CHECKPOINTS, FrozenNetwork, Provider

ROOT = Path(__file__).resolve().parent.parent
CUTS = {'kuhn': 'd1', 'kuhn13': 'd1', 'leduc': 'round', 'ld6': 'd2'}
TINY = 1e-6


def snapshot(net):
    run = net.run
    return contiguous(run.snapshot_policy())


def ranges_of(net, p):
    g = net.game
    reach = g.inputs(p)*net.type_mask
    return reach


def candidate_gaps(ns, net, p, cut, provider_policy=None):
    """Exact ranged gaps of reconstructed continuations at the ranges induced by p (one evaluation per seat)."""
    search = ns.Search(net.name, 'materialized', cut, 'nested', nested_iterations=8,
                       adaptive=dict(rule=0, low=8, check=8, tolerance=1e9, neural=True, forget=True))
    prov = Provider(net, search)
    if provider_policy is not None:      # the snapshot's own continuation, as a provider
        rows_of = prov.rows_of

        def teacher(queries):
            return [(p[rows_of[q['state']]], np.zeros(len(q['range0'])), np.zeros(len(q['range1']))) for q in queries]
        search.set_neural(teacher)
    else:
        search.set_neural(prov)
    for seat in (0, 1):
        search.boundary_values(p, seat)
    log = search.neural_log()
    g = log['gap']
    ok = np.isfinite(g)
    return dict(states=int(len(g)), reached=int(ok.sum()), gap_max=float(g[ok].max()) if ok.any() else None,
                gap_median=float(np.median(g[ok])) if ok.any() else None,
                discrepancy_median=float(np.median(log['discrepancy'][ok])) if ok.any() else None,
                below_tau=int((g[ok] <= 1e-2).sum()))


def run(ns, game, path):
    net = FrozenNetwork(ROOT/path)
    out = dict(game=game, checkpoint=path, phase=net.setup_dict['phase'], setup=net.setup_dict, rounds=net.rounds,
               parameters=net.parameters(), parameter_bytes=net.parameter_bytes(), scale=net.scale, types=net.T,
               width=net.A, public_states=len(net.game.seat))
    p = snapshot(net)
    g = net.game
    reach = ranges_of(net, p)
    # forward parity
    full = net.forward_all(reach)
    dv, dp = 0., 0.
    for level in g.levels:
        sub = net.forward(level, reach[level])
        dv = max(dv, float(np.abs(sub['values'].numpy() - full['values'].numpy()[level]).max()))
        dp = max(dp, float(np.abs(sub['policy'].numpy() - full['policy'].numpy()[level]).max()))
    single = 0.
    for o in range(len(g.seat)):
        sub = net.forward([o], reach[[o]])
        single = max(single, float(np.abs(sub['values'].numpy()[0] - full['values'].numpy()[o]).max()),
                     float(np.abs(sub['policy'].numpy()[0] - full['policy'].numpy()[o]).max()))
    out['forward_parity'] = dict(level_values=dv, level_policy=dp, single_state=single)
    # unit parity: native typed fixed profile vs procedural targets
    cut = CUTS[game]
    t = g.targets(p)
    target_values = t.conditional[..., 0]*net.scale                   # [N, 2, T] native units
    mass = t.opponent_mass
    typed = ns.Search(game, 'procedural', cut, 'typed-profile', blueprint=p)
    unit = 0.
    boundary = {b['observation']: b for b in typed.info()['boundary']}
    native = {}
    for seat in (0, 1):
        for d in typed.boundary_values(p, seat):
            o = d['observation']
            for s in (0, 1):
                ch = np.asarray(boundary[o][f'channels{s}'])
                m = d[f'mass{s}'] > 0
                unit = max(unit, float(np.abs(d[f'values{s}'][m] - target_values[o, s, ch][m]).max(initial=0.)))
                native[(o, s)] = (d[f'values{s}'], d[f'mass{s}'], d[f'range{s}'], ch)
    out['unit_parity'] = dict(cut=cut, max_abs=unit, boundary_states=len(boundary))
    # network error at the boundary states (teacher contexts), by own-range class
    requests = [dict(observation=o, range0=native[(o, 0)][2], range1=native[(o, 1)][2]) for o in boundary]
    vals = net.values(boundary, requests)
    errs = {'regular': [], 'tiny': [], 'zero': []}
    weighted, weight = 0., 0.
    for (o, s), (v, m, x, ch) in native.items():
        k = list(boundary).index(o)
        e = np.abs(vals[k][s] - v)
        top = x.max() if len(x) else 0.
        for j in np.flatnonzero(m > 0):
            cls = 'zero' if x[j] == 0 else ('tiny' if x[j] < TINY*top else 'regular')
            errs[cls].append(float(e[j]))
            weighted += x[j]*m[j]*e[j]
            weight += x[j]*m[j]
    out['value_error'] = {c: dict(n=len(v), mean=float(np.mean(v)) if v else None, max=float(np.max(v)) if v else None)
                          for c, v in errs.items()}
    out['value_error']['range_mass_weighted'] = weighted/weight if weight > 0 else None
    # reconstructed continuation at teacher contexts (and the snapshot's own continuation)
    out['candidate_gap'] = candidate_gaps(ns, net, p, cut)
    out['teacher_gap'] = candidate_gaps(ns, net, p, cut, provider_policy=True)
    # inference cost
    net.forwards = net.states_evaluated = 0
    net.seconds = 0.
    t0 = perf_counter()
    for _ in range(20):
        net.forward(np.arange(len(g.seat)), reach)
    out['inference'] = dict(seconds_per_forward_all=(perf_counter() - t0)/20,
                            seconds_per_state=(perf_counter() - t0)/20/len(g.seat))
    print(json.dumps({k: out[k] for k in ('game', 'checkpoint', 'forward_parity', 'unit_parity', 'value_error',
                                         'candidate_gap', 'teacher_gap')}, default=float), flush=True)
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--games', default='kuhn,kuhn13,leduc,ld6')
    args = parser.parse_args()
    ns = load()
    rows = []
    for game in args.games.split(','):
        for path in CHECKPOINTS[game]:
            rows.append(run(ns, game, path))
            Path(args.output).write_text(json.dumps(rows, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
