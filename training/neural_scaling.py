# SPDX-License-Identifier: BSL-1.0
"""S6d: scaling and performance of neural reconstruction against full depth and the S4/S5 references.

Per S6b configuration:
* uninterrupted full depth (materialized PDCFR+, the same number of rounds): exact exploitability of the average,
  history visits, seconds, strategic bytes;
* #67's pinned-root security interval of each mode's deployed (oracle) profile and the strict incumbent replacement
  against the uniform blueprint (KP3, KP13, Leduc; LD6 not attempted, as in S3-S5);
* memory, in bytes (8-byte doubles, width w, P prefix rows, B rows below, max_b rows below one state, T boundary
  types, S states):
    persistent, required   stored: 4Pw-prefix (measured) + Bw (last continuation per state);
                           cold / neural (forget): prefix + 8(T + 2S) (running commitment); neural adds the network;
    persistent, as implemented (all solvers allocated; S5c);
    peak transient         one solver at a time: 5 max_b w; reconstruction buffers as implemented (all states of a
                           batch, measured) and one state at a time (max_b w); inference workspace of the largest
                           forward (activations, float64);
* network storage (parameters, float64 bytes) and whether it depends on the game.
"""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from native_search import contiguous, load
from neural_boundary import FrozenNetwork

ROOT = Path(__file__).resolve().parent.parent


def full_depth(ns, game, rounds):
    s = ns.Search(game, 'materialized', 'full', 'profile')
    t0 = perf_counter()
    s.advance(rounds)
    seconds = perf_counter() - t0
    p = s.stitch(True)
    return dict(exploit=ns.exploit(game, p), histories=s.work()['histories'], seconds=seconds,
                strategic=s.memory()['strategic'])


def pinned(game, profiles):
    if game == 'ld6':
        return None
    from run_native_search import Certificate, uniform
    out = {}
    for mode, p in profiles.items():
        cert = Certificate(game, uniform(game), 0.)
        c = cert(contiguous(p), 0.)
        out[mode] = dict(pinned_loss=c['pinned_loss'], interval=c['range_certificate'], replaces_uniform=c['accepted'])
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='S6b directory')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    ns = load()
    rows, nets, fulls = [], {}, {}
    for path in sorted(Path(args.input).glob('*.json')):
        data = json.loads(path.read_text())
        game, horizon, rounds = data['game'], data['horizon'], data['rounds']
        profiles = dict(np.load(Path(args.input)/'profiles'/f'{path.stem}.npz'))
        if data['checkpoint'] not in nets:
            nets[data['checkpoint']] = FrozenNetwork(ROOT/data['checkpoint'])
        net = nets[data['checkpoint']]
        if (game, rounds) not in fulls:
            fulls[(game, rounds)] = full_depth(ns, game, rounds)
        info = ns.game_info(game)
        N, w = len(info['counts']), info['width']
        search = ns.Search(game, 'materialized', horizon, 'nested', nested_iterations=1, adaptive=dict(rule=0, commitments=True))
        sinfo = search.info()
        boundary = sinfo['boundary']
        P = sinfo['rows']
        B = N - P
        rows_below = [len(r) for r in search.continuation_rows()]
        T = int(sum(sum(b['types']) for b in boundary))
        S = len(boundary)
        # largest forward of a full reconstruction batch
        levels = {}
        for b in boundary:
            for d, level in enumerate(net.subtree(b['observation'])):
                levels[d] = levels.get(d, 0) + len(level)
        widest = max(levels.values())
        runs = {r['mode']: r for r in data['runs']}
        prefix = runs['stored']['memory']['strategic']
        modes = {}
        for mode, r in runs.items():
            neural = mode in ('check', 'init', 'values')
            persistent = prefix + (B*w*8 if mode in ('stored', 'always') else 8*(T + 2*S))
            m = r['memory']
            implemented = m['strategic'] + m['evaluator_strategic']
            transient = 5*max(rows_below)*w*8
            work = r['work']
            if neural:
                corrective = 1. - work['neural_accepted']/max(work['neural_candidates'], 1)
            elif mode == 'stored':
                corrective = 1. - work['provisional_accepted']/max(work['provisional_evaluations'], 1)
            else:
                corrective = None
            modes[mode] = dict(exploit=r['exploit'], histories=r['total_histories'], seconds=r['seconds'],
                               provider_seconds=r['neural']['provider_seconds'] if neural else 0.,
                               neural_calls=work['neural_calls'], neural_queries=work['neural_queries'],
                               neural_batch_max=work['neural_batch_max'],
                               forwards=r['neural']['forwards'] if neural else 0,
                               states_evaluated=r['neural']['states_evaluated'] if neural else 0,
                               corrective_frequency=corrective,
                               persistent_required=persistent, network_bytes=net.parameter_bytes() if neural else 0,
                               persistent_implemented=implemented, transient_one_solver=transient,
                               reconstruction_buffer_batch=r['neural_peak_bytes'],
                               reconstruction_buffer_one_state=max(rows_below)*w*8 if neural else 0,
                               inference_workspace=net.workspace_bytes(widest) if neural else 0)
        row = dict(game=game, horizon=horizon, rounds=rounds, checkpoint=data['checkpoint'], N=N, P=P, B=B,
                   max_state_rows=max(rows_below), types=T, states=S, width=w, widest_forward=widest,
                   network_parameters=net.parameters(), network_bytes=net.parameter_bytes(),
                   full_depth=fulls[(game, rounds)], pinned=pinned(game, profiles), modes=modes)
        print(game, horizon, data['checkpoint'].split('/')[-2], 'full', fulls[(game, rounds)]['exploit'],
              {k: (v['exploit'], v['persistent_required']) for k, v in modes.items()}, flush=True)
        rows.append(row)
        Path(args.output).write_text(json.dumps(rows, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
