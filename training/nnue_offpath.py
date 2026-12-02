# SPDX-License-Identifier: BSL-1.0
"""Representative problematic off-path states of a NegamixNNUE checkpoint.

For each public state, compares three belief contexts of the single policy head:
  teacher-conditioned - exact ranges of the strategic snapshot (sigma-bar), the training context;
  own                 - exact ranges propagated from the network's own policy (autonomous);
  learned             - the belief head's ranges (autonomous).

Records, for the states with the largest effect: absolute own-reach masses of both players' types under the
teacher and under the own strategy, counterfactual masses, normalized ranges in every context, the policy of
each context against the teacher's rows, value predictions against exact continuation values, and the
state's contribution to exploitability, measured exactly by substitution: starting from the autonomous
policy, the rows at that public state are replaced by the teacher-conditioned policy's rows and the exact
exploitability is recomputed.
"""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from closed_loop_cfr import Experiment
from generic_neural_tree import policy
from nnue_loop import NNUELoop, Setup, Targets, deployed_policy, deployed_policy_log, snapshot_targets
from perturbation import action_values


def analyse(path, top=12):
    with gzip.open(path, 'rb') as s:
        data = torch.load(s, weights_only=False)
    run = NNUELoop(Experiment(**data['cfg']), Setup(**data['setup']))
    run.playing.load_state_dict(data['playing'])
    run.state = data['state']
    game, net = run.game, run.playing
    eps = run.setup.tremble
    setup = run.setup
    teacher = snapshot_targets(game, run.snapshot_policy(), eps, setup)          # phase E: the current iterate
    tens = teacher.tensors(game)
    contexts = {}
    if setup.classic():
        for mode in ('snapshot', 'own', 'learned'):
            p, out = deployed_policy(game, net, mode, tens['ranges'], eps)
            contexts[mode] = dict(policy=p, out=out, exploit=run.backend.exploit(p))
    else:                       # the same per-context action-value sources as `measure_perturbed`
        values = teacher.action_values
        auto = values
        if setup.perturbation == 'quantal' and setup.q_source == 'self':
            _, learned = deployed_policy_log(game, net, 'learned', setup, values=values)
            auto = action_values(game, np.exp(learned['log_policy_rows']))
        for mode in ('snapshot', 'own', 'learned'):
            p, out = deployed_policy_log(game, net, mode, setup, tens['ranges'], values if mode == 'snapshot' else auto)
            contexts[mode] = dict(policy=p, out=out, exploit=run.backend.exploit(p))
    own_targets = Targets(game, contexts['own']['policy'])
    reach_teacher = game.inputs(teacher.sigma)*teacher.type_mask
    reach_own = game.inputs(contexts['own']['policy'])*teacher.type_mask
    report = dict(checkpoint=str(path), game=game.name, rounds=data['progress']['rounds'],
                  exploit={m: c['exploit'] for m, c in contexts.items()},
                  teacher_exploit=run.backend.exploit(teacher.sigma), states=[])
    for autonomous in ('own', 'learned'):
        base = contexts[autonomous]['policy']
        base_e = contexts[autonomous]['exploit']
        candidates = []
        for o in range(len(game.seat)):
            rows = np.flatnonzero(game.row_obs == o)
            if not len(rows):
                continue
            patched = base.copy()
            patched[rows] = contexts['snapshot']['policy'][rows]
            gain = base_e - run.backend.exploit(patched)
            candidates.append((gain, o, rows))
        candidates.sort(key=lambda x: -x[0])
        for gain, o, rows in candidates[:top]:
            out_t, out_a = contexts['snapshot']['out'], contexts[autonomous]['out']
            seat = int(game.seat[o])
            entry = dict(
                context=autonomous, observation=o, acting_seat=seat, exploit_reduction_if_teacher_rows=gain,
                teacher_own_reach=reach_teacher[o].tolist(), autonomous_own_reach=reach_own[o].tolist(),
                counterfactual_mass_teacher=teacher.cf_mass[o].tolist(),
                ranges_teacher=tens['ranges'][o].numpy().tolist(),
                ranges_context=out_a['ranges'][o].numpy().tolist() if autonomous == 'learned'
                else own_targets.ranges[o].tolist(),
                teacher_range_defined=teacher.range_defined[o].tolist(), teacher_possible=bool(teacher.possible[o]),
                policy_teacher_rows=teacher.sigma[rows].tolist(),
                policy_teacher_conditioned=contexts['snapshot']['policy'][rows].tolist(),
                policy_autonomous=base[rows].tolist(),
                row_tv_autonomous_vs_teacher=[float(.5*np.abs(base[r] - teacher.sigma[r]).sum()) for r in rows],
                value_exact_teacher=teacher.values[o].tolist(), value_mask_teacher=teacher.value_mask[o].tolist(),
                value_teacher_conditioned=out_t['values'][o].numpy().tolist(),
                value_autonomous=out_a['values'][o].numpy().tolist(),
                value_exact_own_strategy=own_targets.values[o].tolist())
            report['states'].append(entry)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--top', type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(1)
    reports = [analyse(p, args.top) for p in args.checkpoints]
    args.output.write_text(json.dumps(reports, indent=1))
    for r in reports:
        print(r['checkpoint'].split('/q3/')[-1], 'exploit', {k: '%.2e' % v for k, v in r['exploit'].items()})
        for s in r['states'][:4] + [x for x in r['states'] if x['context'] == 'learned'][:3]:
            print('  %-7s obs %3d seat %d gain %.2e teacher reach %s own reach %s possible %s defined %s maxTV %.2f' % (
                s['context'], s['observation'], s['acting_seat'], s['exploit_reduction_if_teacher_rows'],
                ['%.1e' % x for x in np.ravel(s['teacher_own_reach'])], ['%.1e' % x for x in np.ravel(s['autonomous_own_reach'])],
                s['teacher_possible'], s['teacher_range_defined'], max(s['row_tv_autonomous_vs_teacher'])))


if __name__ == '__main__':
    main()
