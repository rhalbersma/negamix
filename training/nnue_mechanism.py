# SPDX-License-Identifier: BSL-1.0
"""Off-path failure mechanism of a NegamixNNUE checkpoint (any game, including LD6's growing private types).

For each requested public state s (typically the largest contributions found by `nnue_offpath.py`), with parent
decision (p, a) taken by the deviating seat d (the opponent of the acting seat at s):

   (p, a) is the deviating seat's nearest own decision on the public path to s (in Leduc usually the parent; in LD6
   possibly two edges up, e.g. a rare claim followed by the responder's accept).
1. rare-action leakage: the target's probability of the deviation a at p, per type of d (the strategy snapshot,
   unperturbed), against the policy head's unperturbed probability (learned and own-strategy contexts) and the
   deployed (perturbed) probability;
2. log-reach error: log(own-strategy reach / target reach) of d's types at s, both under the deployed perturbation
   (types follow the game's type-prefix map where private types grow, e.g. LD6 rolls);
3. posterior shift: TV between d's normalized range at s under the target and under the own-strategy context;
4. response shift: max row TV of the acting seat's policy at s, own-strategy context against the target;
5. deterrence margin: Q(p, a) - max_b Q(p, b) for every type of d, from exact conditional action values under the
   perturbed target and under the own-strategy deployed policy (positive or zero: the deviation is a best response).
"""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from closed_loop_cfr import Experiment
from nnue_loop import NNUELoop, Setup, deployed_policy, deployed_policy_log, snapshot_targets, tremble
from perturbation import action_values


def load(path):
    with gzip.open(path, 'rb') as s:
        data = torch.load(s, weights_only=False)
    run = NNUELoop(Experiment(**data['cfg']), Setup(**data['setup']))
    if data['setup']['phase'] == 'A':
        run.playing.load_state_dict(data['playing'])
        run.state = data['state']
    else:
        run.restore(path)
    return run


def contexts(run, snap):
    game, net, setup, eps = run.game, run.playing, run.setup, run.setup.tremble
    ranges = snap.tensors(game)['ranges']
    if setup.classic():
        own, _ = deployed_policy(game, net, 'own', ranges, eps)
        learned, _ = deployed_policy(game, net, 'learned', ranges, eps)
        legal = game.legal[game.row_obs][:, :own.shape[1]]
        unperturb = (lambda p: (p - eps*legal/legal.sum(1, keepdims=True))/(1 - eps)) if eps else (lambda p: p)
        return own, unperturb(own), learned, unperturb(learned)
    values = snap.action_values
    if setup.perturbation == 'quantal' and setup.q_source == 'self':
        _, lo = deployed_policy_log(game, net, 'learned', setup, values=values)
        values = action_values(game, np.exp(lo['log_policy_rows']))
    own, oo = deployed_policy_log(game, net, 'own', setup, ranges, values)
    learned, lo = deployed_policy_log(game, net, 'learned', setup, ranges, values)
    return own, np.exp(oo['log_policy_rows']), learned, np.exp(lo['log_policy_rows'])


def analyse(path, observations):
    run = load(path)
    game = run.game
    target = run.snapshot_policy()
    snap = snapshot_targets(game, target, run.setup.tremble, run.setup)
    own, own_head, learned, learned_head = contexts(run, snap)
    reach_t, reach_o = game.inputs(snap.sigma), game.inputs(own)
    mask = np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1)
    q_target, d_target = action_values(game, snap.sigma)
    q_own, d_own = action_values(game, own)
    index = {(int(o), int(k)): i for i, (o, k) in enumerate(zip(game.row_obs, game.row_rank))}
    prefix = getattr(game, 'type_prefix', None)
    exploit = dict(target=run.backend.exploit(snap.sigma), own=run.backend.exploit(own),
                   learned=run.backend.exploit(learned))
    out = dict(checkpoint=str(path), game=game.name, setup=run.setup.__dict__, exploit=exploit, states=[])
    for s in observations:
        # the deviating seat is the acting seat's opponent; its deviation is its nearest own decision on the path
        d = 1 - int(game.seat[s])
        node, p, a = s, -1, -1
        while game.parent[node, 0] >= 0:
            prev, act = (int(x) for x in game.parent[node])
            if game.seat[prev] == d:
                p, a = prev, act
                break
            node = prev
        if p < 0:
            continue
        types = np.flatnonzero(mask[s, d])
        parent_types = types
        if prefix is not None:                       # map d's types at s back to its types at p
            cur = types
            node = s
            while node != p:
                cur = prefix[node, d, cur]
                node = int(game.parent[node, 0])
            parent_types = np.unique(cur)
        rows = [index[(p, int(k))] for k in parent_types if (p, int(k)) in index]
        rt, ro = reach_t[s, d, types], reach_o[s, d, types]
        ok = (rt > 0) & (ro > 0)
        log_err = np.log(ro[ok]/rt[ok])
        range_t, range_o = rt/rt.sum(), ro/ro.sum()
        acting_rows = [index[(s, int(k))] for k in np.flatnonzero(mask[s, 1 - d]) if (s, int(k)) in index]
        resp_tv = float(max(.5*np.abs(own[r] - snap.sigma[r]).sum() for r in acting_rows)) if acting_rows else 0.

        def margin(q, defined):
            vals = []
            for r in rows:
                if not defined[r]:
                    vals.append(None)
                    continue
                legal = game.legal[p, :q.shape[1]]
                vals.append(float(q[r, a] - np.max(q[r][legal])))
            return vals

        mt, mo = margin(q_target, d_target), margin(q_own, d_own)
        finite = [(x, y) for x, y in zip(mt, mo) if x is not None and y is not None]
        out['states'].append(dict(
            observation=s, parent=p, action=a, deviator=d, deviator_types=len(types),
            target_deviation_probability=dict(min=float(np.min(target[rows, a])), max=float(np.max(target[rows, a])),
                                              exact_zero_rows=int(np.sum(target[rows, a] == 0))),
            head_deviation_probability_learned=dict(min=float(np.min(learned_head[rows, a])),
                                                    max=float(np.max(learned_head[rows, a]))),
            head_deviation_probability_own=dict(min=float(np.min(own_head[rows, a])), max=float(np.max(own_head[rows, a]))),
            deployed_deviation_probability_target=dict(min=float(np.min(snap.sigma[rows, a])),
                                                       max=float(np.max(snap.sigma[rows, a]))),
            target_reach=dict(min=float(rt.min()), max=float(rt.max())), own_reach=dict(min=float(ro.min()), max=float(ro.max())),
            log_reach_error=dict(min=float(log_err.min()), max=float(log_err.max()), max_abs=float(np.abs(log_err).max()))
            if log_err.size else None,
            posterior_shift_tv=float(.5*np.abs(range_t - range_o).sum()),
            response_shift_max_row_tv=resp_tv,
            deterrence_margin_target=dict(max=max(x for x, _ in finite), min=min(x for x, _ in finite)) if finite else None,
            deterrence_margin_own=dict(max=max(y for _, y in finite), min=min(y for _, y in finite)) if finite else None,
            deterrence_lost_types=int(sum(1 for x, y in finite if x < -1e-12 and y >= -1e-12)),
            deterrence_types=len(finite)))
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--offpath', type=Path, help='nnue_offpath.py JSON; its top own-context states are analysed')
    parser.add_argument('--observations', type=int, nargs='*', default=[])
    parser.add_argument('--top', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    obs = list(args.observations)
    if args.offpath:
        report = json.loads(args.offpath.read_text())
        report = report[0] if isinstance(report, list) else report
        obs += [st['observation'] for st in report['states'] if st['context'] == 'own'][:args.top]
    result = analyse(args.checkpoint, obs)
    args.output.write_text(json.dumps(result, indent=1))
    print('exploit', {k: '%.2e' % v for k, v in result['exploit'].items()})
    for st in result['states']:
        print('obs %3d <- obs %3d action %d by seat %d (%d types): target dev prob [%.1e, %.1e] zeros %d | head learned '
              '[%.1e, %.1e] | log-reach err max %.2f | posterior TV %.3f | response TV %.3f | margin target max %s own max '
              '%s | lost %d/%d' % (
                  st['observation'], st['parent'], st['action'], st['deviator'], st['deviator_types'],
                  st['target_deviation_probability']['min'], st['target_deviation_probability']['max'],
                  st['target_deviation_probability']['exact_zero_rows'],
                  st['head_deviation_probability_learned']['min'], st['head_deviation_probability_learned']['max'],
                  st['log_reach_error']['max_abs'] if st['log_reach_error'] else float('nan'),
                  st['posterior_shift_tv'], st['response_shift_max_row_tv'],
                  '%.4f' % st['deterrence_margin_target']['max'] if st['deterrence_margin_target'] else '-',
                  '%.4f' % st['deterrence_margin_own']['max'] if st['deterrence_margin_own'] else '-',
                  st['deterrence_lost_types'], st['deterrence_types']))


if __name__ == '__main__':
    main()
