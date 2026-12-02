# SPDX-License-Identifier: BSL-1.0
"""Frozen checkpoint replay of the NNUE self-play proposal and B/BH shadow accounts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import negamix_cpp
import numpy as np
import torch
from numba import njit

from belief_bootstrap_game import Benchmark
from budget_error import BudgetErrors
from generic_neural_tree import evaluate, forward
from ld6_benchmark import LD6Benchmark
from negamix_nnue import NegamixNNUE


@njit
def seat_zero_estimate(tree, histories, reach, conditional, scale):
    """Use NNUE state values at the first public decision following each action."""
    children, owners, info, chance, utility = tree[:5]
    q = np.zeros((len(tree[-3]), tree[-1]))
    boundary = np.empty(len(owners))
    for h, obs, type0, _ in histories:
        boundary[h] = scale * conditional[obs, 0, type0]
    for h in range(len(owners)-1, -1, -1):
        if owners[h] == -1:
            boundary[h] = utility[h]
        elif owners[h] == -2:
            weighted = 0.
            for c in children[h]:
                if c < 0:
                    break
                weighted += (chance[c]/chance[h])*boundary[c]
            boundary[h] = weighted
        elif owners[h] == 0:
            row = info[h]
            for a, c in enumerate(children[h]):
                if c < 0:
                    break
                q[row, a] += chance[h]*reach[h, 1]*boundary[c]
    return q


@njit
def own_weights(policy, parent):
    out = np.empty_like(policy)
    for i, (row, slot) in enumerate(parent):
        reach = 1. if row < 0 else out[row, slot]
        out[i] = reach*policy[i]
    return out


@njit
def joint_by_row(tree, reach):
    _, owners, info, chance = tree[:4]
    out = np.zeros(len(tree[-3]))
    for h in range(len(owners)):
        if owners[h] == 0:
            out[info[h]] += chance[h]*reach[h, 0]*reach[h, 1]
    return out


class FrozenCheckpoint:
    def __init__(self, path):
        with gzip.open(path, 'rb') as stream:
            data = torch.load(stream, weights_only=False, map_location='cpu')
        self.name = name = data['cfg']['game']
        self.batch = data['cfg']['batch']
        self.setup = data['setup']
        self.start = data['progress']['rounds']
        self.seed = data['cfg']['seed']
        self.state = data['state']
        self.game = game = LD6Benchmark() if name == 'ld6' else Benchmark(name)
        self.native = native = negamix_cpp.Game(name, 'materialized')
        meta = native.info()
        np.testing.assert_array_equal(meta['groups'], game.game.groups)
        self.seat_zero = meta['seats'] == 0
        self.parents = meta['parents']
        self.type_mask = np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1)
        self.independent = getattr(game, 'independent_chance', False)
        factors = game.chance_factors if self.independent else None
        self.compatibility = tuple(torch.from_numpy(x) for x in factors) if factors is not None else torch.from_numpy(game.chance)
        self.mask = torch.from_numpy(self.type_mask)
        self.legal = torch.from_numpy(game.legal)
        model = NegamixNNUE(len(game.features.vocabulary), game.channels, game.width,
                            joint_input=self.setup.get('belief_input', 'joint') == 'joint',
                            independent_chance=self.independent).double()
        model.load_state_dict(data['playing'])
        self.model = model.eval()
        self.rows = game.row_obs, game.seat[game.row_obs], game.row_rank

    def inference(self, p=None):
        ranges = None
        if p is not None:
            own = self.game.inputs(p)*self.type_mask
            total = own.sum(-1, keepdims=True)
            ranges = torch.from_numpy(np.divide(own, total, out=np.zeros_like(own), where=total > 0))
        with torch.no_grad():
            return self.model(self.game.features, self.compatibility, self.mask, self.legal,
                              ranges=ranges, need_joint=False)

    def errors(self, name, target):
        predicted = self.inference(target)['policy'].numpy()[self.rows]
        tv = .5*np.abs(predicted-target).sum(1)
        return {name+'_target_exploit': self.native.exploit(target),
                name+'_network_exploit': self.native.exploit(predicted),
                name+'_row_tv_mean': float(tv.mean()),
                name+'_row_tv_max': float(tv.max())}

    def gains(self, old, learned_values):
        reach = forward(old, self.game.tree)
        exact, root = evaluate(old, reach, self.game.tree, 0)
        if self.game.matrix:
            predicted = [exact, exact]
        else:
            heads = [self.inference(old)['values'].numpy(), learned_values]
            predicted = [seat_zero_estimate(self.game.tree, self.game.histories, reach, v, self.game.scale)
                         for v in heads]
        rows = self.seat_zero
        return [q[rows]-(q[rows]*old[rows]).sum(1, keepdims=True) for q in (exact, *predicted)], root, joint_by_row(self.game.tree, reach)[rows]

def replay(checkpoint, model, schedule, batches, inject=True):
    state = tuple(np.ascontiguousarray(x).copy() for x in model.state)
    budget = negamix_cpp.PredictionBudget.restore(0., model.start, model.start, [0, 0, 0], 0)
    forecast = np.zeros(2)
    observer = BudgetErrors(model.game.row_obs[model.seat_zero], model.game.row_rank[model.seat_zero], model.start)
    counts = dict(positive_deltas=0, estimated_sign_mismatch=[0, 0],
                  false_safe=[0, 0], false_reject=[0, 0])
    max_direct_error = 0.
    started = perf_counter()
    network = model.inference()
    neural = network['policy'].numpy()[model.rows]
    learned_values = network['values'].numpy()
    p, _, average, _ = state
    label = f'results/ld6-nnue/D-factors/ld6-{model.seed}/checkpoint.pt.gz' if model.name == 'ld6' else str(checkpoint)
    metrics = dict(checkpoint=label, game=model.name, seed=model.seed, phase=model.setup['phase'],
                   source_round=model.start, batch_size=model.batch, schedule=schedule, inject=inject,
                   nnue_exploit=model.native.exploit(neural), requires_estimated_leaf=not model.game.matrix)
    with checkpoint.open('rb') as stream:
        metrics['checkpoint_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    for b in range(batches+1):
        if b:
            if inject:
                p[:] = neural
            for index in range(model.batch):
                old = p.copy()
                old_regrets = state[1][model.seat_zero].copy()
                gains, old_value, joint = model.gains(old, learned_values)
                previous = budget.snapshot()
                model.native.advance_guarded(*state, 1, budget, schedule)
                current = budget.checkpoint()
                weights = own_weights(p, model.parents)[model.seat_zero]
                j = np.array([np.sum(weights*g) for g in gains])
                t = current[2]
                fade = ((t-1)/t)**5
                expected = fade*previous[0]+j[0]
                if abs(expected-current[0]) > 1e-11:
                    raise AssertionError((expected, current, j, model.name))
                preferred = 0 if schedule == 'b-pdcfr+' else 1
                preferred_j = j
                if current[3][preferred] == previous[3][preferred]:
                    d_prev = (t-1)**2.3 / ((t-1)**2.3+1)
                    d = t**2.3 / (t**2.3+1)
                    lam = 1. if preferred == 0 else d/2
                    legal = np.arange(old.shape[1])[None, :] < model.game.game.counts[model.seat_zero, None]
                    z = np.maximum(0., d*np.maximum(0., d_prev*old_regrets+gains[0])+lam*gains[0])*legal
                    mass = z.sum(1, keepdims=True)
                    proposal = old.copy()
                    proposal[model.seat_zero] = np.divide(z, mass, out=legal/legal.sum(1, keepdims=True), where=mass > 0)
                    rw = own_weights(proposal, model.parents)[model.seat_zero]
                    preferred_j = np.array([np.sum(rw*g) for g in gains])
                predicted_balance = fade*forecast+preferred_j[1:]
                exact_balance = fade*previous[0]+preferred_j[0]
                forecast = fade*forecast+j[1:]
                counts['positive_deltas'] += int(j[0] > 1e-13)
                for side in range(2):
                    counts['estimated_sign_mismatch'][side] += int(
                        j[0]*j[side+1] < 0 and min(abs(j[0]), abs(j[side+1])) > 1e-13)
                    counts['false_safe'][side] += int(predicted_balance[side] >= 1e-12 and exact_balance < -1e-12)
                    counts['false_reject'][side] += int(predicted_balance[side] < -1e-12 and exact_balance >= 0.)
                errors = np.array([np.sum(weights*(estimated-gains[0]), axis=1)
                                   for estimated in gains[1:]])
                movement = observer.update(fade, errors, old[model.seat_zero], p[model.seat_zero],
                                           weights, joint, exact_balance, predicted_balance)
                if index == 0:
                    after = old.copy()
                    after[model.seat_zero] = p[model.seat_zero]
                    _, current_value = evaluate(after, forward(after, model.game.tree), model.game.tree, 0)
                    error = abs(current_value-old_value-j[0])
                    max_direct_error = max(max_direct_error, error)
                    if error > 2e-12:
                        raise AssertionError((model.name, t, error))
                yield dict(metrics, kind='iteration', iteration=t, batch=b, exact_j=float(j[0]),
                           estimated_j=j[1:].tolist(), exact_account=current[0],
                           estimated_account=forecast.tolist(), accepted=current[3],
                           exact_budget_over_window_weight=current[0]/observer.window,
                           estimated_budget_over_window_weight=(forecast/observer.window).tolist(),
                           exact_budget_over_full_weight=current[0]/observer.full,
                           estimated_budget_over_full_weight=(forecast/observer.full).tolist(),
                           movement_tv=movement,
                           preferred_exact_balance=float(exact_balance),
                           preferred_estimated_balance=predicted_balance.tolist(),
                           clamp_events=current[5], max_roundoff_deficit=current[6])
        target_average = model.native.policy(average)
        yield dict(metrics, kind='targets', batch=b, iteration=budget.snapshot()[1],
                   seconds=perf_counter()-started, exact_account=budget.snapshot()[0],
                   estimated_account=forecast.tolist(), max_value_difference_residual=max_direct_error,
                   **counts, **observer.summary(), **model.errors('current', p),
                   **model.errors('average', target_average))
    yield dict(metrics, kind='attribution', batch=batches, **observer.attribution())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--batches', type=int, default=8)
    parser.add_argument('--scaffold-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for checkpoint in args.checkpoints:
        model = FrozenCheckpoint(checkpoint)
        for schedule in ('b-pdcfr+', 'bh-pdcfr+'):
            for row in replay(checkpoint, model, schedule, args.batches, inject=not args.scaffold_only):
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
