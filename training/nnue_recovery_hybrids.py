"""One-component replacement experiments for neural CFR+. SPDX-License-Identifier: BSL-1.0."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark, GAMES_ORDER, values
from belief_bootstrap_net import policy_targets, rollout
from belief_bootstrap_train import forecast, losses, model, parameter_count, save
from generic_neural_tree import evaluate, forward, policy, realization, strategic_step
from nnue_recovery_reference import initial_regret


def array(tensor):
    return tensor.detach().numpy()


def belief_loss(out, game, target):
    log_b = out.log_belief.masked_fill(~game.features.valid_deals, 0.)
    return -(torch.as_tensor(target.joint) * log_b).sum(1).mean()


def row_data(game, head):
    return head[game.row_obs, game.row_rank]


def averaging_rate(t, power):
    return 2. / (t + 1) if power == 1 else 6. * t / ((t + 1) * (2 * t + 1))


def positive(x, mask):
    return np.maximum(x, 0.) * mask


def regret_loss(raw, target, mask, formulation):
    truth = torch.as_tensor(np.asarray(target))
    error = raw - truth
    if formulation in ('raw', 'normalized', 'nonnegative'):
        if formulation == 'nonnegative':
            error = raw.clamp_min(0.) - truth
        return error[mask].square().mean()
    mass = truth.clamp_min(0.).sum(1, keepdim=True)
    scaled = (error / mass.clamp_min(.01))[mask].square().mean()
    if formulation == 'scale-aware':
        return scaled
    scores = raw.clamp_min(0.) * mask
    total = scores.sum(1, keepdim=True)
    uniform = mask / mask.sum(1, keepdim=True)
    # A small uniform pseudocount keeps the surrogate differentiable near
    # zero scores. The recurrent readout uses exact regret matching.
    predicted = (scores + 1e-4 * uniform) / (total + 1e-4)
    desired = torch.where(mass > 0., truth.clamp_min(0.) / mass.clamp_min(1e-300), uniform)
    p_error = (predicted - desired)[mask].square().mean()
    return p_error if formulation == 'policy' else scaled + p_error


def errors(game, expected, actual):
    mask = game.legal[game.row_obs]
    delta = (actual - expected)[mask]
    p_before = policy(expected, game.game.counts)
    p_after = policy(actual, game.game.counts)
    tv = .5 * np.abs(p_before - p_after).sum(1)
    mass = np.maximum(expected, 0.).sum(1)
    relative = np.abs(actual - expected).sum(1) / np.maximum(mass, 1e-12)
    small = (mass > 0.) & (mass <= np.quantile(mass[mass > 0.], .1)) if np.any(mass > 0.) else mass > 0.
    return dict(bias=float(delta.mean()), maximum=float(np.abs(delta).max()),
                rms=float(np.sqrt(np.mean(delta**2))), row_relative_max=float(relative.max()),
                row_relative_median=float(np.median(relative)), rm_tv_mean=float(tv.mean()),
                rm_tv_max=float(tv.max()),
                small_mass_tv=float(tv[small].mean()) if small.any() else None,
                support_changes=int(np.count_nonzero(((expected > 0.) != (actual > 0.)) & mask)),
                spurious_positive=int(np.count_nonzero((expected <= 0.) & (actual > 0.) & mask)),
                pre_exploit=game.exploit(p_before), post_exploit=game.exploit(p_after))


def belief_cfv(game, p, reach, posterior, exact, seat):
    """Replace the opponent distribution while retaining exact CF mass and leaves."""
    if game.matrix:
        return exact, 0
    children, _, info, chance = game.tree[:4]
    continuation = values(p, game.tree)
    result = np.zeros_like(exact)
    fallback = 0
    for i, (obs, rank) in enumerate(game.game.groups):
        if game.game.seats[i] != seat:
            continue
        compatible = game.histories[game.histories[:, 1] == obs]
        pair = posterior[obs].reshape(3, 3)
        pair = pair if seat == 0 else pair.T
        row = pair[rank]
        if reach[obs, seat, rank] == 0. or row.sum() <= 0.:
            # At zero own reach the joint posterior cannot identify this
            # counterfactual conditional. Keep the exact control on those rows.
            result[i] = exact[i]
            fallback += 1
            continue
        likelihood = np.zeros(3)
        numerators = np.zeros((3, game.width))
        for h, _, a, b in compatible:
            if info[h] != i:
                continue
            opponent = b if seat == 0 else a
            likelihood[opponent] += chance[h]
            for move, child in enumerate(children[h, :game.game.counts[i]]):
                numerators[opponent, move] += chance[h] * (1 - 2 * seat) * continuation[child]
        by_type = np.divide(numerators, likelihood[:, None], out=np.zeros_like(numerators),
                            where=likelihood[:, None] > 0.)
        tree_reach = reach[obs, 1 - seat]
        cf_mass = likelihood @ tree_reach
        result[i] = cf_mass * (row / row.sum()) @ by_type
    return result, fallback


def projected(game, net, context, target, inputs, fit_steps, optimizer, formulation):
    mask = torch.as_tensor(game.legal[game.row_obs])

    def objective():
        out = forecast(game, net, context, target.joint)
        terms = []
        for head, expected in inputs.items():
            raw = getattr(out, head)
            if head == 'log_belief':
                terms.append(belief_loss(out, game, target))
            elif head == 'regret':
                terms.append(regret_loss(row_data(game, raw), expected, mask, formulation))
            elif head in ('policy', 'average'):
                terms.append((row_data(game, raw) - torch.as_tensor(expected))[mask].square().mean())
            else:
                delta = raw - torch.as_tensor(expected)
                terms.append(delta[torch.as_tensor(target.cfv_mask)].square().mean()
                             if head == 'cfv' else delta.square().mean())
        return sum(terms)

    for _ in range(fit_steps):
        optimizer.zero_grad(set_to_none=True)
        objective().backward()
        optimizer.step()
    with torch.no_grad():
        return forecast(game, net, context, target.joint)


def run(game, seed, arm, horizon, steps, formulation, method, variant, emit, audit=None):
    cfg = dict(variant=variant, width=64, init_bias=.08, seed=seed, arm=arm,
               method=method, formulation=formulation, inner_steps=steps)
    torch.manual_seed(seed)
    net = model(game, cfg, True)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
    g = game.game
    mask = game.legal[game.row_obs]
    regret = initial_regret(game, seed)
    p = policy(regret, g.counts)
    total = np.zeros_like(regret)
    neural_total = total.copy()
    scale = 1.
    discounted = method == 'dcfr'
    elapsed = traversals = evaluations = optimizer_steps = 0
    emit(dict(**cfg, game=game.name, iteration=0, current=game.exploit(p),
              average=game.exploit(policy(total, g.counts)), elapsed=0.,
              traversals=0, optimizer_steps=0, evaluation_traversals=0,
              parameter_count=0 if arm == 'A' else parameter_count(net)))
    for t in range(1, horizon + 1):
        clock = perf_counter()
        original = p.copy()
        context = game.feature_ranges(game.inputs(original))
        target = game.targets(original) if arm != 'A' else None
        rate = averaging_rate(t, 2 if discounted else 1)
        batch = realization(original, forward(original, game.tree), game.tree)
        total = (1. - rate) * total + rate * batch
        next_total = (1. - rate) * neural_total + rate * batch
        traversals += 1 + (0 if arm == 'A' else 3)
        if arm == 'H' and t > 1:
            with torch.no_grad():
                old = forecast(game, net, context, target.joint)
            regret = array(row_data(game, old.regret)) * scale
            next_total = (1. - rate) * positive(array(row_data(game, old.average)), mask) + rate * batch
        power = t**1.5 / (1. + t**1.5)
        negative = t**.5 / (1. + t**.5)
        fallback = 0
        cfv_rms = []
        for seat in (0, 1):
            q, _ = evaluate(p, forward(p, game.tree), game.tree, seat)
            traversals += 2
            changed = g.seats == seat
            if arm in ('E', 'F'):
                reach = game.inputs(p)
                seat_target = game.targets(p, reach)
                traversals += 3
                head = 'cfv' if arm == 'E' else 'log_belief'
                prediction = projected(game, net, game.feature_ranges(reach), seat_target,
                                       {head: seat_target.cfv}, steps, optimizer, formulation)
                optimizer_steps += steps
                if arm == 'E':
                    approximate = array(prediction.cfv)[game.row_obs, g.seats, game.row_rank, 1:] * game.scale
                else:
                    approximate, count = belief_cfv(game, p, reach, array(prediction.log_belief.exp()), q, seat)
                    fallback += count
                    traversals += 1
                cfv_rms.append(float(np.sqrt(((approximate - q)[changed][mask[changed]]**2).mean())))
                q = approximate
            strategic_step(regret, p, q, g.counts, g.seats, seat, discounted, power, negative)
            p[changed] = policy(regret, g.counts)[changed]
        expected = regret.copy()
        desired = policy(regret, g.counts)
        projection = {}
        decoded = None
        if arm in ('B', 'C', 'D', 'G', 'H'):
            raw = formulation == 'raw'
            scale = 1. if raw else max(1., float(np.max(np.abs(regret))))
            heads = {}
            if arm == 'B':
                heads['policy'] = row_data(game, policy_targets(game, desired))
            if arm in ('C', 'G'):
                heads['regret'] = regret / scale
            if arm in ('D', 'G'):
                heads['average'] = next_total
            if arm == 'H':
                for _ in range(steps):
                    optimizer.zero_grad(set_to_none=True)
                    loss = losses(game, net, context, target, desired,
                                  memory=(regret / scale, next_total, None))
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    out = forecast(game, net, context, target.joint)
            else:
                out = projected(game, net, context, target, heads, steps, optimizer, formulation)
            optimizer_steps += steps
            if arm in ('C', 'G', 'H'):
                decoded = array(row_data(game, out.regret)) * scale * mask
                if not discounted:
                    decoded = positive(decoded, mask)
                projection = errors(game, expected, decoded)
                evaluations += 4
                regret = decoded
                if arm != 'H':
                    p = policy(regret, g.counts)
            if arm in ('B', 'H'):
                p = rollout(game, net)[0]
            if arm in ('D', 'G', 'H'):
                neural_total = positive(array(row_data(game, out.average)), mask)
        elapsed += perf_counter() - clock
        avg = policy(total, g.counts)
        readout = (rollout(game, net, True)[0] if arm == 'H' else
                   policy(neural_total, g.counts) if arm in ('D', 'G') else avg)
        current, exact_average, neural_average = map(game.exploit, (p, avg, readout))
        evaluations += 8
        if audit is not None:
            audit[f'{t}_policy'] = p.copy()
            if decoded is not None:
                audit[f'{t}_target'] = expected
                audit[f'{t}_projected'] = decoded.copy()
        emit(dict(**cfg, game=game.name, iteration=t, current=current, average=exact_average,
                  neural_average=neural_average, elapsed=elapsed, traversals=traversals,
                  evaluation_traversals=evaluations, optimizer_steps=optimizer_steps,
                  regret_projection=projection, exact_target_exploit=game.exploit(desired),
                  average_tv=float(.5 * np.abs(avg - readout).sum(1).mean()),
                  cfv_rms=cfv_rms, belief_zero_reach_fallback=fallback))
    return net, optimizer, cfg, dict(iteration=horizon, steps=optimizer_steps,
                                      regret_scale=scale, elapsed=elapsed), total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--games', nargs='+', choices=GAMES_ORDER, default=GAMES_ORDER)
    parser.add_argument('--arms', nargs='+', choices=list('ABCDEFGH'), default=list('ABCDEFGH'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 42])
    parser.add_argument('--horizon', type=int, default=64)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--method', choices=['cfr+', 'dcfr'], default='cfr+')
    parser.add_argument('--formulation', choices=['raw', 'normalized', 'scale-aware', 'policy',
                                                   'combined', 'nonnegative'], default='normalized')
    parser.add_argument('--archive-updates', action='store_true')
    parser.add_argument('--variant', default='D', choices=list('ABCD'))
    opts = parser.parse_args()
    torch.set_num_threads(1)
    opts.output.mkdir(exist_ok=True, parents=True)
    for name in opts.games:
        game = Benchmark(name)
        for seed in opts.seeds:
            for arm in opts.arms:
                tag = f'hybrid-{name}-{seed}-{arm}-{opts.method}-{opts.formulation}-{opts.steps}-{opts.variant}'
                audit = {} if opts.archive_updates else None
                with (opts.output / f'{tag}.jsonl').open('w') as stream:
                    def emit(row):
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                        stream.flush()
                    net, optimizer, cfg, state, _ = run(
                        game, seed, arm, opts.horizon, opts.steps, opts.formulation, opts.method,
                        opts.variant, emit, audit)
                if audit is not None:
                    np.savez_compressed(opts.output / f'{tag}.npz', **audit)
                if arm == 'H':
                    save(opts.output / f'{tag}.pt.gz', net, optimizer, cfg, state)
                print(tag, flush=True)


if __name__ == '__main__':
    main()
