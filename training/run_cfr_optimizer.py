"""Exact optimizer comparison and warm-start time-to-target. SPDX-License-Identifier: BSL-1.0."""

import argparse
from dataclasses import asdict
import gzip
from hashlib import sha256
import itertools
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from belief_bootstrap_net import rollout
from belief_bootstrap_train import forecast, load, model
from cfr_optimizer import SCHEDULES, advance, state_from
from generic_neural_cfr import canonical
from generic_neural_tree import best_responses, forward, policy, realization
from nnue_recovery_reference import initial_regret


TARGETS = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)


def grid(horizon):
    return sorted({0, horizon, *range(1, min(32, horizon) + 1),
                   *(min(horizon, round(2**(k / 8))) for k in range(40, horizon.bit_length() * 8))})


def average_mass(t, gamma):
    if gamma == 1:
        return (t + 1) / 2
    return np.sum((np.arange(1, t + 1, dtype=float) / t)**gamma)


def blueprint(game, checkpoint):
    old = load(checkpoint)
    net = model(game, old['cfg'], True)
    net.load_state_dict(old['net'])
    tick = perf_counter()
    with torch.no_grad():
        p = rollout(game, net, True)[0]
        old_out = forecast(game, net, np.zeros((len(game.seat), 6)), None)
    indices = game.row_obs, game.row_rank
    counts = game.game.counts
    r = canonical(old_out.regret.numpy()[indices].copy(), counts, 2e-13) * old['stats']['scale']
    a = canonical(old_out.average.numpy()[indices].copy(), counts, 2e-13)
    return p, r, a, old['stats']['iteration'], perf_counter() - tick


def warm(game, frozen, tag, method):
    p, memory, a, t, _ = frozen
    if tag == 'native':
        if method != 'cfr+':
            raise ValueError('only archived CFR+ has a compatible native state')
        return (policy(memory, game.game.counts), memory.copy(),
                a * average_mass(t, 1), np.zeros_like(a)), t, t
    state = state_from(p)
    if tag == 'fresh' or tag == 'fallback':
        return state, 0, 0
    kind, prior = tag.rsplit('-', 1)
    prior = int(prior)
    if kind in ('prior', 'regret'):
        state[1][:] = .1 * np.sqrt(prior) * p
    if kind in ('prior', 'prior-average'):
        profile = realization(p, forward(p, game.tree), game.tree)
        state[2][:] = average_mass(prior, SCHEDULES[method].gamma) * profile
    # In the prior-average lane only the accumulation clock needs its prior
    # mass. In the clock lane neither pseudo-regrets nor average are added.
    rc = prior if kind in ('prior', 'clock') else 0
    ac = prior if kind in ('prior', 'prior-average') else 0
    return state, rc, ac


def residual(game, p, exact):
    """Single-row Nash substitutions are offline sensitivities, not additive losses."""
    base = game.exploit(p)
    indicators = np.empty(len(p))
    for i, row in enumerate(exact):
        altered = p.copy()
        altered[i] = row
        indicators[i] = base - game.exploit(altered)
    reach = forward(p, game.tree)[game.tree[6], game.game.seats]
    return dict(row_response_delta=indicators.tolist(), own_reach=reach.tolist(),
                private_rank=game.row_rank.tolist(), public_depth=game.depth[game.row_obs].tolist(),
                seat=game.game.seats.tolist())


def run(game, method, regime, seed, horizon, state, clocks, direct, emit, extra, exact):
    schedule = SCHEDULES[method]
    tree = game.tree
    counts = game.game.counts
    start = certificate_time = 0
    elapsed = extra.get('setup_seconds', 0.)
    cert_calls = accepted = 0
    prior = direct.copy()
    last_p = state[0].copy()
    baseline = game.exploit(prior)
    retained = baseline
    retained_policy = prior
    endpoint = set()
    for iteration in grid(horizon):
        tick = perf_counter()
        advance(state, tree, schedule, start, iteration, *clocks)
        p, r, avg, imm = state
        current = p
        average = policy(avg, counts) if iteration or np.any(avg) else direct
        elapsed += perf_counter() - tick
        a = game.exploit(average)
        deployed = a
        if regime == 'fallback' and iteration:
            tick = perf_counter()
            # Evaluate the candidate's true complete-policy exploitability via
            # the two independent exact BRs available on this finite ladder.
            certified = max(0., float(best_responses(average, tree).sum() / 2))
            if certified < retained:
                retained = certified
                retained_policy = average.copy()
                accepted += 1
            cert_calls += 2
            deployed = retained
            certificate_time += perf_counter() - tick
        row = dict(game=game.name, unit='BB/hand' if game.name == 'leduc' else 'native payoff/hand',
                   seed=seed, method=method, schedule=asdict(schedule), regime=regime,
                   iteration=iteration, regret_clock=clocks[0], average_clock=clocks[1],
                   current=game.exploit(current), average=a, deployed=deployed, initial=baseline,
                   seconds=elapsed, certificate_seconds=certificate_time,
                   tree_passes=4 * iteration, critic_calls=2 * iteration, prediction_passes=0,
                   certificate_br_calls=cert_calls, total_tree_passes=4 * iteration + 3 * cert_calls // 2,
                   accepted=accepted,
                   instant_max=float(np.abs(imm).max()), instant_rms=float(np.sqrt((imm**2).mean())),
                   regret_max=float(np.abs(r).max()), regret_rms=float(np.sqrt((r**2).mean())),
                   sampled_policy_tv=float(.5 * np.abs(current - last_p).sum(1).mean()),
                   sampled_support_changes=int(np.count_nonzero((current > 1e-12) != (last_p > 1e-12))),
                   state_bytes=sum(x.nbytes for x in state),
                   process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                   **extra)
        if regime == 'fallback':
            row['deployed_sha256'] = sha256(retained_policy.tobytes()).hexdigest()
        if game.name == 'leduc':
            crossings = {target for target in TARGETS if a <= target} - endpoint
            if crossings or iteration in (0, horizon):
                row['residual'] = residual(game, average, exact)
            endpoint.update(crossings)
        emit(row)
        start = iteration
        last_p = current.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path)
    parser.add_argument('--games', nargs='+', choices=GAMES_ORDER, default=GAMES_ORDER)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 42])
    parser.add_argument('--methods', nargs='+', choices=SCHEDULES, default=list(SCHEDULES)[:4])
    parser.add_argument('--horizon', type=int)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    first = Benchmark(args.games[0])
    start = initial_regret(first, 0)
    advance(state_from(policy(start, first.game.counts)), first.tree, SCHEDULES['pdcfr+'], 0, 1)
    for name in args.games:
        game = Benchmark(name)
        exact = game.exact_policy() if name == 'leduc' else None
        for seed, method in itertools.product(args.seeds, args.methods):
            if args.checkpoints is None:
                p = policy(initial_regret(game, seed), game.game.counts)
                states = [('matched', state_from(p), (0, 0), p, {})]
                horizon = args.horizon or (131072 if name == 'leduc' else 4194304)
            else:
                path = args.checkpoints / f'factor-{name}-cfr+-{seed}-gate-0.001.pt.gz'
                frozen = blueprint(game, path)
                tags = ['fresh', 'fallback', 'prior-16', 'prior-256', 'regret-64',
                        'prior-average-64', 'clock-64']
                if method == 'cfr+':
                    tags.append('native')
                states = []
                meta = dict(checkpoint=path.name, checkpoint_sha256=sha256(path.read_bytes()).hexdigest())
                for tag in tags:
                    tick = perf_counter()
                    state, rc, ac = warm(game, frozen, tag, method)
                    setup = frozen[-1] + perf_counter() - tick
                    states.append((tag, state, (rc, ac), frozen[0], dict(**meta, setup_seconds=setup)))
                horizon = args.horizon or 32768
            out = args.output / f'{name}-{seed}-{method}.jsonl.gz'
            with gzip.open(out, 'wt') as stream:
                for regime, state, clocks, direct, meta in states:
                    run(game, method, regime, seed, horizon, state, clocks, direct,
                        lambda row: stream.write(json.dumps(row, allow_nan=False) + '\n'), meta, exact)
            print(out.name, flush=True)


if __name__ == '__main__':
    main()
