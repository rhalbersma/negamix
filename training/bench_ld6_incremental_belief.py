"""LD6 incremental log-factor controls. SPDX-License-Identifier: BSL-1.0."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from generic_neural_tree import best_responses, evaluate, forward
from ld6 import OBSERVATION, PUBLIC, FACES, ld6
from ld6_incremental_belief import LogFactor, enumerate_factors, posterior, posterior_tv

MODES = ('exact', 'clipped', 'adaptive', 'fine')


def policy_rows(game):
    groups = game.groups
    rows = tuple(np.flatnonzero(groups[:, 0] == o) for o in range(len(PUBLIC)))
    for rr in rows:
        np.testing.assert_array_equal(groups[rr, 1], np.arange(len(rr)))
    return rows


@njit
def response(profile, tree, seat):
    _, owners, _, chance, payoff, seq, _, parent, counts, seats, width = tree
    reach = forward(profile, tree)
    out = profile.copy()
    weighted = np.zeros((len(counts), width))
    for h in range(len(owners)):
        if owners[h] == -1:
            i, a = seq[seat, h]
            if i >= 0:
                weighted[i, a] += (1 - 2*seat)*chance[h]*reach[h, 1-seat]*payoff[h]
    for i in range(len(counts)-1, -1, -1):
        if seats[i] == seat:
            a = np.argmax(weighted[i, :counts[i]])
            out[i] = 0.
            out[i, a] = 1.
            j, b = parent[i]
            if j >= 0:
                weighted[j, b] += weighted[i, a]
    return out


def score(profile, game, rows):
    tree = game.data
    br = best_responses(profile, tree)
    # Seat 1's best response to seat 0 evaluates accept versus doubt before obs 2.
    # Bypass seat 1's own reach, including types that take doubt in the actual policy.
    reply = response(profile, tree, 1)
    reach = forward(reply, tree)
    q, value = evaluate(reply, reach, tree, 1)
    np.testing.assert_allclose(-value, br[1], atol=2e-13, rtol=0.)
    _, actors, info, chance = tree[:4]
    decisions = np.flatnonzero(actors >= 0)
    obs = np.full(len(actors), -1)
    obs[decisions] = game.groups[info[decisions], 0]
    entry = obs == 1
    entry_cf = np.bincount(info[entry], weights=chance[entry]*reach[entry, 0],
                           minlength=len(game.groups))[rows[1]]
    gains = q[rows[1], 1] - q[rows[1], 0]
    next_obs = obs == 2
    # Match the fixed-exploiter audit in #84. Seat 1 acts at obs 2. Compute the
    # value of changing one defender action with either fixed or reoptimized
    # defender continuation, keeping the exploiter's best response frozen.
    attacked = response(profile, tree, 0)
    attacked_reach = forward(attacked, tree)
    q_fixed, exploit_value = evaluate(attacked, attacked_reach, tree, 1)
    np.testing.assert_allclose(exploit_value, br[0], atol=2e-13, rtol=0.)
    defended = response(attacked, tree, 1)
    q_reopt, _ = evaluate(defended, attacked_reach, tree, 1)
    defended_rows = rows[2]
    base = np.sum(profile[defended_rows] * q_fixed[defended_rows], axis=1)
    ids = info[next_obs]
    own = np.zeros(len(game.groups))
    own[ids] = attacked_reach[next_obs, 1]
    mass = np.bincount(ids, weights=chance[next_obs]*attacked_reach[next_obs, 0],
                       minlength=len(game.groups))[defended_rows]
    fixed_gap = q_fixed[defended_rows, :game.counts[defended_rows[0]]].max(axis=1) - base
    reopt_gap = q_reopt[defended_rows, :game.counts[defended_rows[0]]].max(axis=1) - base
    get_margin = lambda x: [float(g/m) if m else None for g, m in zip(x, mass)]
    # Best-response deterrence margins even when the unconstrained exploiter
    # never enters. The gap compares opening claim 1 against its best alternative.
    root_q, _ = evaluate(attacked, attacked_reach, tree, 0)
    opening_margin = FACES * (root_q[rows[0], 1:].max(axis=1) - root_q[rows[0], 0])
    forced = attacked.copy()
    forced[rows[0]] = 0.
    forced[rows[0], 0] = 1.
    forced_reach = forward(forced, tree)
    forced_q, _ = evaluate(forced, forced_reach, tree, 1)
    forced_base = np.sum(profile[defended_rows] * forced_q[defended_rows], axis=1)
    forced_gap = forced_q[defended_rows, :game.counts[defended_rows[0]]].max(axis=1) - forced_base
    forced_obs2_reach = np.sum(chance[next_obs]*np.prod(forced_reach[next_obs], axis=1))
    return dict(exploitability=float(br.sum() / 2), best_response_values=br.tolist(),
                obs2_claim_one_deterrence_by_root_roll=opening_margin.tolist(),
                obs2_forced_claim_one_reach=float(forced_obs2_reach),
                obs2_forced_claim_one_d1_fixed=float(own[defended_rows] @ forced_gap),
                obs2_exploiter_br_reach=float(mass @ own[defended_rows]),
                obs2_defender_d1_fixed=float(own[defended_rows] @ fixed_gap),
                obs2_defender_d1_reopt=float(own[defended_rows] @ reopt_gap),
                obs2_defender_cf_mass=mass.tolist(),
                obs2_defender_conditional_d1_fixed=get_margin(fixed_gap),
                obs2_defender_conditional_d1_reopt=get_margin(reopt_gap),
                obs2_br_reach=float(np.sum(chance[next_obs]*np.prod(reach[next_obs], axis=1))),
                obs2_cf_entry_mass=entry_cf.tolist(),
                obs2_accept_minus_doubt=[float(g/m) if m else None for g, m in zip(gains, entry_cf)])


def compare_factors(exact, scored):
    for a, b in zip(exact, scored):
        live = a.live()
        np.testing.assert_array_equal(b.live(), live)
        if live.any():
            error = np.ptp(a.logs()[live] - b.logs()[live])
            if error > b.error + 2e-11:
                raise AssertionError((error, b.error))
    tv = posterior_tv(posterior(exact), posterior(scored))
    bound = np.tanh(sum(b.error for b in scored) / 4)
    if tv > bound + 2e-11:
        raise AssertionError((tv, bound))
    return tv, bound


def memory(iterator):
    # Active path only. Count shared (unmodified) factor objects once.
    active = []
    peak = payload = 0
    formats = Counter()
    for path, pair in iterator:
        active[len(path):] = [pair]
        objects = {id(f): f for p in active for f in p}
        peak = max(peak, sum(f.bytes for f in objects.values()))
        payload = max(payload, sum(f.values.nbytes +
                                   (0 if f.support is None else f.support.nbytes)
                                   for f in objects.values()))
        formats.update(f.values.dtype.name for f in pair)
    return dict(factor_bytes=peak, payload_bytes=payload, formats=dict(formats))


def leduc_witness(path):
    case = json.loads(path.read_text())['coarse_tail']
    compatibility = np.outer([1, 2, 2], [1, 2, 2]) - np.diag([1, 2, 2])
    expected = np.asarray(case['exact_posterior'])
    out = {}
    for mode in MODES:
        pair = [LogFactor.encode(logs, mode)
                for logs in np.log(case['exact_prefix_factors'][0]).reshape(2, 3)]
        for actor, likelihood in case['likelihoods']:
            pair[actor] = pair[actor].observe(likelihood, mode)
        # Apply Leduc board card removal before normalizing the joint.
        joint = compatibility * np.outer(*[f.probability() for f in pair])
        joint /= joint.sum()
        out[mode] = dict(tv=float(.5 * np.abs(expected - joint).sum()),
                         posterior=joint.tolist(), formats=[f.values.dtype.name for f in pair],
                         bound=float(np.tanh(sum(f.error for f in pair) / 4)))
    np.testing.assert_allclose(out['exact']['posterior'], expected, atol=1e-14)
    np.testing.assert_allclose(out['clipped']['posterior'], case['coarse_posterior'], atol=1e-14)
    return out


@njit
def gather_histories(profile, tree, groups, nobs):
    """Independent materialized joint calculation, used only in the replay audit."""
    edges, owners, info, chance = tree[:4]
    reach = forward(profile, tree)
    types = np.zeros((len(owners), 2), dtype=np.int32)
    marginals = np.zeros((nobs, 2, FACES**3))
    for h in range(len(owners)):
        actor = owners[h]
        if actor >= 0:
            obs, channel = groups[info[h]]
            if types[h, actor] != channel:
                raise ValueError('incorrect private history index')
            mass = chance[h] * reach[h, 0] * reach[h, 1]
            for seat in (0, 1):
                marginals[obs, seat, types[h, seat]] += mass
        for slot, c in enumerate(edges[h]):
            if c < 0:
                break
            types[c] = types[h]
            if actor == -2:
                seat = owners[c]
                types[c, seat] = FACES * types[h, seat] + slot
    return marginals


def adversarial_tail():
    # The leading history can be ruled out later, even though its reach was
    # positive at the first public state. The sixth die side is impossible.
    logs = np.array([0., -80., -90., -9000., -9010., -np.inf])
    stages = ([0., 1., 1., 1., 1., 1.], [0., 0., 0., 1., 1., 1.])
    exact = LogFactor.encode(logs, 'exact')
    result = {}
    for mode in MODES:
        compact = LogFactor.encode(logs, mode)
        result[mode] = []
        for likelihood in stages:
            a = exact.observe(likelihood, 'exact')
            b = compact.observe(likelihood, mode)
            result[mode].append(dict(posterior=b.probability().tolist(), support=b.live().tolist(),
                                     tv=float(.5 * np.abs(a.probability()-b.probability()).sum()),
                                     start_format=compact.values.dtype.name,
                                     conditioned_format=b.values.dtype.name))
    return result


def replay_controls(teachers, game, rows):
    out = []
    for checkpoint in sorted(teachers.glob('*.npz')):
        if checkpoint.name == 'curve.npz':
            continue
        with np.load(checkpoint) as data:
            profile = data['deployed']
            np.testing.assert_array_equal(data['groups'], game.groups)
        policy = lambda p: profile[rows[OBSERVATION[p]]]
        truth = dict(enumerate_factors('exact', policy, OBSERVATION))
        enumerated = gather_histories(profile, game.data, game.groups, len(PUBLIC))
        max_fp64_tv = 0.
        for obs, path in enumerate(PUBLIC):
            p = posterior(truth[path])
            q = tuple(normalized(enumerated[obs, s, :len(w)]) for s, w in enumerate(p))
            max_fp64_tv = max(max_fp64_tv, posterior_tv(p, q))
        if max_fp64_tv > 1e-12:
            raise AssertionError(max_fp64_tv)
        for mode in MODES:
            start = perf_counter()
            for _ in range(20):
                for _, pair in enumerate_factors(mode, policy, OBSERVATION):
                    posterior(pair)
            seconds = (perf_counter() - start) / 20
            records = memory(enumerate_factors(mode, policy, OBSERVATION))
            worst = max((*compare_factors(truth[p], pair), OBSERVATION[p])
                        for p, pair in enumerate_factors(mode, policy, OBSERVATION))
            out.append(dict(checkpoint=checkpoint.name, mode=mode, seconds=seconds,
                            worst_tv=worst[0], bound=worst[1], observation=worst[2],
                            exact_enumeration_tv=max_fp64_tv, **records))
    return out


class FrozenValues:
    def __init__(self, path, adapter):
        import torch
        from negamix_nnue import NegamixNNUE, crelu

        self.torch, self.crelu = torch, crelu
        self.channels = adapter.channels
        model = NegamixNNUE(len(adapter.features.vocabulary), self.channels, adapter.width,
                            joint_input=False, independent_chance=True).double()
        with gzip.open(path, 'rb') as handle:
            model.load_state_dict(torch.load(handle, weights_only=False, map_location='cpu')['playing'])
        self.model = model.eval()
        with torch.no_grad():
            self.shared = crelu(model.shared(model.accumulators(adapter.features)))

    def __call__(self, observations, factors):
        ranges = np.zeros((len(factors), 2, self.channels))
        for i, pair in enumerate(factors):
            for seat, weights in enumerate(pair):
                ranges[i, seat, :len(weights)] = weights
        with self.torch.no_grad():
            inputs = self.torch.cat((self.shared[observations], self.torch.from_numpy(ranges).flatten(1)), dim=1)
            z = self.crelu(self.model.strategic(inputs))
            values = self.model.value(z).reshape(len(factors), 2, self.channels).numpy()
        return [tuple(np.ascontiguousarray(values[i, s, :len(weights)])
                      for s, weights in enumerate(pair)) for i, pair in enumerate(factors)]


def normalized(x):
    total = x.sum()
    return x / total if total else x


def run_search(native, mode, values, blueprint, rows, game, horizon, budget):
    start = perf_counter()
    search = native.Search('ld6', 'procedural', horizon, 'external', blueprint)
    boundary = search.info()['boundary']
    obs = [b['observation'] for b in boundary]
    frontier = [PUBLIC[o] for o in obs]
    for b in boundary:
        for s in (0, 1):
            np.testing.assert_array_equal(b[f'channels{s}'], np.arange(b['types'][s]))
    setup_seconds = perf_counter() - start
    belief_seconds = network_seconds = diagnostic_seconds = 0.
    worst = (0., 0., -1, 0)
    factor_peak = payload_peak = 0
    profile_export_bytes = request_bytes = nnue_input_bytes = 0
    formats = Counter()
    start = perf_counter()
    for iteration in range(1, budget + 1):
        search.begin_round()
        for seat in (0, 1):
            requests = search.prepare(seat)
            lap = perf_counter()
            if mode == 'gathered':
                factors = [tuple(normalized(d[f'range{s}']) for s in (0, 1)) for d in requests]
            else:
                p = search.stitch(False)
                profile_export_bytes = p.nbytes
                policy = lambda path: p[rows[OBSERVATION[path]]]
                encoded = dict((path, pair) for path, pair in
                               enumerate_factors(mode, policy, OBSERVATION, frontier) if path in frontier)
                factors = [tuple(f.probability() for f in encoded[path]) for path in frontier]
            belief_seconds += perf_counter() - lap
            lap = perf_counter()
            output = values(obs, factors)
            network_seconds += perf_counter() - lap
            search.finish(seat, output)
            lap = perf_counter()
            request_bytes = max(request_bytes, sum(d[k].nbytes for d in requests
                                                   for k in ('range0', 'range1', 'mass0', 'mass1')))
            nnue_input_bytes = max(nnue_input_bytes, sum(f.nbytes for pair in factors for f in pair))
            if mode == 'gathered':
                diagnostic_seconds += perf_counter() - lap
                continue
            gathered = [tuple(normalized(d[f'range{s}']) for s in (0, 1)) for d in requests]
            refs = dict((path, pair) for path, pair in
                        enumerate_factors('exact', policy, OBSERVATION, frontier) if path in frontier)
            live = {id(f): f for pair in encoded.values() for f in pair}
            factor_peak = max(factor_peak, sum(f.bytes for f in live.values()))
            payload_peak = max(payload_peak, sum(f.values.nbytes +
                               (0 if f.support is None else f.support.nbytes) for f in live.values()))
            for i, path in enumerate(frontier):
                for f, r, d in zip(refs[path], gathered[i], ('range0', 'range1')):
                    np.testing.assert_array_equal(f.live(), requests[i][d] > 0)
                    np.testing.assert_allclose(f.probability(), r, atol=8e-15, rtol=2e-14)
                tv, bound = compare_factors(refs[path], encoded[path])
                worst = max(worst, (tv, bound, obs[i], iteration))
                formats.update(f.values.dtype.name for f in encoded[path])
            diagnostic_seconds += perf_counter() - lap
    profile = search.stitch(True)
    seconds = (perf_counter() - start) - diagnostic_seconds
    diagnostic = score(profile, game, rows)
    np.testing.assert_allclose(native.best_responses('ld6', profile),
                               diagnostic['best_response_values'], atol=1e-12, rtol=0.)
    return dict(mode=mode, horizon=horizon, iterations=budget, setup_seconds=setup_seconds,
                seconds=seconds, belief_seconds=belief_seconds, network_seconds=network_seconds,
                diagnostic_seconds=diagnostic_seconds, worst_tv=worst[0], worst_bound=worst[1],
                worst_obs=worst[2], worst_iteration=worst[3], factor_bytes=factor_peak,
                payload_bytes=payload_peak, profile_export_bytes=profile_export_bytes,
                request_bytes=request_bytes, decoded_factor_batch_bytes=nnue_input_bytes,
                formats=dict(formats), search_memory=dict(search.memory()), work=dict(search.work()),
                **diagnostic), profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--offpath-control', type=Path)
    parser.add_argument('--teachers', type=Path, default=Path('results/ld6-four-quadrant/q1-pdcfr+'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budgets', type=int, nargs='+', default=[16, 64, 256])
    parser.add_argument('--horizons', nargs='+', default=['d3', 'd7'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    game = ld6()
    rows = policy_rows(game)
    with np.load(args.teachers/'final.npz') as data:
        blueprint = data['deployed']
    broken = blueprint.copy()
    # Deliberately always claim six at obs 2. Positive control for D1.
    broken[rows[2]] = 0.
    broken[rows[2], game.counts[rows[2][0]] - 1] = 1.
    negative = score(blueprint, game, rows)
    positive = score(broken, game, rows)
    if negative['obs2_defender_d1_fixed'] > 1e-5 or positive['obs2_defender_d1_fixed'] < .5:
        raise AssertionError('obs 2 deterrence controls failed')
    replay_result = dict(
        adversarial_tail=adversarial_tail(),
        witness=leduc_witness(Path('results/sog-policy-conditioned-belief/witness.json')),
        replay=replay_controls(args.teachers, game, rows),
        blueprint=negative,
        forced_obs2_claim_six=positive,
    )
    if args.offpath_control:
        with np.load(args.offpath_control) as archived:
            replay_result['offpath_controls'] = {key: score(archived[key], game, rows)
                                                 for key in archived.files}
    (args.output/'replay.json').write_text(json.dumps(replay_result, indent=2, allow_nan=False) + '\n')
    if not args.weights:
        return

    import negamix_search as native
    import torch
    from ld6_public import LD6Public

    torch.set_num_threads(1)
    adapter = LD6Public()
    game_info = native.game_info('ld6')
    (args.output/'native-evaluation-storage.json').write_text(json.dumps({
        'representation_bytes': game_info['representation_bytes'],
        'best_response_history_array_bytes': game_info['history_array_bytes'],
    }, indent=2) + '\n')
    if tuple(game_info['paths']) != PUBLIC:
        raise ValueError('native public observations differ')
    native_groups = game_info['groups']
    np.testing.assert_array_equal(native_groups, game.groups)
    with (args.output/'search.jsonl').open('w', buffering=1) as log:
        for seed in (0, 42):
            model = FrozenValues(args.weights/f'ld6-{seed}'/'checkpoint.pt.gz', adapter)
            for horizon in args.horizons:
                for budget in args.budgets:
                    profiles = {}
                    for mode in ('gathered', *MODES):
                        row, profile = run_search(native, mode, model, blueprint, rows, game,
                                                  horizon, budget)
                        profiles[mode] = profile
                        row['seed'] = seed
                        row['max_policy_tv_vs_gathered'] = float(.5 * np.max(
                            np.abs(profile - profiles['gathered']).sum(axis=1)))
                        log.write(json.dumps(row, allow_nan=False) + '\n')
                        print(seed, horizon, budget, mode, row['exploitability'], row['worst_tv'], flush=True)


if __name__ == '__main__':
    main()
