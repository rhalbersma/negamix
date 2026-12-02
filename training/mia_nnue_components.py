# SPDX-License-Identifier: BSL-1.0
"""Offline factorial audit of frozen Mia policy and continuation sources."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mia import PROBABILITIES, START, Turn, best_response_interval, equilibrium, states
from mia_cfr import MODES, advance, initial, readout
from mia_nnue import Encoder, forward_chunks, read_profile
from mia_units import BB_PER_CASH_UNIT, MBB_PER_CASH_UNIT
from mia_value_phase_a import network, scalar_boundaries


def refine(blueprint, continuation_values, rounds):
    """Apply the same local update to each pinned policy/boundary pairing."""
    output = {}
    counts = np.zeros(3, dtype=np.int64)
    for key in states():
        turn = Turn(*key)
        p, d = blueprint[key]
        table = initial(turn.throws, turn.claims)
        table[0][:] = p
        table[1][:] = np.stack((d, 1-d), axis=-1)
        advance(table, turn.challenge(), turn.continuation(continuation_values), PROBABILITIES,
                0, rounds, MODES.index('bh'), 0., counts, np.zeros(2))
        output[key] = readout(table, True)
    return output, counts.tolist()


def dyadic_security_bracket(profile):
    """Exact BRs for dyadic rows, enlarged by a conservative coupling bound."""
    base = 1 << 40
    rounded = {}
    delta = Fraction(0)
    for key, (sender, defend) in profile.items():
        p, d = np.zeros_like(sender), np.zeros_like(defend)
        for pos in np.ndindex(sender.shape[:-1]):
            original = [Fraction(float(x)) for x in sender[pos]]
            total = sum(original)
            weights = [x*base/total for x in original]
            counts = [x.numerator//x.denominator for x in weights]
            order = sorted(range(len(counts)), key=lambda a: weights[a]-counts[a], reverse=True)
            for a in order[:base-sum(counts)]:
                counts[a] += 1
            p[pos] = np.asarray(counts)/base
            delta = max(delta, sum(abs(x-n) for x, n in zip(weights, counts, strict=True))/(2*base))
        for pos in np.ndindex(defend.shape):
            weight = Fraction(float(defend[pos]))*base
            count = round(weight)
            d[pos] = count/base
            delta = max(delta, abs(weight-count)/base)
        rounded[key] = (p, d)
    lo, hi = best_response_interval(rounded, exact=True)
    # Strictly increasing claims give at most 21 turns. Each has at most
    # three throw decisions and one response. Terminal payoff span is 2.
    radius = 2*84*delta
    return lo-radius, hi+radius, radius


def model_from(encoder, checkpoint):
    model = network(encoder, checkpoint.get('width', 64), checkpoint['seed'],
                    checkpoint.get('objective', 'joint'))
    model.load_state_dict(checkpoint['model'])
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--profile', type=Path, help='replace the LP policy arm with a frozen tabular teacher')
    parser.add_argument('--rounds', nargs='+', type=int, default=(0, 1, 16, 128))
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--exact-only', action='store_true')
    group.add_argument('--learned-only', action='store_true')
    parser.add_argument('--value-checkpoints', nargs='+', type=Path,
                        help='one separately fitted value model per policy checkpoint, in matching seed order')
    parser.add_argument('--policy', choices=('both', 'tabular', 'neural'), default='both')
    parser.add_argument('--scalar-boundary', action='store_true')
    parser.add_argument('--dyadic-certificate', action='store_true',
                        help='certify a rounded policy and enlarge its security interval by a TV bound')
    parser.add_argument('--certify-crossing', type=float,
                        help='certify first result below this mBB/hand threshold for each arm')
    parser.add_argument('--certify', nargs='*', type=int, default=(0, 128))
    args = parser.parse_args()
    if min(args.rounds) < 0:
        parser.error('round counts must be nonnegative')
    if args.value_checkpoints and len(args.value_checkpoints) != len(args.checkpoints):
        parser.error('value checkpoints must correspond one-to-one with policy checkpoints')
    torch.set_num_threads(1)
    encoder = Encoder()
    exact_values, exact_policy, _ = equilibrium()
    if args.profile is not None:
        exact_policy = read_profile(args.profile)
    refine(exact_policy, exact_values, 1)
    sources = args.value_checkpoints or args.checkpoints
    for path, value_path in zip(args.checkpoints, sources, strict=True):
        checkpoint = torch.load(path, weights_only=True)
        model = model_from(encoder, checkpoint)
        value_checkpoint = checkpoint if path == value_path else torch.load(value_path, weights_only=True)
        if value_checkpoint['seed'] != checkpoint['seed']:
            raise ValueError(f'value checkpoint seed differs from policy seed: {value_path}')
        value_model = model if path == value_path else model_from(encoder, value_checkpoint)
        started = perf_counter()
        with torch.no_grad():
            # Obtain a self-consistent policy first. The exact initial chance
            # distribution fixes each roller row before its induced posterior.
            prior = encoder.beliefs(exact_policy)
            first = encoder.decode(forward_chunks(encoder, model, prior)['policy'])
            inferred = encoder.beliefs(first)
            out = forward_chunks(encoder, model, inferred)
            neural_policy = encoder.decode(out['policy'])
            blueprint_inference_seconds = perf_counter()-started
            start_boundary = perf_counter()
            if args.scalar_boundary:
                if not hasattr(value_model, 'entry'):
                    raise ValueError(f'no scalar value readout in {value_path}')
                neural_values = scalar_boundaries(encoder, value_model, inferred)
            else:
                entry_out = out if value_model is model else forward_chunks(encoder, value_model, inferred)
                neural_values = {key: float(PROBABILITIES @ entry_out['values'][encoder.roller[key, 0], 0].numpy())
                                 for key in states()}
        boundary_setup_seconds = perf_counter()-start_boundary
        error = [abs(exact_values[key]-neural_values[key]) for key in states()]
        continuations = [] if args.learned_only else [('exact', exact_values)]
        if not args.exact_only:
            continuations.append(('neural', neural_values))
        certified = set()
        for rounds in args.rounds:
            for policy_name, policy in (('tabular', exact_policy), ('neural', neural_policy)):
                if args.policy not in ('both', policy_name):
                    continue
                for value_name, values in continuations:
                    start = perf_counter()
                    profile, guards = refine(policy, values, rounds)
                    seconds = perf_counter()-start
                    rational = rounds in args.certify
                    start = perf_counter()
                    lo, hi = best_response_interval(profile, exact=rational)
                    method = 'rational' if rational else None
                    certificate_upper = MBB_PER_CASH_UNIT*float((hi-lo)/2) if rational else None
                    radius_mbb = None
                    key = (policy_name, value_name)
                    if args.certify_crossing is not None and key not in certified and (
                            MBB_PER_CASH_UNIT*float((hi-lo)/2) < args.certify_crossing):
                        if args.dyadic_certificate and not rational:
                            lo_cert, hi_cert, radius = dyadic_security_bracket(profile)
                            if MBB_PER_CASH_UNIT*(hi_cert-lo_cert)/2 < args.certify_crossing:
                                method = 'dyadic-rational-with-tv-bound'
                                certificate_upper = MBB_PER_CASH_UNIT*float((hi_cert-lo_cert)/2)
                                radius_mbb = MBB_PER_CASH_UNIT*float(radius)
                        if method is None:
                            lo, hi = best_response_interval(profile, exact=True)
                            rational = True
                            method = 'rational'
                            certificate_upper = MBB_PER_CASH_UNIT*float((hi-lo)/2)
                        if certificate_upper < args.certify_crossing:
                            certified.add(key)
                    evaluation_seconds = perf_counter()-start
                    print(json.dumps(dict(seed=checkpoint['seed'], policy=policy_name, continuation=value_name,
                                          rounds=rounds, value_model=value_checkpoint.get('objective', 'joint'),
                                          value_steps=value_checkpoint['step'],
                                          value_weight=value_checkpoint.get('value_weight', 1.),
                                          policy_coefficient=checkpoint.get('policy_coefficient', 1.),
                                          policy_reduction=checkpoint.get('policy_reduction', 'mean'),
                                          scalar_boundary=args.scalar_boundary,
                                          opening_value_prediction_bb=BB_PER_CASH_UNIT*neural_values[START],
                                          mean_entry_value_error_bb=BB_PER_CASH_UNIT*float(np.mean(error)),
                                          max_entry_value_error_bb=BB_PER_CASH_UNIT*max(error),
                                          interval_bb=[BB_PER_CASH_UNIT*float(lo), BB_PER_CASH_UNIT*float(hi)],
                                          exploitability_mbb_per_hand=MBB_PER_CASH_UNIT*float((hi-lo)/2),
                                          update_seconds=seconds, evaluation_seconds=evaluation_seconds,
                                          blueprint_inference_seconds=blueprint_inference_seconds,
                                          boundary_setup_seconds=boundary_setup_seconds if value_name == 'neural' else 0.,
                                          rational=rational, certificate_method=method,
                                          certificate_upper_mbb_per_hand=certificate_upper,
                                          rounding_radius_mbb=radius_mbb, guards=guards)), flush=True)


if __name__ == '__main__':
    main()
