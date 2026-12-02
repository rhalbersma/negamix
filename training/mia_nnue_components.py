# SPDX-License-Identifier: BSL-1.0
"""Offline factorial audit of frozen Mia policy and continuation sources."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mia import PROBABILITIES, START, Turn, best_response_interval, equilibrium, states
from mia_cfr import MODES, advance, initial, readout
from mia_nnue import ACTIONS, TYPES, Encoder, forward_chunks
from negamix_nnue import NegamixNNUE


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    encoder = Encoder()
    exact_values, exact_policy, _ = equilibrium()
    refine(exact_policy, exact_values, 1)
    for path in args.checkpoints:
        checkpoint = torch.load(path, weights_only=True)
        model = NegamixNNUE(encoder.num_features, TYPES, ACTIONS, joint_input=False,
                            independent_chance=True).double()
        model.load_state_dict(checkpoint['model'])
        with torch.no_grad():
            # Obtain a self-consistent policy first. The exact initial chance
            # distribution fixes each roller row before its induced posterior.
            prior = encoder.beliefs(exact_policy)
            first = encoder.decode(forward_chunks(encoder, model, prior)['policy'])
            out = forward_chunks(encoder, model, encoder.beliefs(first))
            neural_policy = encoder.decode(out['policy'])
            neural_values = {key: float(PROBABILITIES @ out['values'][encoder.roller[key, 0], 0].numpy())
                             for key in states()}
        error = [abs(exact_values[key]-neural_values[key]) for key in states()]
        for rounds in (0, 1, 16, 128):
            for policy_name, policy in (('tabular', exact_policy), ('neural', neural_policy)):
                for value_name, values in (('exact', exact_values), ('neural', neural_values)):
                    start = perf_counter()
                    profile, guards = refine(policy, values, rounds)
                    seconds = perf_counter()-start
                    lo, hi = best_response_interval(profile, exact=rounds in (0, 128))
                    print(json.dumps(dict(seed=checkpoint['seed'], policy=policy_name, continuation=value_name,
                                          rounds=rounds, opening_value_prediction=neural_values[START],
                                          mean_entry_value_error=float(np.mean(error)),
                                          max_entry_value_error=max(error),
                                          exact_interval=[float(lo), float(hi)], exploitability=float((hi-lo)/2),
                                          update_seconds=seconds, guards=guards)), flush=True)


if __name__ == '__main__':
    main()
