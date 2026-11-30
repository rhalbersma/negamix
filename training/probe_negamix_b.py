"""Measure public posterior KL and single-history latency. BSL-1.0."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from negamix_b import NegamixB, encode_public
from neural_only import Game, chance
from rnad_leduc import full_behavior, policy_for, public_targets, log_policy, regularized_tree
from tabular_leduc import tree_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    game = Game(16)
    public = encode_public(game)
    sample = public.subset([0])
    deck = np.array([chance(b) for b in game.pub])
    tree = tree_arrays(game)
    model = NegamixB()
    rows = []
    for path in args.checkpoints:
        state = torch.load(path, weights_only=False)
        model.load_state_dict(state['model'])
        with torch.inference_mode():
            logits, _, _, log_belief = model(public)
            policy = full_behavior(game, policy_for(logits.numpy().astype(np.float64),
                                                     public.legal[:, None, :].numpy()))
            _, _, continuation, ranges = regularized_tree(policy, policy, log_policy(policy),
                                                            *tree, game.term, deck, 0.)
            _, _, expected, visits = public_targets(game, deck, continuation, ranges)
            kl = (expected * (expected.clamp_min(1e-30).log() - log_belief)).sum(-1)
            t = time.perf_counter()
            for _ in range(4000):
                model(sample)
            latency = (time.perf_counter() - t) / 4000 * 1e6
            rows.append(dict(arm=path.parent.name, step=state['step'],
                             vocabulary=len(public.vocabulary), fp32_forward_microseconds=latency,
                             peak_active_features=int((public.offsets[1:] - public.offsets[:-1]).max()),
                             visit_weighted_belief_kl_nats=float(visits @ kl),
                             uniform_history_kl_nats=float(kl.mean())))
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
