"""Offline DeepNash probability-projection and latency probes. BSL-1.0."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from ataraxos_leduc import MoveNet
from neural_only import Game
from rnad_leduc import InformationNet, full_behavior, infosets, policy_for


def project(probabilities, threshold, quanta):
    kept = np.where(probabilities >= threshold, probabilities, 0)
    masses = kept.sum(-1, keepdims=True)
    kept = np.divide(kept, masses, out=probabilities.copy(), where=masses > 0)
    if quanta is None:
        return kept
    order = np.argsort(-kept, axis=-1, kind='stable')
    sorted_values = np.take_along_axis(kept, order, axis=-1)
    units = np.ceil(sorted_values * quanta).astype(int)
    preceding = np.cumsum(units, axis=-1) - units
    units = np.minimum(units, np.maximum(0, quanta - preceding))
    result = np.zeros_like(kept)
    np.put_along_axis(result, order, units / quanta, axis=-1)
    return result


def probe(saved, game, features, legal):
    cfg = saved['config']
    if cfg.get('mode') == 'tabular':
        return policy_for(saved['logits'], legal), None
    ppo = 'ema' in saved
    model = (MoveNet if ppo else InformationNet)(features.shape[-1])
    model.load_state_dict(saved['model'])
    with torch.inference_mode():
        rows = policy_for(model(features)[0].numpy().astype(np.float64), legal)
        start = time.perf_counter()
        for _ in range(4000):
            model(features[0, 0])
        latency = 1e6 * (time.perf_counter() - start) / 4000
    return rows, latency


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nash', type=Path, required=True)
    parser.add_argument('archives', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    game = Game(16)
    features, legal = infosets(game)
    with np.load(args.nash) as ref:
        nash = ref['x'], ref['y']
    rows = []
    for directory in args.archives:
        saved = torch.load(directory / 'resume.pt', weights_only=False)
        probabilities, latency = probe(saved, game, features, legal)
        entry = dict(run=directory.name, checkpoint=saved['step'], forward_microseconds=latency)
        for label, candidate in [('unprojected', probabilities),
                                  ('threshold_3pct', project(probabilities, .03, None)),
                                  ('threshold_3pct_quantum32', project(probabilities, .03, 32))]:
            result, _, _ = game.metrics(full_behavior(game, candidate), nash, [])
            entry[label] = {k: result[k] for k in ('ivey', 'nash_loss')}
        rows.append(entry)
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
