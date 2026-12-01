"""Audit operation-level equality of both exhaustive policy-feedback backends. BSL-1.0."""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from closed_loop_cfr import ClosedLoop, Experiment
from closed_loop_graph import write_public_chart
from four_quadrant_cfr import GAMES
from generic_neural_tree import best_responses, policy


def digest(value):
    if torch.is_tensor(value):
        value = value.detach().numpy()
    array = np.ascontiguousarray(value)
    return sha256(repr((array.shape, array.dtype)).encode() + array.tobytes()).hexdigest()


def audit(cfg, chart, fits=1, warm=None):
    records = []
    observed = 0

    def record(label, *arrays):
        records.append((label, tuple(map(digest, arrays))))

    def compare(label, *arrays):
        nonlocal observed
        want, hashes = records[observed]
        actual = tuple(map(digest, arrays))
        if want != label or hashes != actual:
            names = ('root CFV', 'pooled CFVs', 'own weighted policy', 'current strategy',
                     'regrets', 'realization average', 'innovations')
            different = [i for i, (x, y) in enumerate(zip(hashes, actual)) if x != y]
            detail = [names[i] for i in different] if label.endswith('.strategy') else different
            raise AssertionError((cfg.game, cfg.seed, observed, want, label, detail))
        observed += 1

    left = ClosedLoop(cfg, observe=record)
    write_public_chart(left.game, chart)
    right = ClosedLoop(replace(cfg, topology='procedural'), chart, observe=compare)
    for name in ('indices', 'offsets', 'legal', 'valid_deals'):
        assert torch.equal(getattr(left.game.features, name), getattr(right.game.features, name)), name
    if warm:
        left.restore(warm)
        right.restore(warm, switch_topology=True)
    start = left.rounds
    for run in (left, right):
        run.observe('initial', *run.state, *run.current_net.parameters(), *run.average_net.parameters())
    difference = 0.
    for _ in range(fits):
        observed = 0
        records.clear()
        left.update()
        right.update()
        assert observed == len(records)
        for name, a, b in (
            ('state', left.state, right.state),
            ('current', (left.read(left.current_net),), (right.read(right.current_net),)),
            ('deployment', (left.read(left.average_net),), (right.read(right.average_net),)),
            ('realization policy', (policy(left.state[2], left.backend.counts),),
             (policy(right.state[2], right.backend.counts),)),
        ):
            for x, y in zip(a, b, strict=True):
                if digest(x) != digest(y):
                    raise AssertionError((cfg.game, cfg.seed, left.rounds, name))
        for p in (left.read(left.current_net), left.read(left.average_net)):
            exact = best_responses(p, left.game.tree)
            matched = right.backend.best_responses(p)
            np.testing.assert_array_equal(exact, matched)
            native = p if right.backend.inverse is None else p[right.backend.inverse]
            independent = right.backend.graph.best_responses(native)
            difference = max(difference, float(np.max(np.abs(exact - independent))))
            np.testing.assert_allclose(exact, independent, rtol=0., atol=1e-14)
    return dict(game=cfg.game, mode=cfg.mode, seed=cfg.seed, start=start, end=left.rounds,
                adam_steps_per_fit=cfg.steps*2, checked_seat_updates=2*cfg.batch*fits,
                observed_events=observed*fits, original_best_response_max_abs_error=difference)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = []
    with TemporaryDirectory() as work:
        for game in GAMES:
            for seed in (0, 42):
                cfg = Experiment(game, seed, 'sparse', 128)
                rows.append(audit(cfg, Path(work) / f'{game}.npz', fits=2))
                print(rows[-1], flush=True)
        for seed in (0, 42):
            cfg = Experiment('leduc', seed, 'sparse', 128)
            warm = args.archive / f'leduc-sparse-{seed}' / 'checkpoint.pt.gz'
            rows.append(audit(cfg, Path(work) / 'leduc.npz', fits=2, warm=warm))
            print(rows[-1], flush=True)
        for seed in (0, 42):
            cfg = Experiment('leduc', seed, 'joint', 128)
            rows.append(audit(cfg, Path(work) / 'leduc.npz', fits=2))
            print(rows[-1], flush=True)
    args.output.write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
