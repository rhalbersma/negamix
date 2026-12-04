# SPDX-License-Identifier: BSL-1.0
"""Replay the exact teacher stored at a failed neural rung without updating it."""
import argparse
from pathlib import Path

from calibration_neural import run_seed
from calibration_state import CONTEXTS, GAMES, SEEDS, WINDOW, component, load, paired_gate, verified, write


def replay(storage, teacher_root, destination, game, stage, budget):
    failed = load(storage / 'matrix.json')['games'][game][stage]
    if failed['status'] != 'Failed gate':
        raise ValueError('frozen replay requires a measured failed gate')
    key = failed['identity']
    cfg = dict(key['config'], teacher_root=str(teacher_root))
    teacher = verified(teacher_root, cfg['teacher'])
    reports, traces = {}, {}
    for seed in SEEDS:
        label = str(seed)
        source = failed['seeds'][label]
        endpoint = source['artifact']
        parent = verified(storage, endpoint)
        identity = dict(stage=stage + '-frozen', seed=seed, failure=endpoint['sha256'], parent=key)
        contexts = tuple(source.get('context', CONTEXTS))
        folder = destination / label
        reports[label], traces[seed] = run_seed(cfg, stage, seed, folder, destination, teacher,
                                               parent, contexts, key['threshold'], WINDOW,
                                               budget, identity, retreat=True)
        window = folder / 'window.json'
        write(window, traces[seed][-WINDOW:])
        reports[label]['window_artifact'] = component(window, destination)
    write(destination / 'summary.json',
          dict(rung=key, source=failed['seeds'], seeds=reports,
               gate=paired_gate(traces, contexts, key['threshold'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('storage', type=Path)
    parser.add_argument('teacher_root', type=Path)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--game', choices=GAMES, required=True)
    parser.add_argument('--stage', choices=tuple('BCDE'), required=True)
    parser.add_argument('--fits', type=int, default=64)
    args = parser.parse_args()
    if args.fits < WINDOW:
        parser.error('requires a complete certification window')
    replay(args.storage, args.teacher_root, args.destination, args.game, args.stage, args.fits)
