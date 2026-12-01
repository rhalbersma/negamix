"""Run a staged set of neural self-play configurations in a process pool.

SPDX-License-Identifier: BSL-1.0.

usage: python run_selfplay.py --stage <name> --output <dir> [--workers 4]

Each stage is a list of (tag, Config overrides). Every run writes its own
JSONL trajectory and checkpoints, so a stage can be resumed by rerunning it
with --skip-existing.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path

from selfplay_train import Config, train

GAMES = ('pennies', 'rps', 'perturbed', 'kuhn', 'kuhn13', 'leduc')
SEEDS = (0, 42)


def stage(name):
    runs = []
    if name == 'pilot-lr':
        # Inexpensive calibration of the Adam learning rate at fixed effort, W64.
        for g in ('kuhn', 'leduc'):
            for lr in (3e-4, 1e-3, 3e-3, 1e-2):
                for k in (16, 64):
                    runs.append((f'{g}-lr{lr:g}-k{k}', dict(game=g, lr=lr, steps=k, horizon=512, time_limit=600)))
    elif name == 'pilot-optimizer':
        for g in ('kuhn', 'leduc'):
            runs.append((f'{g}-lbfgs16', dict(game=g, optimizer='lbfgs', steps=16, horizon=512, time_limit=900)))
            runs.append((f'{g}-adamw-k64', dict(game=g, optimizer='adamw', steps=64, lr=1e-3, horizon=512, time_limit=600)))
    elif name == 'init':
        # Matched initialisation experiment: only the accumulator initialisation differs.
        for g in ('kuhn', 'leduc'):
            for init in ('uniform', 'codex'):
                for k in (16, 64):
                    for lr in (3e-4, 1e-3, 3e-3):
                        for s in SEEDS:
                            runs.append((f'{g}-{init}-k{k}-lr{lr:g}-s{s}',
                                         dict(game=g, init=init, steps=k, lr=lr, seed=s, horizon=1024,
                                              time_limit=1500)))
    elif name == 'leak':
        # Saturation collapse (accumulator clip0 0.32 -> 0.99 in Leduc): backward-only leaky clip.
        for g in ('kuhn', 'leduc'):
            for leak in (.01, .1):
                for s in SEEDS:
                    runs.append((f'{g}-leak{leak:g}-k64-lr0.001-s{s}',
                                 dict(game=g, leak=leak, steps=64, lr=1e-3, seed=s, horizon=1024, time_limit=1500)))
    elif name == 'batch':
        # K strategic updates per neural fit at fixed neural settings (G=64 Adam steps, lr 1e-3, W64),
        # with the global and square-root (Codex PR #55) memory coordinates.
        for codec in ('global', 'root'):
            for g in ('leduc', 'kuhn'):
                for k in (1, 17, 4, 64):
                    for s in SEEDS:
                        runs.append((f'{g}-{codec}-K{k}-G64-lr0.001-s{s}',
                                     dict(game=g, codec=codec, batch=k, steps=64, lr=1e-3, seed=s, horizon=4096,
                                          time_limit=900)))
    elif name == 'effort':
        # At K=17 (the working batching): Adam steps per fit G, then annealing alpha, then width.
        for g in ('leduc',):
            for codec in ('global', 'root'):
                for steps in (16, 256):
                    runs.append((f'{g}-{codec}-K17-G{steps}-lr0.001-s0',
                                 dict(game=g, codec=codec, batch=17, steps=steps, lr=1e-3, horizon=8192, time_limit=1200)))
                for alpha in (.5, 1.):
                    runs.append((f'{g}-{codec}-K17-G64-lr0.001-a{alpha:g}-s0',
                                 dict(game=g, codec=codec, batch=17, steps=64, lr=1e-3, alpha=alpha, horizon=8192,
                                      time_limit=1200)))
                for width in (128, 256):
                    runs.append((f'{g}-{codec}-K17-G64-lr0.001-W{width}-s0',
                                 dict(game=g, codec=codec, batch=17, steps=64, lr=1e-3, width=width, horizon=8192,
                                      time_limit=1200)))
    elif name == 'anchored':
        # Annealing only below E0 = 10 mBB (the brief's calibrated eta0), root codec, K=17.
        for steps in (64, 256):
            for alpha in (.5, 1.):
                runs.append((f'leduc-root-K17-G{steps}-lr0.001-a{alpha:g}-E0.01-s0',
                             dict(game='leduc', codec='root', batch=17, steps=steps, lr=1e-3, alpha=alpha, anchor=1e-2,
                                  horizon=8192, time_limit=1200)))
    elif name == 'ladder':
        # MP -> RPS -> RPS* -> KP-3 -> KP-13 -> LP, W64/128/256, two seeds; root codec, K=17, G=64.
        # The random policy-head bias (init_bias) perturbs the start away from the uniform equilibria.
        for g in GAMES:
            for width in (64, 128, 256):
                for s in SEEDS:
                    runs.append((f'{g}-W{width}-s{s}', dict(game=g, codec='root', batch=17, steps=64, lr=1e-3, width=width,
                                                             seed=s, horizon=8192, time_limit=900)))
    elif name == 'belief':
        # Belief generalisation: variants and structure, W64, root codec, K=17, G=64.
        # Dbayes/Dbayesaug: zero-initialised residual (exact Bayes from the start); the earlier
        # random-residual runs are archived as Dbayes-random* for comparison.
        arms = dict(D={}, Dbayes=dict(bayes=True), Daug=dict(augment=2), Dbayesaug=dict(bayes=True, augment=2),
                    Caug=dict(variant='C', augment=2))
        for g in ('kuhn', 'kuhn13', 'leduc'):
            for arm, extra in arms.items():
                runs.append((f'{g}-{arm}-s0', dict(dict(game=g, codec='root', batch=17, steps=64, lr=1e-3, seed=0,
                                                        horizon=2048, time_limit=900), **extra)))
    elif name == 'tabular':
        for g in GAMES:
            for s in SEEDS:
                runs.append((f'{g}-tabular-s{s}', dict(game=g, mode='tabular', seed=s, horizon=65536, time_limit=600)))
    else:
        raise ValueError(name)
    return runs


def job(args):
    tag, overrides, output = args
    cfg = Config(**overrides)
    learner = train(cfg, output, tag)
    s = learner.stats
    return tag, dict(iterations=learner.t, steps=s['steps'], seconds=s['train_seconds'], crossed=s['crossed'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--only', nargs='*')
    args = parser.parse_args()
    out = args.output/args.stage
    out.mkdir(parents=True, exist_ok=True)
    todo = [(t, o, out) for t, o in stage(args.stage)
            if (not args.skip_existing or not (out/'checkpoints'/f'{t}-final.pt.gz').exists())
            and (not args.only or any(x in t for x in args.only))]
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(job, a) for a in todo]
        for f in as_completed(futures):
            tag, res = f.result()
            print(tag, json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
