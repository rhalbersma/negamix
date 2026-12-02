"""Run Leduc SoG reference ladders. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from cfr_optimizer import SCHEDULES, advance, state_from
from generic_neural_tree import forward, realization
from published_poker_tree import Leduc, average_rows
from published_rebel_leduc import ReBeL
from published_sog_leduc import OPTIMIZERS, StudentOfGames


def evaluate(agent, stages, seeds, simulations, stream, training_seconds):
    chart = agent.chart
    for budget in simulations:
        if budget < 0:
            raise ValueError('search simulations must be nonnegative')
        scores, measures, times = [], [], []
        plans = np.zeros_like(chart.uniform)
        started = perf_counter()
        for seed in range(seeds):
            start = perf_counter()
            p, work = agent.evaluate(budget, seed)
            times.append(perf_counter()-start)
            scores.append(chart.score(p))
            measures.append(vars(work))
            plans += realization(p, forward(p, chart.game.data), chart.game.data)
        values = {k: sum(row[k] for row in measures) for k in measures[0]}
        mixture = average_rows(plans, chart.uniform, chart.game.counts)
        row = dict(**stages, simulations=budget, scores=scores, mean=float(np.mean(scores)),
                   minimum=min(scores), maximum=max(scores), mixture=chart.score(mixture),
                   seed_ids=list(range(seeds)), sd=float(np.std(scores, ddof=1)) if seeds > 1 else 0.,
                   training_seconds=training_seconds, evaluation_seconds=perf_counter()-started,
                   topology_bytes=chart.structure_bytes, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                   caps=agent.caps, work=values, per_seed_work=measures, construction_seconds=times,
                   optimizer=next(k for k, v in OPTIMIZERS.items() if v == agent.optimizer),
                   average_exponent=agent.average_exponent)
        print(json.dumps(row), file=stream, flush=True)
        print(row['mode'], row['checkpoint'], budget, row['mean'], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('tabular', 'neural', 'neural-eval', 'rebel'))
    parser.add_argument('--checkpoints', type=int, nargs='+', default=(0,))
    parser.add_argument('--weights', type=Path, nargs='+')
    parser.add_argument('--simulations', type=int, nargs='+', default=(0, 33, 100, 300, 1000))
    parser.add_argument('--seeds', type=int, default=50)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--teacher-rounds', type=int, default=128, help='0 uses independent continuation LP targets')
    parser.add_argument('--actor-simulations', type=int, default=100)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--optimizer', choices=OPTIMIZERS, default='simultaneous-rm+')
    parser.add_argument('--caps', choices=('iterate', 'profile'), default='iterate')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    chart = Leduc()
    with (args.output/'trace.jsonl').open('x') as stream:
        training_seconds = 0.
        start = 0
        if args.mode == 'rebel':
            for n in args.checkpoints:
                t = perf_counter()
                for variant in ('linear', 'predictive'):
                    for leaf in ('current', 'average'):
                        probe = ReBeL(chart, leaf=leaf, optimizer=variant)
                        p, static, targets, branches, work = probe.evaluate(n)
                        row = dict(mode='rebel', checkpoint=n, leaf=leaf, optimizer=variant,
                                   mixture=chart.score(p), static=chart.score(static),
                                   branch_mean=float(branches.mean()), branch_min=float(branches.min()),
                                   branch_max=float(branches.max()), work=vars(work), elapsed=perf_counter()-t,
                                   root_targets=targets.tolist())
                        print(json.dumps(row), file=stream, flush=True)
                        print(row, flush=True)
            return
        if args.mode == 'neural-eval':
            import torch
            from sog_selfplay_leduc import CVPN
            torch.set_num_threads(1)
            if not args.weights:
                parser.error('neural evaluation requires --weights')
            for weights in args.weights:
                with (gzip.open(weights, 'rb') if weights.suffix == '.gz' else weights.open('rb')) as stream_in:
                    checkpoint = torch.load(stream_in, weights_only=False)
                width = checkpoint['net']['head.weight'].shape[1]
                net = CVPN(len(chart.nodes), width)
                net.load_state_dict(checkpoint['net'])
                agent = StudentOfGames(chart, chart.uniform, model=net.frozen(), caps=args.caps, optimizer=args.optimizer)
                evaluate(agent, dict(mode='neural', checkpoint=checkpoint['checkpoint'],
                                     training=checkpoint['training']), args.seeds, args.simulations,
                         stream, checkpoint.get('training_seconds', 0.))
            return
        if args.mode == 'neural':
            import torch
            from sog_selfplay_leduc import Learner
            torch.set_num_threads(1)
            learner = Learner(chart, args.seed, lr=args.lr, batch=args.batch, steps=args.steps, width=args.width, teacher_rounds=args.teacher_rounds, caps=args.caps, optimizer=args.optimizer)
        else:
            state = state_from(chart.uniform, regret_mass=0.)
        for checkpoint in args.checkpoints:
            t = perf_counter()
            if args.mode == 'neural':
                for _ in range(start, checkpoint):
                    learner.episode(args.actor_simulations)
                agent = StudentOfGames(chart, chart.uniform, model=learner.net.frozen(), caps=args.caps, optimizer=args.optimizer)
                torch.save(dict(net=learner.net.state_dict(), adam=learner.optimizer.state_dict(),
                                rng=learner.rng.bit_generator.state, checkpoint=checkpoint, training_seconds=training_seconds+perf_counter()-t,
                                training=vars(learner.training), search=vars(learner.search), config=vars(args),
                                value_replay=list(learner.values), policy_replay=list(learner.policies)),
                           args.output/f'cvpn-{checkpoint}.pt')
                extra = dict(training=vars(learner.training), selfplay_work=vars(learner.search),
                             actor_simulations=args.actor_simulations, teacher_rounds=args.teacher_rounds)
            else:
                advance(state, chart.game.data, SCHEDULES['cfr+'], start, checkpoint)
                base = average_rows(state[2], chart.uniform, chart.game.counts)
                agent = StudentOfGames(chart, base, caps=args.caps, optimizer=args.optimizer)
                extra = dict(blueprint_score=chart.score(base))
            start = checkpoint
            training_seconds += perf_counter()-t
            evaluate(agent, dict(mode=args.mode, checkpoint=checkpoint, **extra), args.seeds,
                     args.simulations, stream, training_seconds)


if __name__ == '__main__':
    main()
