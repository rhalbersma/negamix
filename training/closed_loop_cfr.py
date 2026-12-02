"""Policy-only closed-loop CFR with exact strategic scaffolding. BSL-1.0."""

from argparse import ArgumentParser
import copy
from dataclasses import asdict, dataclass
import gzip
import json
from math import cos, pi
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_net import policy_targets, public_policy
from cfr_optimizer import state_from
from closed_loop_graph import MaterializedBackend, ProceduralBackend
from four_quadrant_cfr import EXACT_GAMES
from generic_neural_tree import policy
from gradient_selfplay import Config, make_net

# 'cpp-*': the compiled backend in cpp/ (stored or regenerated topology), bitwise equal to the Python ones.
TOPOLOGIES = ('materialized', 'procedural', 'cpp-materialized', 'cpp-procedural')


@dataclass(frozen=True)
class Experiment:
    game: str
    seed: int
    mode: str
    steps: int
    batch: int = 17
    topology: str = 'materialized'
    adam: str = 'fresh'          # 'fresh': new Adam moments per fit (PR #61/#62 recipe); 'persistent': moments
                                 # survive across fits (and are checkpointed), avoiding Adam's scale-free restart kick


def distance(first, second):
    tv = .5 * np.abs(first - second).sum(axis=1)
    return float(tv.mean()), float(tv.max())


class ClosedLoop:
    def __init__(self, cfg, chart=None, *, observe=None):
        self.started = perf_counter()
        self.cfg = cfg
        self.observe = observe
        if cfg.topology.startswith('cpp-'):     # compiled backend (cpp/), same arrays and arithmetic order
            from cpp_backend import CppBackend
            self.backend = CppBackend(cfg.game, chart, cfg.topology)
        else:
            self.backend = (MaterializedBackend(cfg.game) if cfg.topology == 'materialized'
                            else ProceduralBackend(cfg.game, chart))
        self.game = game = self.backend.game
        self.rows = game.row_obs, game.row_rank
        self.legal = torch.from_numpy(game.legal[game.row_obs])
        self.current_net = make_net(game, Config(game=cfg.game, seed=cfg.seed, variant='public'), memory=False)
        self.state = state_from(self.read(self.current_net), regret_mass=0.)
        self.average_net = copy.deepcopy(self.current_net) if cfg.mode != 'teacher' else None
        self.rounds = 0
        self.adam_steps = 0
        self.neural_batches = 1
        self.evaluation_passes = 0
        self.training_passes = 0
        self.training_seconds = self.evaluation_seconds = 0.
        self.previous_edges = 0
        self.elapsed = 0.
        self.fit_seconds = 0.
        self.optimizers = {}
        if cfg.mode == 'teacher':
            self.current_net = None
        else:
            self.token_mask = torch.zeros_like(self.current_net.transform.weight[:, :1])
            self.token_mask[torch.from_numpy(game.tokens.ravel())] = 1.

    @torch.no_grad()
    def read(self, net):
        return public_policy(self.game, net(self.game.features))

    def fit(self, net, target, label):
        start = perf_counter()
        scores = torch.from_numpy(policy_targets(self.game, target)[self.rows])
        if self.observe is not None:
            self.observe(f'{label}.target', target, scores)
        steps = self.cfg.steps
        joint = steps if self.cfg.mode == 'joint' else steps // 2
        lr = 1e-3 * (1. + self.rounds / 16.) ** -.5
        persistent = self.cfg.adam == 'persistent'
        if persistent and label not in self.optimizers:
            self.optimizers[label] = dict(full=torch.optim.Adam(net.parameters(), lr=lr),
                                          sparse=torch.optim.Adam([net.transform.weight], lr=.3*lr))
        adam = self.optimizers[label]['full'] if persistent else torch.optim.Adam(net.parameters(), lr=lr)
        for k in range(steps):
            if k == joint:
                net.requires_grad_(False)
                net.transform.weight.requires_grad_(True)
                adam = (self.optimizers[label]['sparse'] if persistent
                        else torch.optim.Adam([net.transform.weight], lr=.3*lr))
            if k < joint:
                scale, phase = lr, k / max(1, joint - 1)
            else:
                scale, phase = .3*lr, (k - joint) / max(1, steps - joint - 1)
            adam.param_groups[0]['lr'] = scale * .5 * (1 + cos(pi*phase))
            adam.zero_grad(set_to_none=True)
            out = net(self.game.features)
            error = (out.policy[self.rows] - scores)[self.legal]
            error.square().mean().backward()
            if self.observe is not None:
                gradients = tuple(p.grad for p in net.parameters() if p.requires_grad)
                self.observe(f'{label}.gradient', error, *gradients)
            if k >= joint:
                net.transform.weight.grad.mul_(self.token_mask)
            adam.step()
            if self.observe is not None:
                moments = tuple(value for state in adam.state.values() for value in state.values())
                self.observe(f'{label}.adam', *moments, *net.parameters())
        net.requires_grad_(True)
        self.fit_seconds += perf_counter() - start
        self.adam_steps += steps
        self.neural_batches += steps

    def update(self):
        if self.average_net is not None:
            # Replace only the behavior used at the next exact batch boundary.
            self.state[0][:] = self.read(self.current_net)
            self.neural_batches += 1
        end = self.rounds + self.cfg.batch
        start = perf_counter()
        observe = self.observe
        def strategy(round_, seat, root, q, weighted, state):
            observe(f'{round_}/{seat}.strategy', root, q, weighted, *state)
        self.backend.advance(self.state, self.rounds, end, None if observe is None else strategy)
        self.training_seconds += perf_counter() - start
        self.training_passes += self.backend.passes_per_round*self.cfg.batch
        self.rounds = end
        if self.average_net is not None:
            self.fit(self.current_net, self.state[0], 'current')
            self.fit(self.average_net, policy(self.state[2], self.game.game.counts), 'deployed')

    def metrics(self):
        start = perf_counter()
        game = self.game
        proposal = self.state[0]
        exact_average = policy(self.state[2], game.game.counts)
        if self.average_net is None:
            current, deployed = proposal, exact_average
            scores = [self.backend.exploit(p) for p in (current, deployed)]
            scores += scores
            self.evaluation_passes += 2*self.backend.passes_per_exploit
        else:
            current, deployed = self.read(self.current_net), self.read(self.average_net)
            self.neural_batches += 2
            scores = [self.backend.exploit(p) for p in (current, deployed, proposal, exact_average)]
            self.evaluation_passes += 4*self.backend.passes_per_exploit
        self.evaluation_seconds += perf_counter() - start
        current_mean, current_max = distance(current, proposal)
        average_mean, average_max = distance(deployed, exact_average)
        nets = () if self.average_net is None else (self.current_net, self.average_net)
        return dict(rounds=self.rounds, current=scores[0], deployed=scores[1],
                    exact_proposal=scores[2], exact_average=scores[3],
                    current_mean_tv=current_mean, current_max_tv=current_max,
                    average_mean_tv=average_mean, average_max_tv=average_max,
                    adam_steps=self.adam_steps, neural_batches=self.neural_batches,
                    training_history_passes=self.training_passes, evaluation_history_passes=self.evaluation_passes,
                    generated_edges=self.previous_edges + self.backend.generated_edges,
                    discovery_edges=self.backend.discovery_edges, topology_array_bytes=self.backend.topology_array_bytes,
                    network_bytes=sum(p.numel()*p.element_size() for net in nets for p in net.parameters()),
                    strategic_bytes=sum(x.nbytes for x in self.state),
                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    fit_seconds=self.fit_seconds, training_seconds=self.training_seconds,
                    evaluation_seconds=self.evaluation_seconds, seconds=self.elapsed + perf_counter() - self.started)

    def save(self, path, row):
        temp = path.with_suffix('.tmp')
        with gzip.open(temp, 'wb', compresslevel=3) as stream:
            torch.save(dict(cfg=asdict(self.cfg), state=self.state,
                            current=None if self.current_net is None else self.current_net.state_dict(),
                            deployed=None if self.average_net is None else self.average_net.state_dict(),
                            optimizers={label: {k: o.state_dict() for k, o in pair.items()}
                                        for label, pair in self.optimizers.items()},
                            progress=row), stream)
        temp.replace(path)

    def restore(self, path, *, more_steps=False, switch_topology=False):
        with gzip.open(path, 'rb') as stream:
            data = torch.load(stream, weights_only=False)
        saved = Experiment(**data['cfg'])
        if saved != self.cfg:
            allowed = (more_steps and self.cfg.steps > saved.steps
                       and dict(asdict(saved), steps=self.cfg.steps) == asdict(self.cfg))
            switch = (switch_topology and saved.topology != self.cfg.topology
                      and {saved.topology, self.cfg.topology} <= set(TOPOLOGIES)
                      and dict(asdict(saved), topology=self.cfg.topology) == asdict(self.cfg))
            if not (allowed or switch):
                raise ValueError('resume configuration differs')
        self.state = data['state']
        if self.average_net is not None:
            self.current_net.load_state_dict(data['current'])
            self.average_net.load_state_dict(data['deployed'])
        if self.cfg.adam == 'persistent':
            nets = dict(current=self.current_net, deployed=self.average_net)
            for label, pair in data.get('optimizers', {}).items():
                net = nets[label]
                self.optimizers[label] = dict(full=torch.optim.Adam(net.parameters()),
                                              sparse=torch.optim.Adam([net.transform.weight]))
                for k, o in self.optimizers[label].items():
                    o.load_state_dict(pair[k])
        progress = data['progress']
        for field in ('rounds', 'adam_steps', 'neural_batches', 'evaluation_passes', 'fit_seconds'):
            setattr(self, field, progress.get('evaluation_history_passes' if field == 'evaluation_passes' else field, 0))
        self.elapsed = progress['seconds']
        self.training_passes = progress['training_history_passes']
        self.training_seconds = progress.get('training_seconds', 0.)
        self.evaluation_seconds = progress.get('evaluation_seconds', 0.)
        self.previous_edges = progress.get('generated_edges', 0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=EXACT_GAMES, required=True)
    parser.add_argument('--seed', choices=(0, 42), type=int, required=True)
    parser.add_argument('--mode', choices=('teacher', 'joint', 'sparse'), required=True)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--fits', type=int, default=256)
    parser.add_argument('--snapshot-every', type=int, default=16)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--more-steps', action='store_true')
    parser.add_argument('--topology', choices=TOPOLOGIES, default='materialized')
    parser.add_argument('--chart', type=Path)
    parser.add_argument('--switch-topology', action='store_true')
    parser.add_argument('--adam', choices=('fresh', 'persistent'), default='fresh')
    parser.add_argument('--keep-at', type=int, nargs='*', default=(),
                        help='also keep a copy of the boundary checkpoint after these fits')
    args = parser.parse_args()
    if args.steps < 2 or args.steps % 2 or args.fits < 1 or args.snapshot_every < 1:
        parser.error('steps must be positive and even, and fits and snapshots must be positive')
    if args.topology == 'procedural' and args.chart is None:
        parser.error('procedural topology requires an exported public chart')
    if (args.more_steps or args.switch_topology) and not args.resume:
        parser.error('changing fit effort or topology requires --resume')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    run = ClosedLoop(Experiment(args.game, args.seed, args.mode, args.steps, topology=args.topology, adam=args.adam),
                     args.chart)
    checkpoint = args.output / 'checkpoint.pt.gz'
    log = args.output / 'trace.jsonl'
    if args.resume:
        run.restore(checkpoint, more_steps=args.more_steps, switch_topology=args.switch_topology)
        entries = [line for line in log.read_text().splitlines() if json.loads(line)['rounds'] <= run.rounds]
        log.write_text('\n'.join(entries) + '\n')
    elif log.exists():
        raise FileExistsError(log)
    with log.open('a', buffering=1) as stream:
        if not args.resume:
            print(json.dumps(run.metrics()), file=stream)
        for fit in range(run.rounds // run.cfg.batch + 1, args.fits + 1):
            run.update()
            row = run.metrics()
            print(json.dumps(row), file=stream)
            if fit % args.snapshot_every == 0 or fit == args.fits:
                run.save(checkpoint, row)
            if fit in args.keep_at:
                run.save(args.output / f'checkpoint-{fit}.pt.gz', row)


if __name__ == '__main__':
    main()
