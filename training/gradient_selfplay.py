"""Random-start predictive DCFR+ with recurrent neural memory. BSL-1.0."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import gzip
import json
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from belief_bootstrap_net import BootstrapNNUE, policy_targets, rollout
from cfr_optimizer import step
from generic_neural_tree import forward, policy, realization
from strategic_memory import Codec, Encoding, RULE, State, decode, encode, initialize_chart


GAMES = (*GAMES_ORDER[:-1], 'kuhn13', GAMES_ORDER[-1])
CODEC = Codec('root', 'root')
WEIGHTS = dict(policy=1., regret=.25, average=.75, value=.5, cfv=1., belief=.05)


@dataclass(frozen=True)
class Config:
    game: str = 'pennies'
    seed: int = 0
    batch: int = 1
    mode: str = 'adam'
    variant: str = 'independent'
    steps: int = 16
    lr: float = 1e-3
    anneal: float = 0.
    cosine_fit: bool = False
    average_both_contexts: bool = False
    ablation: str = 'none'
    observer: bool = True


def make_net(game, cfg):
    variant = 'E' if cfg.variant == 'independent' else 'D'
    torch.manual_seed(cfg.seed)
    net = BootstrapNNUE(len(game.features.vocabulary), game.width, variant, memory=True,
                        channels=game.channels).double()
    with torch.no_grad():
        for param in net.parameters():
            param.normal_(0., .025)
        for bias in (net.transform_bias, net.dense1.bias, net.dense2.bias,
                     net.regret.bias, net.average.bias):
            bias.add_(.08)
        net.policy.bias.add_(.25)
    return net


def relative_error(actual, reference, denominator=None):
    if denominator is None:
        denominator = reference
    return float(np.linalg.norm(actual - reference) / max(np.linalg.norm(denominator), 1e-30))


def advance(game, state, rounds, observer):
    p, regret, avg = (x.copy() for x in (state.p, state.regret, state.average))
    innovation = np.zeros_like(p)
    mass = state.mass
    for t in range(state.clock + 1, state.clock + rounds + 1):
        discount = ((t - 1.) / t) ** RULE.gamma
        if observer is not None:
            # Alternating seats change only opponent reach before seat 1 averages.
            # Realization weighting uses own reach, so the pre-step profile suffices.
            observer *= discount
            observer += realization(p, forward(p, game.tree), game.tree)
        step(p, regret, avg, innovation, game.tree, RULE.kind, RULE.alpha, RULE.beta,
             RULE.gamma, RULE.damping, t, t)
        mass = discount * mass + 1.
    return State(p, regret, avg, state.clock + rounds, mass)


class Target:
    def __init__(self, game, state, memory, auxiliary, average_both_contexts):
        self.game = game
        self.rows = game.row_obs, game.row_rank
        self.legal = game.legal[game.row_obs]
        self.mask = torch.from_numpy(self.legal)
        self.ranges = torch.from_numpy(game.feature_ranges(game.inputs(state.p)))
        self.targets = {
            'policy': torch.from_numpy(policy_targets(game, state.p)[self.rows]),
            'regret': torch.from_numpy(memory.regret),
            'average': torch.from_numpy(memory.average),
        }
        self.average_ranges = None
        if average_both_contexts:
            avg = policy(state.average, game.game.counts)
            self.average_ranges = torch.from_numpy(game.feature_ranges(game.inputs(avg)))
        self.aux = game.targets(state.p) if auxiliary else None
        if self.aux is not None:
            self.value = torch.from_numpy(self.aux.value)
            self.cfv = torch.from_numpy(self.aux.cfv)
            self.cfv_mask = torch.from_numpy(self.aux.cfv_mask)
            self.belief = torch.from_numpy(self.aux.joint)
            self.log_belief = self.belief.clamp_min(1e-300).log()

    def losses(self, net):
        bags = net.accumulators(self.game.features)
        output = net(self.game.features, self.ranges, bags=bags)
        components = {
            head: (getattr(output, head)[self.rows] - target)[self.mask].square().mean()
            for head, target in self.targets.items()
        }
        if self.average_ranges is not None:
            avg_output = net(self.game.features, self.average_ranges, bags=bags)
            avg_error = (avg_output.average[self.rows] - self.targets['average'])[self.mask]
            components['average'] = .5 * (components['average'] + avg_error.square().mean())
        if self.aux is not None:
            log_belief = output.log_belief.masked_fill(~self.game.features.valid_deals, 0.)
            components.update(value=(output.value - self.value).square().mean(),
                              cfv=(output.cfv - self.cfv)[self.cfv_mask].square().mean(),
                              belief=(self.belief * (self.log_belief - log_belief)).sum(1).mean())
        return components


class Run:
    def __init__(self, cfg):
        self.start = perf_counter()
        self.cfg = cfg
        self.game = game = Benchmark(cfg.game)
        self.net = make_net(game, cfg)
        self.adam = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.clock = self.mass = self.fit_seconds = 0
        self.fit_steps = 0
        self.regret_scale = .1
        self.observer = np.zeros_like(rollout(game, self.net)[0]) if cfg.observer else None
        self.control = None
        self.oracle_memory = None
        self.seconds = 0.
        if cfg.mode == 'tabular':
            self.control = self.read()
        self.error = {}

    @torch.no_grad()
    def read(self):
        if self.cfg.mode == 'tabular' and self.control is not None:
            return self.control
        p, _, inputs, _ = rollout(self.game, self.net)
        out = self.net(self.game.features, torch.from_numpy(inputs))
        rows = self.game.row_obs, self.game.row_rank
        memory = Encoding(out.regret.numpy()[rows], out.average.numpy()[rows], None,
                          self.regret_scale, self.mass)
        result = decode(self.game, p, memory, CODEC, self.clock)
        if self.oracle_memory is not None:
            key, value = self.oracle_memory
            setattr(result, key, value)
        return result

    def update(self):
        cfg, game = self.cfg, self.game
        before = self.read()
        state = advance(game, before, cfg.batch, self.observer)
        self.clock = state.clock
        self.mass = state.mass
        if cfg.mode == 'tabular':
            self.control = state
            return
        memory = encode(game, state, CODEC)
        self.regret_scale = memory.global_regret
        started = perf_counter()
        if cfg.mode == 'analytic':
            initialize_chart(game, self.net, state, CODEC)
            self.error = {}
        else:
            target = Target(game, state, memory, cfg.ablation != 'no-auxiliary',
                            cfg.average_both_contexts)
            lr = cfg.lr * (1. + before.clock / 16.) ** -cfg.anneal
            for inner in range(cfg.steps):
                if cfg.cosine_fit:
                    fraction = inner / max(1, cfg.steps - 1)
                    self.adam.param_groups[0]['lr'] = lr * (.01 + .495 * (1. + cos(pi * fraction)))
                else:
                    self.adam.param_groups[0]['lr'] = lr
                self.adam.zero_grad(set_to_none=True)
                losses = target.losses(self.net)
                sum(WEIGHTS[key] * loss for key, loss in losses.items()).backward()
                self.adam.step()
            self.fit_steps += cfg.steps
            with torch.no_grad():
                self.error = {key + '_loss': float(loss) for key, loss in target.losses(self.net).items()}
                self.error.update(self.saturation(target.ranges))
        self.fit_seconds += perf_counter() - started
        self.oracle_memory = None
        result = self.read()
        self.error.update(
            regret_relative=relative_error(result.regret, state.regret),
            regret_vs_update=relative_error(result.regret, state.regret, state.regret - before.regret),
            realization_average_relative=relative_error(result.average, state.average),
            realization_average_vs_update=relative_error(result.average, state.average, state.average - before.average),
            pre_projection_current=game.exploit(state.p),
            pre_projection_average=game.exploit(policy(state.average, game.game.counts)),
        )
        if cfg.ablation in ('exact-regret', 'exact-average'):
            # Diagnostic only. Raw errors above always describe the unmodified readout.
            key = 'regret' if cfg.ablation == 'exact-regret' else 'average'
            self.oracle_memory = key, getattr(state, key)

    def saturation(self, ranges):
        clipped = []
        handles = [layer.register_forward_hook(lambda _, __, raw: clipped.append(raw))
                   for layer in (self.net.dense1, self.net.dense2)]
        try:
            bags = self.net.accumulators(self.game.features)
            self.net(self.game.features, ranges, bags=bags)
        finally:
            for handle in handles:
                handle.remove()
        return {key: float(((value <= 0.) | (value >= 1.)).double().mean())
                for key, value in zip(('accumulator_saturation', 'hidden1_saturation', 'hidden2_saturation'),
                                      (bags, *clipped))}

    @torch.no_grad()
    def metrics(self):
        game = self.game
        readout = self.read()
        current = readout.p
        fitted_avg = policy(readout.average, game.game.counts)
        avg = fitted_avg
        if self.cfg.mode != 'tabular' and self.clock > 0:
            avg = rollout(game, self.net, average=True, root_average=True)[0]
        avg_diagnostics = {}
        if self.oracle_memory is None:
            avg_diagnostics['average_at_current_ranges'] = game.exploit(fitted_avg)
            avg_diagnostics['average_context_tv'] = float(.5 * np.abs(fitted_avg - avg).sum(1).mean())
        return dict(iteration=self.clock, fit_steps=self.fit_steps,
                    strategic_traversals=4 * self.clock, observer_traversals=self.clock if self.observer is not None else 0,
                    seconds=self.seconds + perf_counter() - self.start, fit_seconds=self.fit_seconds,
                    current=game.exploit(current), average=game.exploit(avg),
                    detached=game.exploit(policy(self.observer, game.game.counts)) if self.observer is not None else None,
                    **self.error, **avg_diagnostics)

    def save(self, path, metrics):
        cfg = self.cfg
        payload = dict(config=asdict(cfg), weights=self.net.state_dict(),
                       clock=self.clock, mass=self.mass, regret_scale=self.regret_scale,
                       adam=self.adam.state_dict(), seconds=metrics['seconds'],
                       fit_steps=self.fit_steps, fit_seconds=self.fit_seconds,
                       errors=self.error, control=self.control)
        if self.oracle_memory is not None:
            payload['oracle_memory'] = self.oracle_memory
        if self.observer is not None:
            # The observer state has a separate checkpoint and training never reads it.
            sidecar = path.with_suffix(f'.{self.clock}.observer.npy')
            temp = path.with_suffix('.observer.tmp')
            with temp.open('wb') as stream:
                np.save(stream, self.observer)
            temp.replace(sidecar)
        with gzip.open(path.with_suffix('.tmp'), 'wb', compresslevel=3) as pipe:
            torch.save(payload, pipe)
        path.with_suffix('.tmp').replace(path)
        # Keep the observer paired with the latest fully written model.
        for old in path.parent.glob(path.with_suffix("").name + '.*.observer.npy'):
            if old != path.with_suffix(f'.{self.clock}.observer.npy'):
                old.unlink()

    def restore(self, path):
        with gzip.open(path, 'rb') as pipe:
            saved = torch.load(pipe, weights_only=False)
        if Config(**saved['config']) != self.cfg:
            raise ValueError('resume configuration differs')
        self.net.load_state_dict(saved['weights'])
        self.adam.load_state_dict(saved['adam'])
        for key in ('clock', 'mass', 'regret_scale', 'seconds', 'fit_steps', 'fit_seconds', 'control'):
            setattr(self, key, saved[key])
        self.error = saved['errors']
        self.oracle_memory = saved.get('oracle_memory')
        if self.observer is not None:
            sidecar = path.with_suffix(f'.{self.clock}.observer.npy')
            self.observer = np.load(sidecar)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=GAMES, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch', type=int, choices=(1, 17), default=1)
    parser.add_argument('--mode', choices=('adam', 'analytic', 'tabular'), default='adam')
    parser.add_argument('--variant', choices=('independent', 'coupled'), default='independent')
    parser.add_argument('--ablation', choices=('none', 'exact-regret', 'exact-average', 'no-auxiliary'), default='none')
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--anneal', type=float, default=0.)
    parser.add_argument('--cosine-fit', action='store_true')
    parser.add_argument('--average-both-contexts', action='store_true')
    parser.add_argument('--fits', type=int, default=256)
    parser.add_argument('--report-every', type=int, default=1)
    parser.add_argument('--checkpoint-every', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--no-observer', dest='observer', action='store_false')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Config(**{key: getattr(args, key) for key in Config.__dataclass_fields__})
    if cfg.steps < 1 or args.fits < 1 or args.checkpoint_every < 1 or args.report_every < 1:
        parser.error('steps, fits and reporting/checkpoint intervals must be positive')
    if cfg.mode != 'adam' and cfg.ablation != 'none':
        parser.error('memory ablations require Adam mode')
    run = Run(cfg)
    checkpoint = args.output / 'checkpoint.pt.gz'
    log = args.output / 'trace.jsonl'
    if args.resume:
        run.restore(checkpoint)
        # Discard log entries after the last committed checkpoint.
        if log.exists():
            previous = log.read_text()
        else:
            with gzip.open(log.with_suffix('.jsonl.gz'), 'rt') as stream:
                previous = stream.read()
        # A process killed during a log write can leave one incomplete line.
        entries = []
        for line in previous.splitlines():
            try:
                iteration = json.loads(line)['iteration']
            except json.JSONDecodeError:
                break
            if iteration <= run.clock:
                entries.append(line)
        log.write_text('\n'.join(entries) + '\n')
    elif log.exists():
        raise FileExistsError(log)
    (args.output / 'config.json').write_text(json.dumps(asdict(cfg), indent=2) + '\n')
    with log.open('a', buffering=1) as stream:
        if not args.resume:
            print(json.dumps(run.metrics()), file=stream)
        for fit in range(run.clock // cfg.batch + 1, args.fits + 1):
            run.update()
            snapshot = fit % args.checkpoint_every == 0 or fit == args.fits
            if snapshot or fit % args.report_every == 0:
                row = run.metrics()
                print(json.dumps(row), file=stream)
                if snapshot:
                    run.save(checkpoint, row)


if __name__ == '__main__':
    main()
