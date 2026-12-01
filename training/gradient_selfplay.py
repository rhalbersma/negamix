"""Random-start predictive DCFR+ with recurrent neural memory. BSL-1.0."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
import gzip
import json
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from belief_bootstrap_net import BootstrapNNUE, policy_targets, public_policy, rollout
from cfr_optimizer import step
from generic_neural_tree import forward, policy, realization
from strategic_memory import Codec, Encoding, RULE, State, decode, encode, initialize_chart


GAMES = (*GAMES_ORDER[:-1], 'kuhn13', GAMES_ORDER[-1])
CODEC = Codec('root', 'root')
WEIGHTS = dict(policy=1., regret=.25, average=.75, value=.5, cfv=1., belief=.05)

PUBLIC_SUPERVISION = ('none', 'value', 'value-cfv', 'value-cfv-belief')

@dataclass(frozen=True)
class Config:
    game: str = 'pennies'
    seed: int = 0
    batch: int = 1
    mode: str = 'adam'
    variant: str = 'independent'
    public_supervision: str = 'none'
    fixed_strategy_ranges: bool = False
    steps: int = 16
    lr: float = 1e-3
    anneal: float = 0.
    cosine_fit: bool = False
    average_both_contexts: bool = False
    independent_average: bool = False
    residual_relative: bool = False
    average_period: int = 1
    ablation: str = 'none'
    observer: bool = True


def make_net(game, cfg, *, memory=True):
    variant = {'independent': 'E', 'coupled': 'D', 'public': 'P'}[cfg.variant]
    if cfg.public_supervision != 'none' and (variant != 'P' or cfg.mode != 'adam'):
        raise ValueError('public supervision requires the public Adam model')
    if cfg.fixed_strategy_ranges and variant != 'E':
        raise ValueError('fixed strategic ranges require the parallel-head trunk')
    torch.manual_seed(cfg.seed)
    net = BootstrapNNUE(len(game.features.vocabulary), game.width, variant, memory=memory,
                        channels=game.channels).double()
    net.fixed_strategy_ranges = cfg.fixed_strategy_ranges
    with torch.no_grad():
        for param in net.parameters():
            param.normal_(0., .025)
        for bias in (net.transform_bias, net.dense1.bias, net.dense2.bias):
            bias.add_(.08)
        for head in (net.regret, net.average):
            if head is not None:
                head.bias.add_(.08)
        net.policy.bias.add_(.25)
        if cfg.public_supervision != 'none':
            sizes = dict(value=1, cfv=2 * game.channels * (game.width + 1), belief=game.channels**2)
            for name in cfg.public_supervision.split('-'):
                head = torch.nn.Linear(64, sizes[name], dtype=torch.float64)
                for param in head.parameters():
                    param.normal_(0., .025)
                setattr(net, name, head)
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
    def __init__(self, game, state, memory, auxiliary, average_both_contexts, public_only=False):
        self.game = game
        self.rows = game.row_obs, game.row_rank
        self.legal = game.legal[game.row_obs]
        self.mask = torch.from_numpy(self.legal)
        self.ranges = None if public_only else torch.from_numpy(game.feature_ranges(game.inputs(state.p)))
        self.targets = {
            'policy': torch.from_numpy(policy_targets(game, state.p)[self.rows]),
            'regret': torch.from_numpy(memory.regret),
            'average': torch.from_numpy(memory.average),
        }
        self.average_ranges = None
        if average_both_contexts:
            avg = policy(state.average, game.game.counts)
            self.average_ranges = torch.from_numpy(game.feature_ranges(game.inputs(avg)))
        self.row_weights = {}
        self.auxiliary_heads = ('value', 'cfv', 'belief') if auxiliary is True else auxiliary or ()
        self.aux = game.targets(state.p) if self.auxiliary_heads else None
        if self.aux is not None:
            self.value = torch.from_numpy(self.aux.value)
            self.cfv = torch.from_numpy(self.aux.cfv)
            self.cfv_mask = torch.from_numpy(self.aux.cfv_mask)
            self.belief = torch.from_numpy(self.aux.joint)
            self.log_belief = self.belief.clamp_min(1e-300).log()

    def weight_memory_residuals(self, before, memory):
        for head, scale in (('regret', memory.global_regret), ('average', memory.average_mass)):
            previous = np.sqrt(np.maximum(0., getattr(before, head)) / scale)
            change = getattr(memory, head) - previous
            magnitude = np.linalg.norm(change, axis=1)
            positive = magnitude[magnitude > 1e-12]
            if not len(positive):
                continue
            typical = max(1e-6, float(np.median(positive)))
            weight = np.clip((typical / np.maximum(magnitude, .25 * typical))**2, .25, 16.)
            self.row_weights[head] = torch.from_numpy(weight[:, None] / weight.mean())

    def memory_error(self, head, scores):
        error = (scores[self.rows] - self.targets[head]).square()
        if head in self.row_weights:
            error = error * self.row_weights[head]
        return error[self.mask].mean()

    def losses(self, net, heads=WEIGHTS):
        bags = net.accumulators(self.game.features)
        output = net(self.game.features, self.ranges, bags=bags)
        components = {
            head: self.memory_error(head, getattr(output, head))
            for head in self.targets if head in heads
        }
        if self.average_ranges is not None and 'average' in heads:
            avg_output = net(self.game.features, self.average_ranges, bags=bags)
            avg_error = self.memory_error('average', avg_output.average)
            components['average'] = .5 * (components['average'] + avg_error)
        for head in self.auxiliary_heads:
            if head not in heads:
                continue
            if head == 'value':
                components[head] = (output.value - self.value).square().mean()
            elif head == 'cfv':
                components[head] = (output.cfv - self.cfv)[self.cfv_mask].square().mean()
            elif head == 'belief':
                log_belief = output.log_belief.masked_fill(~self.game.features.valid_deals, 0.)
                components[head] = (self.belief * (self.log_belief - log_belief)).sum(1).mean()
        return components


class Run:
    def __init__(self, cfg):
        self.start = perf_counter()
        self.cfg = cfg
        self.game = game = Benchmark(cfg.game)
        self.net = make_net(game, cfg)
        self.adam = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.average_adam = torch.optim.Adam(self.net.parameters(), lr=cfg.lr) if cfg.independent_average else None
        self.clock = self.mass = self.fit_seconds = 0
        self.fit_steps = 0
        self.regret_scale = .1
        self.observer = np.zeros((len(game.row_obs), game.width)) if cfg.observer else None
        self.control = None
        self.oracle_memory = {}
        self.seconds = 0.
        if cfg.mode == 'tabular':
            self.control = self.read()
        self.error = {}

    @torch.no_grad()
    def read(self):
        if self.cfg.mode == 'tabular' and self.control is not None:
            return self.control
        if self.net.variant == 'P':
            out = self.net(self.game.features)
            p = public_policy(self.game, out)
        else:
            p, _, inputs, _ = rollout(self.game, self.net)
            out = self.net(self.game.features, torch.from_numpy(inputs))
        rows = self.game.row_obs, self.game.row_rank
        memory = Encoding(out.regret.numpy()[rows], out.average.numpy()[rows], None,
                          self.regret_scale, self.mass)
        result = decode(self.game, p, memory, CODEC, self.clock)
        for key, value in self.oracle_memory.items():
            setattr(result, key, value)
        return result

    def update(self):
        # A longer average period keeps its numerator only within this bounded
        # exact batch. Checkpoints and the next update start from NNUE readouts.
        average = None
        for period in range(self.cfg.average_period):
            fit_average = period == self.cfg.average_period - 1
            average = self.project(average, fit_average)

    def project(self, average, fit_average):
        cfg, game = self.cfg, self.game
        before = self.read()
        if average is not None:
            before.average = average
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
            if self.net.variant == 'P':
                if not self.net.factor_supervised(game, state.p, None,
                                                  (memory.regret, memory.average, memory.scale)):
                    raise ValueError('strategic targets exceed analytic W64 capacity')
            else:
                initialize_chart(game, self.net, state, CODEC)
            self.error = {}
        else:
            public_only = self.net.variant == 'P'
            auxiliary = cfg.ablation != 'no-auxiliary'
            if public_only:
                auxiliary = () if cfg.public_supervision == 'none' else cfg.public_supervision.split('-')
            target = Target(game, state, memory, auxiliary, cfg.average_both_contexts and fit_average,
                            public_only)
            if cfg.residual_relative:
                target.weight_memory_residuals(before, memory)
            lr = cfg.lr * (1. + before.clock / 16.) ** -cfg.anneal
            strategic_heads = WEIGHTS.keys() - {'average'} if self.average_adam is not None else WEIGHTS
            for inner in range(cfg.steps):
                step_lr = lr
                if cfg.cosine_fit:
                    fraction = inner / max(1, cfg.steps - 1)
                    step_lr *= .01 + .495 * (1. + cos(pi * fraction))
                self.fit_step(self.adam, target, strategic_heads, step_lr)
                if self.average_adam is not None and fit_average:
                    self.fit_step(self.average_adam, target, ('average',), step_lr)
            with torch.no_grad():
                self.error = {key + '_loss': float(loss) for key, loss in target.losses(self.net).items()}
                self.error.update(self.saturation(target.ranges))
        self.fit_seconds += perf_counter() - started
        self.oracle_memory = {}
        result = self.read()
        self.error.update(
            regret_relative=relative_error(result.regret, state.regret),
            regret_vs_update=relative_error(result.regret, state.regret, state.regret - before.regret),
            realization_average_relative=relative_error(result.average, state.average),
            realization_average_vs_update=relative_error(result.average, state.average, state.average - before.average),
            pre_projection_current=game.exploit(state.p),
            pre_projection_average=game.exploit(policy(state.average, game.game.counts)),
        )
        # Diagnostic only. Raw errors above always describe the unmodified readout.
        if cfg.ablation in ('exact-regret', 'exact-both'):
            self.oracle_memory['regret'] = state.regret
        if cfg.ablation in ('exact-average', 'exact-both'):
            self.oracle_memory['average'] = state.average
        return None if fit_average else state.average

    def fit_step(self, optimizer, target, heads, lr):
        optimizer.param_groups[0]['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        losses = target.losses(self.net, heads)
        sum(WEIGHTS[key] * loss for key, loss in losses.items()).backward()
        optimizer.step()
        self.fit_steps += 1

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
            if self.net.variant == 'P':
                avg = public_policy(game, self.net(game.features), average=True, root_average=True)
            else:
                avg = rollout(game, self.net, average=True, root_average=True)[0]
        avg_diagnostics = {}
        if 'average' not in self.oracle_memory:
            avg_diagnostics['average_at_current_ranges'] = game.exploit(fitted_avg)
            avg_diagnostics['average_context_tv'] = float(.5 * np.abs(fitted_avg - avg).sum(1).mean())
        if 'average' in self.oracle_memory:
            avg_diagnostics['stored_average'] = game.exploit(fitted_avg)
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
        if self.average_adam is not None:
            payload['average_adam'] = self.average_adam.state_dict()
        if self.oracle_memory:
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

    def restore(self, path, *, more_fit_steps=False, add_public_supervision=False):
        with gzip.open(path, 'rb') as pipe:
            saved = torch.load(pipe, weights_only=False)
        saved_cfg = Config(**saved['config'])
        added_heads = (self.cfg.public_supervision != 'none' and saved_cfg.public_supervision == 'none'
                       and add_public_supervision and self.cfg.variant == 'public'
                       and not self.cfg.independent_average
                       and replace(saved_cfg, public_supervision=self.cfg.public_supervision) == self.cfg)
        if saved_cfg != self.cfg:
            allowed = (more_fit_steps and self.cfg.mode == 'adam' and self.cfg.steps > saved_cfg.steps
                       and replace(saved_cfg, steps=self.cfg.steps) == self.cfg)
            if not (allowed or added_heads):
                raise ValueError('resume configuration differs')
        if added_heads:
            missing, unexpected = self.net.load_state_dict(saved['weights'], strict=False)
            expected = {f'{head}.{field}' for head in self.cfg.public_supervision.split('-')
                        for field in ('weight', 'bias')}
            if set(missing) != expected or unexpected:
                raise ValueError('unexpected parameter change in public supervision')
            # Preserve the Adam moments by parameter name. New heads have no moments yet.
            adam = saved['adam']
            old_group, = adam['param_groups']
            new_group, = self.adam.state_dict()['param_groups']
            new_ids = dict(zip(dict(self.net.named_parameters()), new_group['params'], strict=True))
            old_names = [name for name in saved['weights'] if name in new_ids]
            old_ids = dict(zip(old_group['params'], old_names, strict=True))
            adam['state'] = {new_ids[old_ids[i]]: moments for i, moments in adam['state'].items()}
            old_group['params'] = new_group['params']
            self.adam.load_state_dict(adam)
        else:
            self.net.load_state_dict(saved['weights'])
            self.adam.load_state_dict(saved['adam'])
        if self.average_adam is not None:
            self.average_adam.load_state_dict(saved['average_adam'])
        for key in ('clock', 'mass', 'regret_scale', 'seconds', 'fit_steps', 'fit_seconds', 'control'):
            setattr(self, key, saved[key])
        self.error = saved['errors']
        self.oracle_memory = saved.get('oracle_memory', {})
        if isinstance(self.oracle_memory, tuple):
            self.oracle_memory = dict((self.oracle_memory,))
        if self.observer is not None:
            sidecar = path.with_suffix(f'.{self.clock}.observer.npy')
            self.observer = np.load(sidecar)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=GAMES, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch', type=int, choices=(1, 17), default=1)
    parser.add_argument('--mode', choices=('adam', 'analytic', 'tabular'), default='adam')
    parser.add_argument('--variant', choices=('independent', 'coupled', 'public'), default='independent')
    parser.add_argument('--fixed-strategy-ranges', action='store_true')
    parser.add_argument('--public-supervision', choices=PUBLIC_SUPERVISION, default='none')
    parser.add_argument('--add-public-supervision', action='store_true',
                        help='resume a public strategy checkpoint with additional auxiliary heads')
    parser.add_argument('--ablation', choices=('none', 'exact-regret', 'exact-average', 'exact-both', 'no-auxiliary'), default='none')
    parser.add_argument('--steps', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--anneal', type=float, default=0.)
    parser.add_argument('--cosine-fit', action='store_true')
    parser.add_argument('--average-both-contexts', action='store_true')
    parser.add_argument('--independent-average', action='store_true')
    parser.add_argument('--residual-relative', action='store_true')
    parser.add_argument('--average-period', type=int, default=1)
    parser.add_argument('--fits', type=int, default=256)
    parser.add_argument('--report-every', type=int, default=1)
    parser.add_argument('--checkpoint-every', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--more-fit-steps', action='store_true',
                        help='allow increasing only the Adam steps per fit when resuming')
    parser.add_argument('--no-observer', dest='observer', action='store_false')
    args = parser.parse_args()
    if args.add_public_supervision and not args.resume:
        parser.error('adding supervision requires a checkpoint resume')
    if args.more_fit_steps and not args.resume:
        parser.error('more fit steps requires a checkpoint resume')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Config(**{key: getattr(args, key) for key in Config.__dataclass_fields__})
    if cfg.steps < 1 or args.fits < 1 or args.checkpoint_every < 1 or args.report_every < 1:
        parser.error('steps, fits and reporting/checkpoint intervals must be positive')
    if cfg.mode != 'adam' and (cfg.ablation != 'none' or cfg.independent_average or cfg.residual_relative):
        parser.error('memory ablations require Adam mode')
    if cfg.average_period < 1:
        parser.error('average period must be positive')
    if cfg.average_period > 1 and (not cfg.independent_average or cfg.ablation != 'none'):
        parser.error('a longer average period needs independent average fitting without oracles')
    if cfg.variant == 'public' and cfg.average_both_contexts:
        parser.error('public strategy uses one context per information set')
    run = Run(cfg)
    checkpoint = args.output / 'checkpoint.pt.gz'
    log = args.output / 'trace.jsonl'
    if args.resume:
        run.restore(checkpoint, more_fit_steps=args.more_fit_steps,
                    add_public_supervision=args.add_public_supervision)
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
        for fit in range(run.clock // (cfg.batch * cfg.average_period) + 1, args.fits + 1):
            run.update()
            snapshot = fit % args.checkpoint_every == 0 or fit == args.fits
            if snapshot or fit % args.report_every == 0:
                row = run.metrics()
                print(json.dumps(row), file=stream)
                if snapshot:
                    run.save(checkpoint, row)


if __name__ == '__main__':
    main()
