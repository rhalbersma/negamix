"""Neural-only predictive DCFR+ self-play with matched tabular control and projection diagnostics.

SPDX-License-Identifier: BSL-1.0.

One pipeline, three modes:

* 'tabular'  exact PDCFR+ (Codex's `cfr_optimizer.step`, PR #50) on exact arrays;
* 'gradient' neural-only: every strategic quantity lives in network weights.
  Each iteration decodes the current policy by deployment (`rollout`: own
  ranges, learned beliefs, no lookahead), the cumulative regret and the
  realisation-average accumulator from the memory readouts at the zero
  context, applies one exact PDCFR+ step (exact tree traversal of the
  network's own play: no Nash targets, no search), and refits the network to
  the new state by gradient steps on its weights. No table persists between
  iterations;
* both modes start from the same initial behaviour (the seed's random
  network), so tabular and gradient trajectories are matched.

Projection diagnostics (Section 9): for each stored quantity
  d_t = target after the exact update - state before it,
  e_t = state after projection - target,
with kappa_t = |e_t| / |d_t|, plus regret-matched TV, support changes,
spurious positives, errors relative to positive regret mass,
realisation-weighted and rare-type errors. A detached exact observer
averages the deployed current trajectory exactly (never fed back).

Learning-rate annealing (Section 7): eta = eta0 * min(1, E_s/E0)^alpha with
E_s the sustained best-so-far realisation-average exploitability (two
consecutive evaluations); 'staircase' rounds the exponent to whole decades.
"""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from cfr_optimizer import SCHEDULES, step
from generic_neural_tree import forward, policy as regret_matching, realization
from selfplay_game import Chart
from selfplay_net import SelfplayNNUE, analytic_fit, inference_costs, parameter_count, policy_scores, rollout

MILESTONES = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
WEIGHTS = dict(policy=1., regret=.25, average=.75, value=.5, cfv=1., belief=.05)


ROOT_DEADBAND = 1e-7     # sqrt coordinates: readouts below this decode to an exact zero


@dataclass
class Config:
    game: str
    mode: str = 'gradient'           # 'gradient', 'analytic' (exact finite chart) or 'tabular'
    width: int = 64
    variant: str = 'D'
    seed: int = 0
    method: str = 'pdcfr+'
    batch: int = 1                   # K: exact strategic updates per neural fit (temporary exact state, then discarded)
    steps: int = 16                  # gradient steps per strategic update (fixed effort)
    kappa: float = None              # adaptive effort: fit until kappa <= this (regret, average, policy)
    max_steps: int = 256             # cap for adaptive effort
    check: int = 4                   # adaptive check interval (steps)
    optimizer: str = 'adam'          # 'adam', 'adamw' or 'lbfgs'
    lr: float = 1e-3
    alpha: float = 0.                # annealing exponent
    schedule: str = 'continuous'     # 'continuous' or 'staircase'
    anchor: float = None             # E0; default: first evaluated average exploitability
    signal: str = 'exploit'          # annealing signal: 'exploit' (privileged) or 'residual'
    normalize: bool = False          # per-head relative losses
    weights: dict = field(default_factory=lambda: dict(WEIGHTS))
    horizon: int = 4096
    time_limit: float = 1800.
    init_bias: float = .08
    init: str = 'codex'              # accumulator initialisation: 'codex' N(0, .025^2) or 'uniform' U(0, .71)
    leak: float = 0.                 # backward-only slope of clipped units outside [0, 1] (forward stays exact)
    bayes: bool = False              # structured Bayes prior in the belief logits (public quantities only)
    augment: int = 0                 # extra random-range belief contexts per observation and fit (exact Bayes targets)
    codec: str = 'global'            # memory coordinates: 'global' (R/s, B/M) or 'root' (sqrt(R/s), sqrt(B/M), Codex PR #55)


def tensor(x):
    return torch.as_tensor(x)


class Learner:
    def __init__(self, cfg):
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.chart = chart = Chart(cfg.game)
        self.schedule = SCHEDULES[cfg.method]
        self.net = SelfplayNNUE(chart, cfg.width, cfg.variant, True, bayes=cfg.bayes, init_bias=cfg.init_bias, init=cfg.init, leak=cfg.leak)
        self.net.codec = cfg.codec
        self.T, self.A = chart.types, chart.width
        nobs = len(chart.seat)
        self.rowmask = np.zeros((nobs, self.T), dtype=bool)
        self.rowmask[chart.row_obs, chart.row_type] = True
        self.mask = tensor(self.rowmask[:, :, None] & chart.legal[:, None, :])
        self.zero = torch.zeros((nobs, 2*self.T), dtype=torch.float64)
        self.optimizer = self._optimizer()
        self.t = 0
        self.regret_scale, self.average_mass = 1., 0.
        p0 = rollout(chart, self.net)[0]
        self.p, self.r, self.x = p0.copy(), .1*p0, np.zeros_like(p0)      # tabular state / step inputs
        self.observer = np.zeros_like(p0)
        self.stats = dict(steps=0, fits=0, traversals=0, train_seconds=0., evaluations=[], crossed={}, sustained={},
                          best=np.inf, sustained_best=np.inf, lr=cfg.lr, anchor=cfg.anchor)
        self.last = None
        self.augment_rng = np.random.default_rng(10_000 + cfg.seed)
        self.residual = float('nan')

    def _optimizer(self):
        params = self.net.parameters()
        if self.cfg.optimizer == 'adam':
            return torch.optim.Adam(params, lr=self.cfg.lr)
        if self.cfg.optimizer == 'adamw':
            return torch.optim.AdamW(params, lr=self.cfg.lr, weight_decay=1e-4)
        if self.cfg.optimizer == 'lbfgs':
            return torch.optim.LBFGS(params, lr=1., max_iter=self.cfg.steps, history_size=20,
                                     tolerance_grad=1e-14, tolerance_change=1e-18, line_search_fn='strong_wolfe')
        raise ValueError(self.cfg.optimizer)

    # -------------------------------------------------------------- decode
    @torch.no_grad()
    def decode(self):
        """Current policy by deployment; regret and average from the memory readouts."""
        p = rollout(self.chart, self.net)[0]
        out = self.net(self.zero)
        rows = self.chart.row_obs, self.chart.row_type
        r, x = self.unpack(out.regret.numpy()[rows], out.average.numpy()[rows])
        return p, r, x

    def pack(self, r, x):
        """Memory targets in network coordinates."""
        r, x = r/self.regret_scale, x/max(self.average_mass, 1e-300)
        if self.cfg.codec == 'root':
            r, x = np.sqrt(np.maximum(r, 0.)), np.sqrt(np.maximum(x, 0.))
        return r, x

    def unpack(self, r, x):
        """Exact inverse of pack on the legal, nonnegative readout."""
        legal = self.chart.legal[self.chart.row_obs]
        if self.cfg.codec == 'root':
            # Roundoff deadband: squaring maps a ~1e-16 readout of an exactly zero regret to a
            # positive ~1e-32, which flips regret matching from uniform to a pure action.
            r = np.where(r > ROOT_DEADBAND, r, 0.)**2
            x = np.where(x > ROOT_DEADBAND, x, 0.)**2
        return r*legal*self.regret_scale, np.maximum(x, 0.)*legal*self.average_mass

    # ---------------------------------------------------------------- loss
    def data(self, p, r, x, targets, ranges):
        c = self.chart
        rn, xn = self.pack(r, x)
        return dict(ranges=tensor(ranges), joint=tensor(targets.joint), policy=tensor(policy_scores(c, p)),
                    regret=tensor(c.dense(rn)), average=tensor(c.dense(xn)),
                    value=tensor(targets.value), cfv=tensor(targets.cfv), cfv_mask=tensor(c.cfv_mask),
                    valid=tensor(c.valid), **self.augmentation(ranges))

    def augmentation(self, ranges):
        """Random range contexts around the trajectory's ranges, with exact Bayes posteriors."""
        if not self.cfg.augment:
            return {}
        c, T = self.chart, self.chart.types
        rng = self.augment_rng
        out_r, out_j = [], []
        base = ranges.reshape(-1, 2, T)
        for _ in range(self.cfg.augment):
            lam = rng.random((len(base), 2, 1))
            r = (1 - lam)*base + lam*rng.dirichlet(np.ones(T), size=(len(base), 2))
            joint, _ = c.posterior(r)
            out_r.append(r.reshape(len(base), 2*T))
            out_j.append(joint)
        return dict(augment_ranges=tensor(np.concatenate(out_r)), augment_joint=tensor(np.concatenate(out_j)))

    def losses(self, d):
        net, w, mask = self.net, self.cfg.weights, self.mask
        bags = net.accumulators()
        play = net(d['ranges'], exact=d['joint'], bags=bags)
        memory = net(self.zero, exact=None if net.variant != 'B' else d['joint'], bags=bags)

        def mse(a, b, m):
            err = (a - b)[m].square().mean()
            if self.cfg.normalize:
                err = err/(b[m].square().mean() + 1e-12)
            return err

        terms = dict(policy=mse(play.policy, d['policy'], mask), value=mse(play.value, d['value'],
                     torch.ones_like(d['value'], dtype=torch.bool)), cfv=mse(play.cfv, d['cfv'], d['cfv_mask']),
                     regret=mse(memory.regret, d['regret'], mask), average=mse(memory.average, d['average'], mask))
        if play.log_belief is not None:
            log_b = play.log_belief.masked_fill(~d['valid'], 0.)
            terms['belief'] = -(d['joint']*log_b).sum((1, 2)).mean()
            if 'augment_ranges' in d:
                # Belief augmentation: the exact posterior is a public function of the two ranges, so
                # random range contexts get exact Bayes targets without any game traversal.
                n = len(d['valid'])
                obs = torch.arange(n).repeat(len(d['augment_ranges'])//n)
                aug = net(d['augment_ranges'], observations=obs, bags=bags)
                log_a = aug.log_belief.masked_fill(~d['valid'][obs], 0.)
                terms['belief'] = terms['belief'] - (d['augment_joint']*log_a).sum((1, 2)).mean()
        return terms

    def objective(self, d):
        terms = self.losses(d)
        return sum(self.cfg.weights[k]*v for k, v in terms.items()), terms

    @torch.no_grad()
    def readout(self, d):
        """Network state at the training contexts (for kappa checks)."""
        out = self.net(d['ranges'], exact=d['joint'])
        mem = self.net(self.zero, exact=d['joint'] if self.net.variant == 'B' else None)
        c = self.chart
        rows = c.row_obs, c.row_type
        r, x = self.unpack(mem.regret.numpy()[rows], mem.average.numpy()[rows])
        p = self.net.probabilities(out.policy, tensor(c.legal)).numpy()[rows]
        return p, r, x, out

    def fit(self, d, before, target):
        """Gradient projection onto the new strategic state; fixed or adaptive effort."""
        cfg = self.cfg
        used = 0
        if cfg.optimizer == 'lbfgs':
            def closure():
                self.optimizer.zero_grad(set_to_none=True)
                loss, _ = self.objective(d)
                loss.backward()
                return loss
            self.optimizer.step(closure)
            state = self.optimizer.state[next(iter(self.net.parameters()))]
            return int(state.get('func_evals', cfg.steps))
        budget = cfg.max_steps if cfg.kappa is not None else cfg.steps
        while used < budget:
            for _ in range(min(cfg.check if cfg.kappa is not None else budget, budget - used)):
                self.optimizer.zero_grad(set_to_none=True)
                loss, _ = self.objective(d)
                loss.backward()
                self.optimizer.step()
                used += 1
            if cfg.kappa is None:
                break
            p, r, x, _ = self.readout(d)
            ok = all(norm(a - t) <= cfg.kappa*max(norm(t - b), 1e-300)
                     for a, t, b in ((r, target[1], before[1]), (x, target[2], before[2]), (p, target[0], before[0])))
            if ok:
                break
        return used

    # ------------------------------------------------------------ schedule
    def update_lr(self, signal):
        cfg, s = self.cfg, self.stats
        if cfg.alpha == 0. or not np.isfinite(signal):
            return
        if s['anchor'] is None:
            s['anchor'] = signal
        ratio = min(1., signal/s['anchor'])
        if cfg.schedule == 'staircase':
            ratio = 10.**np.ceil(np.log10(max(ratio, 1e-300)) - 1e-9)      # whole decades crossed
        lr = cfg.lr*ratio**cfg.alpha
        s['lr'] = lr
        for group in self.optimizer.param_groups:
            group['lr'] = lr

    # ---------------------------------------------------------------- step
    def iterate(self):
        cfg, c, sch = self.cfg, self.chart, self.schedule
        self.t += 1
        t = self.t
        clock = perf_counter()
        if cfg.mode in ('gradient', 'analytic') and t > 1:
            p, r, x = self.decode()
        else:
            p, r, x = self.p, self.r, self.x
        before = (p.copy(), r.copy(), x.copy())
        # K exact predictive DCFR+ updates between projections (Codex's PR #53 batching). The
        # intermediate exact arrays (p, r, x, innovation) exist only inside this batch; they are
        # discarded once the network has been refitted. The detached exact observer accumulates
        # the realisation of every policy actually used in a strategic update (diagnostic only).
        innovation = np.zeros_like(r)
        residual = 0.
        for inner in range(cfg.batch):
            if inner:
                self.t += 1
                t = self.t
            fade = ((t - 1.)/t)**sch.gamma
            self.observer = fade*self.observer + realization(p, forward(p, c.tree), c.tree)
            step(p, r, x, innovation, c.tree, sch.kind, sch.alpha, sch.beta, sch.gamma, sch.damping, t, t)
            self.stats['traversals'] += 4
            if cfg.mode != 'tabular':
                self.average_mass = fade*self.average_mass + 1.
            residual = float(np.maximum(innovation, 0.).sum())
        self.stats['traversals'] += 3
        self.residual = residual
        info = dict(steps_used=0)
        if cfg.mode == 'tabular':
            self.p, self.r, self.x = p, r, x
        else:
            self.regret_scale = max(1., float(np.max(np.abs(r))))
            reach = c.reach(p)
            targets = c.targets(p, reach)
            if cfg.mode == 'analytic':
                rank = analytic_fit(self.net, c, p, *self.pack(r, x), targets)
                if rank is None:
                    raise RuntimeError('analytic chart rank exceeds the network width')
                info['rank'] = rank
                self.stats['steps'] += 1
            else:
                d = self.data(p, r, x, targets, c.ranges(reach))
                self.last = (d, before, (p, r, x), targets)
                info['steps_used'] = self.fit(d, before, (p, r, x))
                self.stats['steps'] += info['steps_used']
        self.stats['fits'] += 1
        self.stats['train_seconds'] += perf_counter() - clock
        return info

    # ---------------------------------------------------------- evaluation
    @torch.no_grad()
    def evaluate(self, diagnostics=False):
        c = self.chart
        if self.cfg.mode == 'tabular':
            current, avg = self.p, normalize(c, self.x)
        else:
            current = rollout(c, self.net)[0]
            avg = rollout(c, self.net, average=True)[0]
        row = dict(iteration=self.t, steps=self.stats['steps'], traversals=self.stats['traversals'],
                   train_seconds=self.stats['train_seconds'], lr=self.stats['lr'],
                   current=c.exploit(current), average=c.exploit(avg),
                   observer=c.exploit(normalize(c, self.observer)), residual=self.residual)
        s = self.stats
        history = s['evaluations']
        history.append(row['average'])
        s['best'] = min(s['best'], row['average'])
        if len(history) >= 2:
            s['sustained_best'] = min(s['sustained_best'], max(history[-1], history[-2]))
        for m in MILESTONES:
            key = f'{m:g}'
            if row['average'] <= m and key not in s['crossed']:
                s['crossed'][key] = dict(iteration=self.t, steps=s['steps'], traversals=s['traversals'],
                                         seconds=s['train_seconds'])
        if diagnostics and self.last is not None:
            row.update(self.projection())
        return row

    @torch.no_grad()
    def projection(self):
        """Residual-relative projection accuracy of every stored quantity (Section 9)."""
        d, before, target, targets = self.last
        c = self.chart
        p_net, r_net, x_net, out = self.readout(d)
        p_dep = rollout(c, self.net)[0]
        legal = c.legal[c.row_obs]
        p_b, r_b, x_b = before
        p_t, r_t, x_t = target
        own = np.array([self._own_reach(p_t)[i] for i in range(len(p_t))])
        prior = np.array([c.type_prior(c.seat[o])[k] for o, k in zip(c.row_obs, c.row_type)])
        rare = prior <= np.quantile(prior, .1) + 1e-15 if c.types > 1 else np.zeros(len(prior), bool)
        res = {}

        def ratio(name, after, tgt, bef, weights=None):
            e, dd = after - tgt, tgt - bef
            if weights is not None:
                e, dd = e*weights[:, None], dd*weights[:, None]
            res[f'{name}_e'] = norm(e)
            res[f'{name}_d'] = norm(dd)
            res[f'{name}_kappa'] = norm(e)/max(norm(dd), 1e-300)

        ratio('regret', r_net, r_t, r_b)
        ratio('regret_weighted', r_net, r_t, r_b, own)
        ratio('average', x_net, x_t, x_b)
        ratio('policy', p_dep, p_t, p_b)
        ratio('policy_weighted', p_dep, p_t, p_b, own)
        rm_t, rm_n = regret_matching(r_t, c.game.counts), regret_matching(r_net, c.game.counts)
        tv = .5*np.abs(rm_t - rm_n).sum(1)
        res['regret_rm_tv_mean'], res['regret_rm_tv_max'] = float(tv.mean()), float(tv.max())
        res['regret_support_changes'] = int(np.count_nonzero(((r_t > 0) != (r_net > 0)) & legal))
        res['regret_spurious_positive'] = int(np.count_nonzero((r_t <= 0) & (r_net > 0) & legal))
        pos = np.maximum(r_t, 0.).sum(1)
        rel = np.abs(r_net - r_t).sum(1)/np.maximum(pos, 1e-12)
        res['regret_rel_positive_median'] = float(np.median(rel))
        res['regret_rel_positive_max'] = float(rel.max())
        ptv = .5*np.abs(p_dep - p_t).sum(1)
        res['policy_tv_mean'], res['policy_tv_max'] = float(ptv.mean()), float(ptv.max())
        res['policy_tv_weighted'] = float((ptv*own).sum()/max(own.sum(), 1e-300))
        res['policy_support_changes'] = int(np.count_nonzero(((p_t > 0) != (p_dep > 0)) & legal))
        if rare.any():
            res['policy_tv_rare'] = float(ptv[rare].mean())
            res['regret_kappa_rare'] = norm(r_net[rare] - r_t[rare])/max(norm(r_t[rare] - r_b[rare]), 1e-300)
        # Playing heads: target after the update versus the previous policy's targets.
        prev = c.targets(p_b)
        res['value_e'] = norm(out.value.numpy() - targets.value)
        res['value_d'] = norm(targets.value - prev.value)
        res['value_kappa'] = res['value_e']/max(res['value_d'], 1e-300)
        m = c.cfv_mask
        res['cfv_e'] = norm((out.cfv.numpy() - targets.cfv)[m])
        res['cfv_d'] = norm((targets.cfv - prev.cfv)[m])
        res['cfv_kappa'] = res['cfv_e']/max(res['cfv_d'], 1e-300)
        if out.log_belief is not None:
            b = out.log_belief.exp().numpy()
            reach_ok = targets.reachable
            res['belief_tv'] = float(.5*np.abs(b - targets.joint)[reach_ok].sum((1, 2)).mean())
            res['belief_e'] = norm((b - targets.joint)[reach_ok])
            res['belief_d'] = norm((targets.joint - prev.joint)[reach_ok])
            res['belief_kappa'] = res['belief_e']/max(res['belief_d'], 1e-300)
        res['fit_terms'] = {k: float(v) for k, v in self.losses(d).items()}
        return res

    def activations(self):
        """Clipping and gradient diagnostics at the last training contexts (Section 8 of the brief)."""
        if self.last is None:
            return {}
        d = self.last[0]
        net = self.net
        net.zero_grad(set_to_none=True)
        bags_raw = net.transform(net.ids, net.offsets) + net.transform_bias
        out = {}
        for name, x in (('accumulator', bags_raw),):
            out[f'{name}_clip0'] = float((x <= 0).double().mean())
            out[f'{name}_clip1'] = float((x >= 1).double().mean())
        play = net(d['ranges'], exact=d['joint'])
        for name, x in (('layer1', play.first), ('layer2', play.hidden)):
            pre = x.detach()
            out[f'{name}_zero'] = float((pre <= 0).double().mean())
            out[f'{name}_one'] = float((pre >= 1).double().mean())
        terms = self.losses(d)
        shared = [p for n, p in net.named_parameters() if n.split('.')[0] in ('transform', 'transform_bias', 'dense1', 'dense2')]
        trunk = {}
        for head, loss in terms.items():
            net.zero_grad(set_to_none=True)
            (self.cfg.weights[head]*loss).backward(retain_graph=True)
            g = [p.grad.flatten() for p in net.parameters() if p.grad is not None]
            out[f'grad_norm_{head}'] = float(torch.cat(g).norm()) if g else 0.
            trunk[head] = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), dtype=p.dtype)
                                     for p in shared])
        # Multi-head interference: cosine between the weighted per-head gradients on the shared trunk.
        names = sorted(trunk)
        for i, a in enumerate(names):
            for b in names[i+1:]:
                na, nb = trunk[a].norm(), trunk[b].norm()
                out[f'grad_cos_{a}_{b}'] = float(trunk[a] @ trunk[b]/(na*nb)) if na > 0 and nb > 0 else 0.
        net.zero_grad(set_to_none=True)
        total, _ = self.objective(d)
        total.backward()
        live = [float((p.grad != 0).double().mean()) for n, p in net.named_parameters()
                if p.grad is not None and n in ('dense1.weight', 'dense2.weight', 'transform.weight')]
        out['fraction_nonzero_grad'] = float(np.mean(live)) if live else 0.
        rows = (net.dense1.weight.grad.abs().sum(1) > 0).double().mean()
        out['layer1_neurons_with_grad'] = float(rows)
        net.zero_grad(set_to_none=True)
        return out

    def _own_reach(self, p):
        c = self.chart
        reach = c.reach(p)
        return reach[c.row_obs, c.seat[c.row_obs], c.row_type]

    # ----------------------------------------------------------- checkpoint
    def save(self, path, extra=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        with gzip.open(tmp, 'wb', compresslevel=3) as s:
            torch.save(dict(cfg=asdict(self.cfg), net=self.net.state_dict(),
                            optimizer=self.optimizer.state_dict() if self.cfg.mode == 'gradient' else None,
                            regret_scale=self.regret_scale, average_mass=self.average_mass, t=self.t,
                            tabular=(self.p, self.r, self.x) if self.cfg.mode == 'tabular' else None,
                            observer=self.observer, stats=self.stats, torch_rng=torch.get_rng_state(),
                            numpy_rng=np.random.get_state(), augment_rng=self.augment_rng.bit_generator.state,
                            extra=extra), s)
        tmp.replace(path)


def norm(x):
    return float(np.sqrt(np.sum(np.square(x))))


def normalize(chart, x):
    legal = chart.legal[chart.row_obs]
    x = np.maximum(x, 0.)*legal
    mass = x.sum(1, keepdims=True)
    return np.where(mass > 0., x/np.maximum(mass, 1e-300), legal/legal.sum(1, keepdims=True))


def schedule_points(horizon):
    pts = set(range(1, 33))
    t = 32
    while t < horizon:
        t = int(np.ceil(t*2**(1/8)))
        pts.add(min(t, horizon))
    pts.add(horizon)
    return pts


def train(cfg, output, tag, every=None, checkpoints=True):
    """Run one configuration; JSONL trajectory, milestone and final checkpoints."""
    torch.set_num_threads(1)
    learner = Learner(cfg)
    log = schedule_points(cfg.horizon)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out/f'{tag}.jsonl.gz', 'wt') as stream:
        def emit(row):
            stream.write(json.dumps(row, default=float) + '\n')
            stream.flush()
        row = learner.evaluate()
        emit(dict(row, iteration=0, config=asdict(cfg), parameters=parameter_count(learner.net)))
        crossed = set()
        points = sorted(log)
        nxt = 0
        while learner.t < cfg.horizon and learner.stats['train_seconds'] < cfg.time_limit:
            info = learner.iterate()
            t = learner.t
            due = False
            while nxt < len(points) and points[nxt] <= t:
                due, nxt = True, nxt + 1
            if not (due or (every and t % every == 0) or cfg.alpha != 0.):
                continue
            row = learner.evaluate(diagnostics=due and cfg.mode == 'gradient')
            if due and cfg.mode == 'gradient' and learner.stats['fits'] & (learner.stats['fits'] - 1) == 0:
                row.update(learner.activations())
            signal = learner.stats['sustained_best'] if cfg.signal == 'exploit' else learner.residual/t
            learner.update_lr(signal)
            if due:
                emit(dict(row, fits=learner.stats['fits'], **info))
            if checkpoints:
                for m in MILESTONES:
                    k = f'{m:g}'
                    if k in learner.stats['crossed'] and k not in crossed:
                        crossed.add(k)
                        learner.save(out/'checkpoints'/f'{tag}-gate-{k}.pt.gz')
        final = learner.evaluate(diagnostics=cfg.mode == 'gradient')
        costs = inference_costs(learner.chart, learner.net)
        emit(dict(final, final=True, parameters=parameter_count(learner.net), inference=costs,
                  peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
                  crossed=learner.stats['crossed']))
    if checkpoints:
        learner.save(out/'checkpoints'/f'{tag}-final.pt.gz')
    return learner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--config', required=True, help='JSON dict of Config fields')
    args = parser.parse_args()
    cfg = Config(**json.loads(args.config))
    train(cfg, args.output, args.tag)


if __name__ == '__main__':
    main()
