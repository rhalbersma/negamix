"""Search-distillation self-play with a temporary exact predictive DCFR+ teacher (ReBeL/SoG-style).

SPDX-License-Identifier: BSL-1.0.

The established pipeline this follows (read from the papers' text):

* ReBeL (Brown et al. 2020, Sec. 5.3 and App. E, J): the policy network is
  trained on the search's *average* policy pi-bar^T for every public state of
  the subgame, with MSE over probabilities; search is warm-started from the
  policy network: "an exact best response to the policy profile is computed.
  That best response results in instantaneous regrets at each infostate. Those
  regrets are scaled up by a factor of 15 to imitate 15 CFR iterations.
  Similarly, the average policy effectively assumes that the warm start policy
  was played for the first 15 iterations of CFR." Adam, lr 3e-4, halved on a
  schedule; circular replay buffer.
* Student of Games (Schmid et al. 2023, Methods): policy targets are the
  output (average) policies of GT-CFR's regret-update phase; value Huber,
  policy KL; sliding-window replay buffer; Adam 1e-4 for poker.

Here the teacher is temporary exact predictive DCFR+ on the whole game
(phase 1: a range-independent global blueprint; range-conditioned local
search is a separate, later step). Each round:

  1. read the student's unsearched policy sigma_n (network at the zero
     range context, or a table in the tabular control);
  2. warm-start PDCFR+ from sigma_n as in ReBeL App. J (W pseudo-iterations);
  3. run K exact strategic updates; realisation averaging happens inside the
     solver (PDCFR+'s gamma-weighted average, seeded with W copies of sigma_n);
  4. targets: the teacher's average policy (all information sets, weighted by
     its own realisation reach) and its values; the solver's regrets,
     predictions and average are then discarded;
  5. append to a sliding window of weighted examples and train with Adam.

No Nash labels: the teacher never sees anything but the student's policy.
Exact enumeration and exact belief propagation inside the teacher.
"""

import argparse
from dataclasses import asdict, dataclass
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from numba import njit
import torch

from cfr_optimizer import SCHEDULES, step
from generic_neural_tree import forward
from residual import cf_values
from selfplay_game import Chart
from selfplay_net import SelfplayNNUE, parameter_count, policy_scores
from selfplay_train import normalize


# ------------------------------------------------------------------ teacher
@njit
def br_action_values(p, tree, seat):
    """Counterfactual action values of `seat` with a best-response continuation (opponent plays p)."""
    _, owners, info, chance, payoff, seq, _, parent, counts, seats, width = tree
    reach = forward(p, tree)
    weighted = np.zeros((len(counts), width))
    for h in range(len(owners)):
        if owners[h] != -1:
            continue
        i, a = seq[seat, h]
        if i >= 0:
            weighted[i, a] += (1-2*seat)*chance[h]*reach[h, 1-seat]*payoff[h]
    for i in range(len(counts)-1, -1, -1):
        if seats[i] != seat:
            continue
        v = np.max(weighted[i, :counts[i]])
        j, a = parent[i]
        if j >= 0:
            weighted[j, a] += v
    return weighted


def warm_regrets(chart, sigma):
    """ReBeL App. J: instantaneous regrets of sigma at every infoset from an exact best response."""
    tree = chart.tree
    counts, seats = tree[-3], tree[-2]
    r = np.zeros_like(sigma)
    for seat in (0, 1):
        q_br = br_action_values(sigma, tree, seat)
        q, _ = cf_values(tree, sigma, seat)
        mine = seats == seat
        v = (sigma*q).sum(1)
        r[mine] = (q_br - v[:, None])[mine]
    legal = np.arange(sigma.shape[1])[None, :] < counts[:, None]
    return np.maximum(r, 0.)*legal


class Teacher:
    """Temporary exact PDCFR+ from a warm start; returns the average policy and its values, then forgets."""

    def __init__(self, chart, method='pdcfr+', warm='rebel', weight=15.):
        self.chart, self.schedule, self.warm, self.weight = chart, SCHEDULES[method], warm, float(weight)

    def run(self, sigma, iterations, weight=None, seed_average=True):
        c, sch, tree = self.chart, self.schedule, self.chart.tree
        counts = tree[-3]
        legal = np.arange(sigma.shape[1])[None, :] < counts[:, None]
        if self.warm == 'rebel':
            W = self.weight if weight is None else float(weight)
            r = W*warm_regrets(c, sigma)
            x = W*realisation(c, sigma) if seed_average else np.zeros_like(sigma)
            mass = r.sum(1, keepdims=True)
            p = np.where(mass > 0., r/np.maximum(mass, 1e-300), sigma)
            start = int(round(W))
        else:
            r, x = np.zeros_like(sigma), np.zeros_like(sigma)
            p = legal/legal.sum(1, keepdims=True)
            start = 0
        innovation = np.zeros_like(sigma)
        traversals = 4 if self.warm == 'rebel' else 0
        for t in range(start + 1, start + iterations + 1):
            step(p, r, x, innovation, tree, sch.kind, sch.alpha, sch.beta, sch.gamma, sch.damping, t, t)
            traversals += 4
        avg = normalize(c, x)
        targets = c.targets(avg)
        # Realisation mass of each row on the global PDCFR+ averaging scale (iterate t weighs t^gamma):
        # the faded in-solver accumulator times the final clock^gamma. Used to combine rounds in a buffer.
        mass = x.sum(1)*float(t)**sch.gamma
        return avg, targets, traversals, mass     # r, x, p, innovation go out of scope here


def realisation(chart, p):
    """Own-reach-weighted rows (sequence-form realisation weights) of a behavioural profile."""
    reach = chart.reach(p)
    own = reach[chart.row_obs, chart.seat[chart.row_obs], chart.row_type]
    return p*own[:, None]


def own_reach(chart, p):
    reach = chart.reach(p)
    return reach[chart.row_obs, chart.seat[chart.row_obs], chart.row_type]


# ------------------------------------------------------------------ student
@dataclass
class Config:
    game: str
    mode: str = 'neural'             # 'neural' (W64 NNUE + Adam) or 'tabular' (exact storage control)
    width: int = 64
    seed: int = 0
    method: str = 'pdcfr+'
    warm: str = 'rebel'              # 'rebel' (App. J warm start) or 'none' (teacher from uniform: control)
    warm_weight: float = 15.         # W pseudo-iterations (ReBeL: 15)
    growth: str = 'fixed'            # 'fixed' W, or 'cumulative': W = warm_weight + fraction x strategic updates so far
    fraction: float = 1.             # share of the elapsed strategic updates the warm start represents
    cap: float = 0.                  # maximum warm-start weight W (0 = uncapped)
    iterations: int = 16             # K exact strategic updates per teacher call (search effort)
    rounds: int = 512
    average: str = 'solver'          # 'solver': the teacher's average is seeded with W copies of the student;
                                     # 'buffer': the teacher averages only its new iterates and the replay
                                     # buffer combines rounds by their realisation masses (Deep CFR / ReBeL)
    window: int = 1                  # sliding window of rounds kept in the buffer (buffer mode: use a large window)
    round_weight: float = 1.         # buffer weight of round n is n**round_weight (linear, as Deep CFR)
    steps: int = 64                  # Adam steps per round
    lr: float = 3e-4                 # ReBeL (Liar's Dice / HUNL): 3e-4
    halve_every: int = 0             # rounds between learning-rate halvings (ReBeL schedule; 0 = constant)
    value_weight: float = .25        # value head (on-policy public-state value at the zero context)
    floor: float = 1e-3              # minimum row weight relative to the largest (keeps rare rows learnable)
    polish: int = 0                  # extra Adam steps on the final buffer target (lr cosine-decayed from polish_lr)
    polish_lr: float = 1e-4
    noise: float = 0.                # tabular control only: student = (1-noise) x target + noise x random rows
    weighting: str = 'mass'          # loss weight per row: 'mass' (realisation mass), 'sqrt' (its square root), 'uniform'
    time_limit: float = 1800.


class Student:
    def __init__(self, cfg):
        self.cfg = cfg
        self.chart = c = Chart(cfg.game)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.legal = c.legal[c.row_obs]
        if cfg.mode == 'neural':
            self.net = SelfplayNNUE(c, cfg.width, 'A', memory=False, init='codex')
            self.zero = torch.zeros((len(c.seat), 2*c.types), dtype=torch.float64)
            self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
            self.mask = torch.as_tensor(c.dense(self.legal.astype(float)) > 0)
        else:
            # Seeded random start (Dirichlet(1) rows): uniform is already the equilibrium of MP and RPS.
            rng = np.random.default_rng(cfg.seed)
            table = rng.dirichlet(np.ones(c.width), size=len(self.legal))*self.legal
            self.table = table/table.sum(1, keepdims=True)
        self.buffer = []

    def policy(self):
        c = self.chart
        if self.cfg.mode == 'tabular':
            return self.table.copy()
        with torch.no_grad():
            out = self.net(self.zero)
            dense = self.net.probabilities(out.policy, torch.as_tensor(c.legal)).numpy()
        return c.rows(dense)

    def add(self, n, avg, targets, mass=None):
        c, cfg = self.chart, self.cfg
        if mass is None:
            w = own_reach(c, avg)
            w = np.maximum(w, cfg.floor*w.max())*n**cfg.round_weight
        else:
            w = mass/max(mass.max(), 1e-300)*n**cfg.round_weight     # within-round realisation masses, round weight n^p
        self.buffer.append(dict(round=n, policy=avg, weight=w, value=targets.value, reach=targets.reachable))
        self.buffer = self.buffer[-cfg.window:]

    def fit(self):
        c, cfg = self.chart, self.cfg
        W = np.array([b['weight'] for b in self.buffer])                              # (n, rows)
        W = W/W.max()
        Y = np.array([b['policy'] for b in self.buffer])                              # (n, rows, A)
        total = W.sum(0)
        current = self.policy()
        target = np.where(total[:, None] > 0., (W[:, :, None]*Y).sum(0)/np.maximum(total, 1e-300)[:, None], current)
        self.target = normalize(c, target)          # the buffer's realisation-weighted average (diagnostic)
        if cfg.mode == 'tabular':
            self.table = self.target.copy()
            if cfg.noise:
                # Controlled imitation error, to test how warm starting amplifies student error.
                rng = np.random.default_rng(len(self.buffer) + 7919*cfg.seed)
                q = rng.dirichlet(np.ones(c.width), size=len(self.table))*self.legal
                self.table = (1 - cfg.noise)*self.table + cfg.noise*q/q.sum(1, keepdims=True)
            return 0, 0.
        # The squared loss over the window equals (sum of weights) x squared error to the weighted mean
        # plus a constant, so one pass per step suffices (identical gradients).
        total = np.maximum(total, cfg.floor*total.max())
        total = dict(mass=total, sqrt=np.sqrt(total), uniform=np.ones_like(total))[cfg.weighting]
        weight = torch.as_tensor(c.dense(np.repeat(total[:, None], c.width, 1)))
        weight = weight/weight[self.mask].mean()
        y = torch.as_tensor(policy_scores(c, target))
        vw = np.array([b['round']**cfg.round_weight for b in self.buffer])
        value = torch.as_tensor((vw[:, None]*np.array([b['value'] for b in self.buffer])).sum(0)/vw.sum())
        reach = torch.as_tensor(np.array([b['reach'] for b in self.buffer]).any(0))
        tick = perf_counter()
        for _ in range(cfg.steps):
            out = self.net(self.zero)
            loss = (weight*(out.policy - y).square())[self.mask].mean()
            if cfg.value_weight:
                loss = loss + cfg.value_weight*torch.nn.functional.huber_loss(out.value[reach], value[reach])
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
        return cfg.steps, perf_counter() - tick

    def set_lr(self, n):
        if self.cfg.mode == 'neural' and self.cfg.halve_every:
            lr = self.cfg.lr*.5**(n//self.cfg.halve_every)
            for g in self.optimizer.param_groups:
                g['lr'] = lr


# --------------------------------------------------------------------- loop
def log_points(rounds):
    pts = set(range(0, 17)) | {rounds}
    n = 16
    while n < rounds:
        n = int(np.ceil(n*2**.25))
        pts.add(min(n, rounds))
    return pts


def run(cfg, output, tag):
    torch.set_num_threads(1)
    student = Student(cfg)
    teacher = Teacher(student.chart, cfg.method, cfg.warm, cfg.warm_weight)
    c = student.chart
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(updates=0, traversals=0, adam=0, teacher_seconds=0., fit_seconds=0.)
    points = log_points(cfg.rounds)
    crossed = {}
    best = np.inf
    history = []
    with gzip.open(out/f'{tag}.jsonl.gz', 'wt') as stream:
        def emit(n, teacher_exploit=None, fit_tv=None):
            nonlocal best
            sigma = student.policy()
            e = c.exploit(sigma)
            history.append(e)
            sustained = max(history[-2:]) if len(history) >= 2 else e
            best = min(best, sustained)
            for m in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
                if e <= m and f'{m:g}' not in crossed:
                    crossed[f'{m:g}'] = dict(round=n, **stats)
            row = dict(round=n, exploit=e, teacher=teacher_exploit, fit_tv=fit_tv, sustained_best=best, **stats)
            target = getattr(student, 'target', None)
            if target is not None and n > 0:
                row['buffer_target'] = c.exploit(target)
                row['target_tv'] = float(.5*np.abs(sigma - target).sum(1).mean())
                row['target_tv_max'] = float(.5*np.abs(sigma - target).sum(1).max())
            if n == 0:
                row.update(config=asdict(cfg), parameters=parameter_count(student.net) if cfg.mode == 'neural' else 0)
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            return e

        emit(0)
        clock = perf_counter()
        for n in range(1, cfg.rounds + 1):
            student.set_lr(n)
            sigma = student.policy()
            tick = perf_counter()
            weight = cfg.warm_weight + (cfg.fraction*stats['updates'] if cfg.growth == 'cumulative' else 0)
            if cfg.cap:
                weight = min(weight, cfg.cap)
            fresh = cfg.average == 'buffer'
            avg, targets, trav, mass = teacher.run(sigma, cfg.iterations, weight, seed_average=not fresh)
            stats['teacher_seconds'] += perf_counter() - tick
            stats['updates'] += cfg.iterations
            stats['traversals'] += trav
            student.add(n, avg, targets, mass if fresh else None)
            steps, seconds = student.fit()
            stats['adam'] += steps
            stats['fit_seconds'] += seconds
            if n in points:
                fit_tv = float(.5*np.abs(student.policy() - avg).sum(1).mean())
                emit(n, c.exploit(avg), fit_tv)
            if perf_counter() - clock > cfg.time_limit:
                emit(n)
                break
    polished = None
    if cfg.polish and cfg.mode == 'neural':
        # Diagnostic: is the remaining gap fit precision? Same buffer target, many more Adam steps.
        tick = perf_counter()
        saved = cfg.steps
        for g in student.optimizer.param_groups:
            g['lr'] = cfg.polish_lr
        chunks = 50
        for j in range(chunks):
            for g in student.optimizer.param_groups:
                g['lr'] = cfg.polish_lr*.5*(1 + np.cos(np.pi*j/chunks))
            student.cfg.steps = cfg.polish//chunks
            student.fit()
        student.cfg.steps = saved
        stats['adam'] += cfg.polish
        polished = dict(exploit=c.exploit(student.policy()), seconds=perf_counter() - tick, steps=cfg.polish)
    final = dict(rounds=n, exploit=history[-1], best=best, crossed=crossed, polished=polished, peak_rss_mb=resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss/1024., **stats)
    if cfg.mode == 'neural':
        torch.save(dict(cfg=asdict(cfg), net=student.net.state_dict(), optimizer=student.optimizer.state_dict(),
                        round=n, stats=stats, torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state()),
                   out/f'{tag}.pt')
    (out/f'{tag}.json').write_text(json.dumps(final, indent=1))
    return final


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--config', required=True, help='JSON dict of Config fields')
    args = parser.parse_args()
    print(json.dumps(run(Config(**json.loads(args.config)), args.output, args.tag)))


if __name__ == '__main__':
    main()
