"""Exact tabular acceleration experiments. SPDX-License-Identifier: BSL-1.0."""
import argparse
from collections import deque
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

from numba import njit
import numpy as np
from scipy.linalg import eig, null_space

from kuhn_ladder import cfr_update, tree
from kuhn_ladder import metric, own_reach
from matrix_ladder import GAMES, nashconv
from spectral_control import coupled, kuhn_face, matrix_kernel, single_mode
from standard_leduc_spectral import behavior, solve, standard
from neural_only import chance
from tabular_leduc import best_response, cfr_step, critic, realization, sequence_arrays, tree_arrays


PUBLISHED = (.1, 1., .05)
KUHN_TUNED = (148.4125557941952, .5257872498450953, .49420627881086054)
GATE = 1e-6


@njit
def probabilities(z, rows, actions, references, legal):
    logits = np.zeros(legal.shape)
    for i in range(len(z)):
        logits[rows[i], actions[i]] = z[i]
    for row in range(len(legal)):
        top = logits[row, references[row]]
        for a in range(legal.shape[1]):
            if legal[row, a]:
                top = max(top, logits[row, a])
        total = 0.
        for a in range(legal.shape[1]):
            logits[row, a] = np.exp(logits[row, a] - top) if legal[row, a] else 0.
            total += logits[row, a]
        logits[row] /= total
    return logits


class GameChart:
    def __init__(self, name, include_face=True):
        self.name = name
        self.face = None
        if name in ('rps', 'perturbed'):
            self.matrix = GAMES[name]
            self.neutral = np.full((2, 3), 1/3)
            self.face = (self.neutral if name == 'rps'
                         else np.tile(np.array([1., 3., 3.])/7, (2, 1)))
            self.params = single_mode(max(abs(np.linalg.eigvals(
                matrix_kernel(self.matrix, self.face[0])))))
            self.score_calls = 2
            self.metric_kind = 'seat best responses'
        elif name == 'kuhn':
            self.neutral = np.full((12, 2), .5)
            p = kuhn_face(.1)[0].ravel()
            self.face = np.column_stack((1-p, p))
            self.params = KUHN_TUNED
            self.score_calls = 5
            self.metric_kind = 'full Kuhn tree traversals for two best responses'
        else:
            clock = perf_counter()
            self.game = standard()
            game = self.game
            self.rows = [sequence_arrays(groups) for groups in game.groups]
            self.matrix = game.matrix
            self.transpose = self.matrix.T.tocsr()
            self.tree = tree_arrays(game)
            self.deck = np.array([chance(b) for b in game.pub])
            self.legal_tree = (
                np.arange(self.tree[0].shape[1])[None, None, :] <
                self.tree[1][:, None, None]
            )
            self.neutral_tree = np.broadcast_to(
                self.legal_tree / np.maximum(self.tree[1][:, None, None], 1),
                (game.N, 3, self.tree[0].shape[1])
            ).copy()
            self.neutral = self.neutral_tree[game.ids].reshape(-1, self.tree[0].shape[1])
            if include_face:
                self.face = behavior(game, solve(game,1e-4), self.neutral_tree)[game.ids]
                self.face = self.face.reshape(self.neutral.shape)
            else:
                self.face = self.neutral
            self.face_seconds = perf_counter() - clock
            self.gather = []
            node_rows = {node: row for row, node in enumerate(game.ids)}
            for groups in game.groups:
                group_rows, actions, sequences = [], [], []
                for _, starts, node in groups:
                    for a, start in enumerate(starts):
                        for rank in range(3):
                            group_rows.append(3*node_rows[node]+rank)
                            actions.append(a)
                            sequences.append(start+rank)
                self.gather.append(tuple(np.array(v) for v in (group_rows, actions, sequences)))
            prior = Path(__file__).resolve().parents[1] / 'results/standard-leduc-spectral/summary.json'
            if include_face:
                self.params = tuple(json.loads(prior.read_text())['trials']['face-minimax']['parameters'])
            self.score_calls = 2
            self.metric_kind = 'sequence-form seat best responses'
        self.threshold = 2e-4 if name == 'leduc' else 1e-12
        self.legal = self.neutral > 0
        self.support = self.face > self.threshold
        # Existing spectrum for RPS uses the last action as reference. For
        # poker use a supported reference so strict inactive gaps stay visible.
        self.set_references(True)

    def set_references(self, oracle):
        self.references = np.array([np.flatnonzero(s)[-1]
                                    for s in (self.support if oracle else self.legal)])
        self.h, self.a = np.nonzero(self.legal &
                                    (np.arange(self.legal.shape[1]) != self.references[:, None]))
        self.b = self.references[self.h]
        self.active = np.flatnonzero(self.support[self.h, self.a])
        self.inactive = self.legal & ~self.support
        self.n = len(self.h)
        self.initial = self.encode(self.neutral)

    def encode(self, p):
        lp = np.log(p.clip(1e-300))
        return lp[self.h, self.a] - lp[self.h, self.b]

    def decode(self, z):
        return probabilities(z, self.h, self.a, self.references, self.legal)

    def full_policy(self, p):
        full = np.zeros_like(self.neutral_tree)
        full[self.game.ids] = p.reshape(len(self.game.ids), 3, p.shape[1])
        return full

    def gradient(self, p):
        if self.name in ('rps', 'perturbed'):
            q = np.stack((self.matrix@p[1], -(self.matrix.T@p[0])))
        elif self.name == 'kuhn':
            q, reach = tree(p[:, 1].reshape(4, 3))[:2]
            q = np.divide(q, reach[..., None], out=np.zeros_like(q),
                          where=reach[..., None] > 0).reshape(-1, 2)
        else:
            q = 2 * critic(self.full_policy(p), *self.tree, self.game.term, self.deck)
            q = q[self.game.ids].reshape(p.shape)
        return q[self.h, self.a] - q[self.h, self.b]

    def realization(self, p):
        if self.name in ('rps', 'perturbed'):
            return p
        if self.name == 'kuhn':
            reach = own_reach(p[:, 1].reshape(4, 3)).ravel()
            return p * reach[:, None]
        plans = []
        for rows, size, (h, a, s) in zip(self.rows, self.game.seq, self.gather):
            policy = np.zeros(size)
            policy[s] = p[h, a]
            plans.append(realization(rows, policy, size))
        return tuple(plans)

    def exploit(self, plans):
        if self.name in ('rps', 'perturbed'):
            return nashconv(self.matrix, *plans)/2
        if self.name == 'kuhn':
            plans = np.asarray(plans)
            reach = plans.sum(axis=-1)
            p = np.divide(plans[:, 1], reach, out=np.full(len(reach), .5), where=reach > 0)
            return metric(p.reshape(4, 3))
        x, y = plans
        return max(0., (best_response(self.rows[0], self.matrix@y) +
                        best_response(self.rows[1], -(self.transpose@x)))/4)

    def cfr(self, policy):
        if self.name == 'kuhn':
            regret = np.zeros((4, 3, 2))
            p = policy[:, 1].reshape(4, 3)
            while True:
                yield self.realization(np.column_stack((1-p.ravel(), p.ravel())))
                p = cfr_update(p, regret)
        elif self.name in ('rps', 'perturbed'):
            regret = np.zeros_like(policy)
            p = policy.copy()
            while True:
                yield p
                p = p.copy()
                for seat, matrix in enumerate((self.matrix, -self.matrix.T)):
                    q = matrix @ p[1-seat]
                    regret[seat] = np.maximum(0., regret[seat]+q-p[seat]@q)
                    mass = regret[seat].sum()
                    p[seat] = regret[seat]/mass if mass else self.neutral[seat]
        else:
            game = self.game
            p = [np.zeros(n) for n in game.seq]
            full = self.full_policy(policy)
            for seat, groups in enumerate(game.groups):
                for _, starts, h in groups:
                    for a, index in enumerate(starts):
                        p[seat][index:index+3] = full[h, :, a]
            regrets = [np.zeros(n) for n in game.seq]
            while True:
                x, y = [realization(rows, pi, len(pi)) for rows, pi in zip(self.rows, p)]
                yield x, y
                first = cfr_step(self.rows[0], p[0], regrets[0], self.matrix@y)
                x = realization(self.rows[0], first, len(first))
                p = [first, cfr_step(self.rows[1], p[1], regrets[1], -(self.transpose@x))]

    def active_policy(self, z):
        # The trembled probabilities of inactive actions remain fixed.
        full = self.encode(self.face)
        full[self.active] = z
        p = self.decode(full) * self.support
        p *= (self.face*self.support).sum(axis=1, keepdims=True)/p.sum(axis=1, keepdims=True)
        return p + self.face*self.inactive

    def warmup(self):
        self.gradient(self.decode(self.initial))
        self.exploit(self.realization(self.neutral))
        gen = self.cfr(self.neutral)
        for _ in range(3):
            next(gen)


def mmd(state, advantage, params):
    p, magnet = np.split(state, 2)
    eta, alpha, gamma = params
    new = (p+eta*(alpha*magnet+advantage))/(1+eta*alpha)
    return np.concatenate((new, (1-gamma)*magnet+gamma*new))


def anderson(history, damping, ridge, weights=None):
    states, outputs = map(np.asarray, zip(*history))
    residuals = outputs - states
    if weights is not None:
        residuals *= weights
    differences = np.diff(residuals, axis=0).T
    u, s, vh = np.linalg.svd(differences, full_matrices=False)
    if s[0] == 0:
        return None
    weights = np.zeros_like(s)
    usable = s > 1e-12*s[0]
    weights[usable] = s[usable]/(s[usable]**2+(ridge*s[0])**2)
    coefficients = vh.T @ (weights * (u.T @ residuals[-1]))
    if not np.all(np.isfinite(coefficients)) or np.linalg.norm(coefficients, 1) > 1e3:
        return None
    extrapolated = outputs[-1]-np.diff(outputs, axis=0).T@coefficients
    return outputs[-1]+damping*(extrapolated-outputs[-1])


def finite_difference(fun, z):
    return np.column_stack([(fun(z+d)-fun(z-d))/(2e-5) for d in np.eye(len(z))*1e-5])


def grouping(matrix, rows, public_histories, method):
    if method == 'dense':
        return matrix.copy()
    if method == 'diagonal':
        return np.diag(matrix.diagonal())
    labels = rows if method == 'infoset' else public_histories
    return matrix * (labels[:, None] == labels[None, :])


def oracle(chart):
    clock = perf_counter()
    coordinates = chart.active
    z = chart.encode(chart.face)[coordinates]
    def advantage(v):
        return chart.gradient(chart.active_policy(v))[coordinates]
    K = finite_difference(advantage, z)
    modes, vectors = eig(K)
    relevant = abs(modes) > 1e-7
    omega = abs(modes[relevant].imag)
    # Spectral matrix function: W K v = K v / |Im(lambda)|. On
    # the tangent kernel keep W finite at 1/omega_max.
    weights = np.full(len(K), 1/max(omega))
    weights[relevant] = 1/omega
    W = ((vectors*weights)@np.linalg.inv(vectors)).real
    methods = {}
    diagnostics = {}
    Q = (null_space(np.tile(np.linalg.svd(K)[2][-sum(~relevant):], (1, 2)))
         if any(~relevant) else np.eye(2*len(z)))
    rows = chart.h[coordinates]
    histories = rows//3 if chart.name in ('kuhn','leduc') else rows
    for method in ('dense', 'block', 'infoset', 'diagonal'):
        transform = grouping(W, rows, histories, method)
        whitened = transform@K
        modes_w = np.linalg.eigvals(whitened)
        relevant_w = modes_w[abs(modes_w) > 1e-7]
        freq = abs(relevant_w.imag[abs(relevant_w.imag) > 1e-7])
        scale = max(abs(relevant_w))
        transform /= scale
        # A common single-frequency tuning illustrates the cost of
        # imperfect whitening. Keep the tuned base as a matched control.
        params = single_mode(1., 8.)
        J = coupled(transform@K, *params)
        transverse = Q.T@J@Q
        direction = np.random.default_rng(404).normal(size=len(J))
        direction /= np.linalg.norm(direction)
        initial = np.tile(z, 2)
        actual = initial + 1e-7*direction
        linear = 1e-7*direction
        errors = []
        for _ in range(16):
            actual = mmd(actual, transform@advantage(actual[:len(z)]), params)
            linear = J@linear
            errors.append(float(np.linalg.norm(actual-initial-linear)))
        methods[method] = transform, params
        diagnostics[method] = dict(frequency_min=float(min(freq, default=0.)/scale),
                                   frequency_max=float(max(freq, default=0.)/scale),
                                   condition=float(max(freq)/min(freq)) if len(freq) else None,
                                   max_real=float(max(abs(relevant_w.real))/scale),
                                   radius=float(max(abs(np.linalg.eigvals(transverse)))),
                                   peak_power=float(max(np.linalg.norm(np.linalg.matrix_power(transverse,k),2)
                                                        for k in (1,2,4,8,16,32))),
                                   linearization_error=max(errors),
                                   unscaled_dense_whitener_norm=float(np.linalg.norm(W,2)))
    gaps = -chart.gradient(chart.face)[np.flatnonzero(~chart.support[chart.h, chart.a])]
    eta,alpha,gamma = single_mode(1., 8.)
    return methods, dict(seconds=perf_counter()-clock, lp_seconds=getattr(chart,'face_seconds',0.),
                         critic_calls=2*len(z)+1+16*len(methods), decomposition_origin='trembled Nash',
                         active_coordinates=len(z), eigenbasis_condition=float(np.linalg.cond(vectors)),
                         unpreconditioned_condition=float(max(omega)/min(omega)),
                         inactive_gap_range=[float(min(gaps,default=0.)),float(max(gaps,default=0.))],
                         min_strict_inactive_gap=float(min(gaps[gaps>1e-7],default=0.)),
                         inactive_slowest_factor=float(np.exp(-gamma*eta*min(gaps[gaps>1e-7],default=0.)/
                                                              (gamma+eta*alpha))),
                         variants=diagnostics)


def boundary_diagnostics(chart):
    """Compare derivatives with and without the inactive log ratios fixed."""
    start = perf_counter()
    transformations, report = oracle(chart)
    z = chart.encode(chart.face)
    state = np.tile(z,2)
    coordinates = chart.active
    def gradient(v):
        return chart.gradient(chart.decode(v))
    raw = gradient(z)
    K = finite_difference(gradient, z)
    result = {}
    for method, (transform, params) in transformations.items():
        full = K.copy()
        full[coordinates] = transform@K[coordinates]
        J = coupled(full, *params)
        q = raw.copy()
        q[coordinates] = transform@q[coordinates]
        new = mmd(state,q,params)[:chart.n]
        active_only = z.copy()
        active_only[coordinates] = new[coordinates]
        forcing = gradient(new)[coordinates]-gradient(active_only)[coordinates]
        result[method] = dict(full_one_step_radius=float(max(abs(np.linalg.eigvals(J)))),
                              full_one_step_norm=float(np.linalg.norm(J,2)),
                              forcing_before=float(np.linalg.norm(forcing)),
                              forcing_after=float(np.linalg.norm(transform@forcing)))
    return dict(seconds=perf_counter()-start,critic_calls=report['critic_calls']+2*chart.n+9,
                variants=result)


class Map:
    def __init__(self, chart, params, preconditioner=None):
        self.chart = chart
        self.params = params
        self.preconditioner = preconditioner
        self.calls = self.verification = self.estimation_calls = 0
        self.estimation_seconds = 0.
        self.online_basis = None

    def refresh(self, state):
        chart = self.chart
        start = perf_counter()
        p = chart.decode(state[:chart.n])
        selected_h, selected_a = np.nonzero((p>.01) & (
            np.arange(p.shape[1]) != p.argmax(axis=1)[:, None]))
        selected_b = p.argmax(axis=1)[selected_h]
        z = state[:chart.n].copy()
        if len(selected_a):
            same_row = selected_h[:, None] == chart.h[None, :]
            read = same_row * ((selected_a[:, None]==chart.a).astype(float) -
                               (selected_b[:, None]==chart.a))
            write = (same_row * ((selected_a[:, None]==chart.a).astype(float) -
                                 (selected_a[:, None]==chart.b))).T
            def gradient(active):
                self.estimation_calls += 1
                return read@chart.gradient(chart.decode(z+write@active))
            K = finite_difference(gradient, np.zeros(len(selected_a)))
            U, s, _ = np.linalg.svd(K)
            # Ridge and cap amplification near rank deficiency. This is
            # singular-value whitening, which need not whiten eigenfrequencies.
            scale = max(s[0], .1)
            self.preconditioner = (U * (scale/np.hypot(s,.25*scale)))@U.T
            self.online_basis = read, write
        else:
            self.preconditioner = self.online_basis = None
        self.estimation_seconds += perf_counter()-start

    def __call__(self, state, verify=False):
        self.calls += 1
        self.verification += int(verify)
        q = self.chart.gradient(self.chart.decode(state[:self.chart.n]))
        if self.preconditioner is not None:
            if self.online_basis is None:
                active = self.chart.active
                q[active] = self.preconditioner@q[active]
            else:
                read, write = self.online_basis
                active_q = read@q
                q += write@(self.preconditioner@active_q-active_q)
        return mmd(state, q, self.params)


def run(chart, writer, label, seed, budget, steps, base='tuned', depth=0, variant='guard',
        transform=None, online=False, warm=False):
    params = chart.params if base == 'tuned' else PUBLISHED
    if transform is not None:
        transform, params = transform
    # The oracle uses support and values at Nash only for preconditioning
    # or when explicitly testing a near-face initial policy.
    chart.set_references(transform is not None or warm)
    rng = np.random.default_rng(seed)
    policy = chart.neutral.copy()
    if warm:
        z = chart.encode(chart.face)+.01*rng.normal(size=chart.n)
        policy = chart.decode(z)
    elif seed:
        policy *= rng.uniform(.3, 1.7, policy.shape)
        policy /= policy.sum(axis=1, keepdims=True)
    state = np.r_[chart.encode(policy), chart.encode(policy) if warm else chart.initial]
    op = Map(chart, params, transform)
    is_cfr = label == 'cfr+'
    cfr = chart.cfr(policy) if is_cfr else None
    history = deque(maxlen=depth+1)
    accepted = rejected = restarts = extra_br = 0
    overhead = 0.
    tail = deque(maxlen=100)
    average_tail = deque(maxlen=100)
    best = average_best = np.inf
    sustained_start = average_start = None
    first_hit_seconds = average_hit_seconds = None
    first_gate = first_average_gate = None
    last_bad = last_average_bad = -1
    current = average = residual = inactive = magnet_inactive = None
    cached = None
    running = None
    clock = perf_counter()
    for step in range(steps+1):
        if is_cfr:
            plans = next(cfr)
            if running is None:
                running = [np.zeros_like(p) for p in plans]
            for total, p in zip(running, plans):
                total += (step+1)*p
            average = chart.exploit(tuple(total/((step+1)*(step+2)/2) for total in running))
            average_tail.append(average)
            average_best = min(average_best, average)
            if average>GATE:
                last_average_bad = step
                average_start = None
            elif len(average_tail)==100 and last_average_bad<=step-100 and average_start is None:
                average_start = last_average_bad+1
                if first_average_gate is None:
                    first_average_gate = average_start
                    average_hit_seconds = perf_counter()-clock
        else:
            policy = chart.decode(state[:chart.n])
            plans = chart.realization(policy)
            if online and step%250 == 0:
                op.refresh(state)
                if history:
                    history.clear()
                    restarts += 1
                cached = None
            mapped = op(state) if cached is None else cached
            residual = float(np.linalg.norm(mapped-state))
            inactive = float(np.max(policy[chart.inactive],initial=0.))
            magnet = chart.decode(state[chart.n:])
            magnet_inactive = float(np.max(magnet[chart.inactive],initial=0.))
        current = chart.exploit(plans)
        best = min(best,current)
        tail.append(current)
        if current>GATE:
            last_bad = step
            sustained_start = None
        elif len(tail)==100 and last_bad<=step-100 and sustained_start is None:
            sustained_start = last_bad+1
            if first_gate is None:
                first_gate = sustained_start
                first_hit_seconds = perf_counter()-clock
        elapsed = perf_counter()-clock
        if step < 8 or step%100 == 0 or elapsed >= budget or step == steps:
            writer.writerow([chart.name,label,seed,step,elapsed,current,average,residual,inactive,
                             magnet_inactive,op.calls,op.verification,op.estimation_calls,accepted,rejected])
        if elapsed>=budget or step==steps or not np.isfinite(current):
            break
        if is_cfr:
            continue
        if depth:
            start = perf_counter()
            history.append((state,mapped))
            candidate = None
            weights = None
            if variant == 'weighted':
                weights = np.concatenate([np.sqrt(p[chart.h,chart.a]*p[chart.h,chart.b])
                                          for p in (policy,magnet)]).clip(1e-4)
            if len(history)>1:
                candidate = anderson(history,.5 if variant=='damped' else 1.,
                                     1e-3 if variant in ('ridge','weighted') else 0.,weights)
            overhead += perf_counter()-start
            if candidate is not None and np.max(abs(candidate-mapped))<=50:
                trial = op(candidate,verify=True)
                if weights is None:
                    good = np.linalg.norm(trial-candidate)<=1.05*residual
                else:
                    good = np.linalg.norm(weights*(trial-candidate))<=1.05*np.linalg.norm(weights*(mapped-state))
                if good and variant in ('merit','weighted'):
                    merit = chart.exploit(chart.realization(chart.decode(candidate[:chart.n])))
                    extra_br += chart.score_calls
                    good = merit<=max(GATE*.1, 1.05*current)
                if good:
                    accepted += 1
                    state,cached = candidate,trial
                    continue
            if len(history)>1:
                rejected += 1
                if variant!='no-restart':
                    history.clear()
                    restarts += 1
        state,cached = mapped,None
    return dict(game=chart.name,method=label,seed=seed,parameters=params,updates=step,
                elapsed=elapsed,best=best,final=current,trailing_max=max(tail),
                gate=sustained_start,first_gate=first_gate,gate_seconds=first_hit_seconds,
                average_best=average_best if is_cfr else None,average=average,
                average_tail=max(average_tail) if is_cfr else None,average_gate=average_start,
                average_first_gate=first_average_gate,average_gate_seconds=average_hit_seconds,
                final_raw_residual=residual,final_max_inactive=inactive,final_magnet_inactive=magnet_inactive,
                critic_calls=op.calls+op.estimation_calls,cfr_seat_updates=2*step if is_cfr else 0,
                verification_critic_calls=op.verification,estimate_critic_calls=op.estimation_calls,
                best_response_work=(step+1)*(2 if is_cfr else 1)*chart.score_calls+extra_br,
                best_response_units=chart.metric_kind,additional_br_work=extra_br,
                aa_seconds=overhead,estimation_seconds=op.estimation_seconds,
                accepted=accepted,rejected=rejected,restarts=restarts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('game',choices=('rps','perturbed','kuhn','leduc'))
    parser.add_argument('--phase',choices=('a','b','boundary'),default='a')
    parser.add_argument('--budget',type=float,default=.5)
    parser.add_argument('--steps',type=int,default=300000)
    parser.add_argument('--only',nargs='+')
    parser.add_argument('--weighted',action='store_true')
    parser.add_argument('--seeds',nargs='+',type=int,default=(0,42,7))
    args = parser.parse_args()
    if args.budget<=0 or args.steps<100:
        parser.error('budget must be positive and steps must be at least 100')
    args.output.mkdir(parents=True,exist_ok=False)
    chart = GameChart(args.game)
    chart.warmup()
    if args.phase=='boundary':
        report = boundary_diagnostics(chart)
        (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        return
    results = []
    diagnostics = None
    if args.phase=='a':
        settings = [('cfr+',{}),('published',dict(base='published')),('tuned',{})]
        for base in ('published','tuned'):
            for depth in (2,4,8,16,32):
                variants = ('guard','no-restart','damped','ridge','merit')
                for variant in (*variants,'weighted') if args.weighted else variants:
                    settings.append((f'{base}-aa{depth}-{variant}',dict(base=base,depth=depth,variant=variant)))
    else:
        transformations, diagnostics = oracle(chart)
        settings = [('cfr+',{}),('published',dict(base='published')),('tuned',{}),
                    ('online-whitening',dict(base='published',online=True)),
                    ('warm-tuned',dict(warm=True))]
        for name, transform in transformations.items():
            settings.extend([(name,dict(transform=transform)),(f'warm-{name}',dict(transform=transform,warm=True))])
    with gzip.open(args.output/'curves.csv.gz','wt',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(['game','method','seed','step','seconds','exploit_bb','cfr_average_bb',
                         'fixed_point_logit_residual','max_inactive_probability','max_magnet_inactive_probability',
                         'critic_calls','verification_critic_calls','estimate_critic_calls','accepted','rejected'])
        for name, config in settings:
            if args.only and name not in args.only:
                continue
            for seed in args.seeds:
                result = run(chart,writer,name,seed,args.budget,args.steps,**config)
                results.append(result)
            print(name, [round(r['best'],10) for r in results[-len(args.seeds):]],flush=True)
    (args.output/'summary.json').write_text(json.dumps(dict(
        game=args.game,phase=args.phase,budget=args.budget,step_cap=args.steps,
        oracle=diagnostics,runs=results),indent=2)+'\n')


if __name__ == '__main__':
    main()
