"""Generic belief-conditioned NNUE for neural-only self-play over T private types.

SPDX-License-Identifier: BSL-1.0.

Architecture (identical across games and widths; FP64):

* two perspective accumulators, each 256 wide: a sum over the observation's
  public tokens for each seat, plus a bias, clipped to [0, 1];
* layer 1: [accumulator 0, accumulator 1, range 0, range 1] -> W, clipped;
* belief head: W -> T x T logits, masked to the legal deals of the
  observation, log-softmax (the joint private-state posterior);
* layer 2: [layer 1, belief probabilities] -> W, clipped. The inferred belief
  feeds every strategic head (variant D);
* playing heads: policy (T x A scores), value (1), CFV (2 x T x (A+1));
* training-memory readouts (not playing heads): cumulative regret and
  realisation-average accumulator (T x A each).

Belief variants (Section 11 of the milestone brief):
  'A' no belief head (zeros enter layer 2), 'B' exact external posterior,
  'C' learned but disconnected head, 'D' learned head feeding layer 2.
`bayes=True` adds a structured prior to the belief logits,
log prior(o) + log r0(a) + log r1(b), from public quantities only.

The same class is generalised from Codex's three-type
`belief_bootstrap_net.BootstrapNNUE` (PR #49).
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

CUT = 1e-10
ACCUMULATOR = 256


@dataclass
class Output:
    policy: torch.Tensor           # (N, T, A) scores
    value: torch.Tensor            # (N,)
    cfv: torch.Tensor              # (N, 2, T, A+1)
    log_belief: torch.Tensor       # (N, T, T) or None
    regret: torch.Tensor = None    # (N, T, A)
    average: torch.Tensor = None   # (N, T, A)
    first: torch.Tensor = None
    hidden: torch.Tensor = None


class _LeakyClip(torch.autograd.Function):
    """Forward: exactly clamp(x, 0, 1). Backward: slope 1 inside, `leak` outside (training-only surrogate)."""

    @staticmethod
    def forward(ctx, x, leak):
        ctx.save_for_backward(x)
        ctx.leak = leak
        return x.clamp(0., 1.)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        inside = (x > 0.) & (x < 1.)
        return g*torch.where(inside, torch.ones_like(x), torch.full_like(x, ctx.leak)), None


def clip(x, leak=0.):
    """The NNUE clipped unit; a positive `leak` only changes the gradient, never the forward value."""
    return _LeakyClip.apply(x, leak) if leak > 0. else x.clamp(0., 1.)


class SelfplayNNUE(nn.Module):
    def __init__(self, chart, width=64, variant='D', memory=True, bayes=False, init_bias=.08, init='codex', leak=0.):
        super().__init__()
        self.leak = leak
        if variant not in 'ABCD':
            raise ValueError(variant)
        T, A = chart.types, chart.width
        self.T, self.A, self.variant, self.bayes = T, A, variant, bayes
        self.transform = nn.EmbeddingBag(len(chart.vocabulary), ACCUMULATOR, mode='sum')
        self.transform_bias = nn.Parameter(torch.zeros(ACCUMULATOR))
        self.dense1 = nn.Linear(2*ACCUMULATOR + 2*T, width)
        self.belief = nn.Linear(width, T*T) if variant in 'CD' else None
        self.dense2 = nn.Linear(width + T*T, width)
        self.policy = nn.Linear(width, T*A)
        self.value = nn.Linear(width, 1)
        self.cfv = nn.Linear(width, 2*T*(A+1))
        self.regret = nn.Linear(width, T*A) if memory else None
        self.average = nn.Linear(width, T*A) if memory else None
        with torch.no_grad():
            # 'codex': N(0, 0.025^2) as in Codex's NegamixB accumulator (the reference).
            # 'uniform': the original U(0, 0.71) of this module, which saturates the clipped
            # accumulators (kept only for the matched initialisation experiment).
            if init == 'codex':
                nn.init.normal_(self.transform.weight, std=.025)
            elif init == 'uniform':
                nn.init.uniform_(self.transform.weight, 0., 2./np.sqrt(8.))
            else:
                raise ValueError(init)
            self.policy.bias.fill_(.25)
            self.policy.bias.add_(init_bias*torch.randn_like(self.policy.bias))
            for head in (self.regret, self.average):
                if head is not None:
                    head.weight.zero_()
                    head.bias.zero_()
            if bayes and self.belief is not None:
                # As in DeepStack, ReBeL and Student of Games the belief is not learned: with a zero,
                # frozen residual the structured logits are the exact Bayes posterior of the chance
                # prior and the two input ranges at every range pair. (A trainable residual drifts
                # because variant D backpropagates the strategic losses into it.)
                self.belief.weight.zero_()
                self.belief.bias.zero_()
                self.belief.weight.requires_grad_(False)
                self.belief.bias.requires_grad_(False)
        ids, offsets = chart.bag_tensors()
        self.register_buffer('ids', ids, persistent=False)
        self.register_buffer('offsets', offsets, persistent=False)
        self.register_buffer('valid', torch.from_numpy(chart.valid.reshape(len(chart.seat), T*T)), persistent=False)
        self.register_buffer('log_prior', torch.from_numpy(np.log(np.maximum(chart.prior, 1e-300))
                                                           .reshape(len(chart.seat), T*T)), persistent=False)
        self.register_buffer('legal', torch.from_numpy(chart.legal), persistent=False)
        self.double()

    def accumulators(self):
        """Per-observation [acc0, acc1] (N, 512)."""
        acc = self.transform(self.ids, self.offsets) + self.transform_bias
        return clip(acc, self.leak).reshape(-1, 2*ACCUMULATOR)

    def forward(self, ranges, observations=None, exact=None, bags=None):
        bags = self.accumulators() if bags is None else bags
        if observations is not None:
            bags = bags[observations]
        valid = self.valid if observations is None else self.valid[observations]
        n = len(bags)
        first = clip(self.dense1(torch.cat((bags, ranges), dim=1)), self.leak)
        log_b = None
        if self.belief is not None:
            logits = self.belief(first)
            if self.bayes:
                prior = self.log_prior if observations is None else self.log_prior[observations]
                r0, r1 = ranges[:, :self.T], ranges[:, self.T:]
                logits = logits + prior + (torch.log(r0.clamp_min(1e-300))[:, :, None]
                                           + torch.log(r1.clamp_min(1e-300))[:, None, :]).reshape(n, -1)
            log_b = logits.masked_fill(~valid, -torch.inf).log_softmax(1)
        if self.variant == 'D':
            connected = log_b.exp()
        elif self.variant == 'B':
            if exact is None:
                raise ValueError('variant B needs the exact posterior')
            connected = exact.reshape(n, -1)
        else:
            connected = first.new_zeros((n, self.T*self.T))
        x = clip(self.dense2(torch.cat((first, connected), dim=1)), self.leak)

        def per_type(head):
            return None if head is None else head(x).reshape(n, self.T, self.A)

        return Output(per_type(self.policy), self.value(x).ravel(), self.cfv(x).reshape(n, 2, self.T, self.A+1),
                      None if log_b is None else log_b.reshape(n, self.T, self.T),
                      per_type(self.regret), per_type(self.average), first, x)

    @staticmethod
    def probabilities(scores, legal):
        """Regret-matching readout of policy scores: positive part above CUT, legal-normalised."""
        active = (scores - CUT).clamp_min(0)*legal[:, None]
        mass = active.sum(-1, keepdim=True)
        uniform = (legal/legal.sum(1, keepdim=True))[:, None].expand_as(active)
        return torch.where(mass > 0., active/mass.clamp_min(1e-300), uniform)


def policy_scores(chart, p):
    """Score targets whose readout reproduces p exactly (support p > 0, structural zeros below CUT)."""
    return chart.dense(np.where(p > 0., p + CUT, -.03))


@torch.no_grad()
def rollout(chart, net, average=False, exact_beliefs=False):
    """Deploy the network down the public tree: ranges from its own play, learned beliefs.

    Returns behavioural rows, reach, range inputs and predicted joint beliefs.
    With average=True the realisation-average readout (memory head at the zero
    context) is normalised per row instead.
    """
    T, A = chart.types, chart.width
    nobs = len(chart.seat)
    legal = torch.from_numpy(chart.legal)
    bags = net.accumulators()
    if average:
        out = net(torch.zeros((nobs, 2*T), dtype=torch.float64), bags=bags)
        x = out.average.clamp_min(0.)*legal[:, None]
        if getattr(net, 'codec', 'global') == 'root':
            x = x*x              # square-root memory coordinates (Codex PR #55)
        mass = x.sum(-1, keepdim=True)
        uniform = (legal/legal.sum(1, keepdim=True))[:, None].expand_as(x)
        dense = torch.where(mass > 0., x/mass.clamp_min(1e-300), uniform).numpy()
        return chart.rows(dense), None, None, None
    reach = np.ones((nobs, 2, T))
    dense = np.zeros((nobs, T, A))
    inputs = np.zeros((nobs, 2*T))
    predicted = np.zeros((nobs, T, T))
    for group, (valid, prev, move, seat) in zip(chart.levels, chart.transitions):
        reach[valid] = reach[prev]
        reach[valid, seat] *= dense[prev, :, move]
        inputs[group] = chart.ranges(reach[group])
        exact = None
        if net.variant == 'B' or exact_beliefs:
            exact = torch.from_numpy(chart.posterior(reach)[0][group])
        out = net(torch.from_numpy(inputs[group]), observations=torch.from_numpy(group), exact=exact, bags=bags)
        dense[group] = net.probabilities(out.policy, legal[group]).numpy()
        if out.log_belief is not None:
            predicted[group] = out.log_belief.exp().numpy()
    return chart.rows(dense), reach, inputs, predicted


def parameter_count(net):
    return int(sum(p.numel() for p in net.parameters()))


@torch.no_grad()
def inference_costs(chart, net, repeats=200):
    """Seconds per single-observation inference, per batched full-chart inference, and per
    incremental accumulator update (adding one token to a 256-wide accumulator)."""
    T = chart.types
    one = torch.full((1, 2*T), 1./T, dtype=torch.float64)
    obs = torch.tensor([0])
    bags = net.accumulators()
    clock = perf_counter()
    for _ in range(repeats):
        net(one, observations=obs, bags=bags)
    single = (perf_counter() - clock)/repeats
    full = torch.full((len(chart.seat), 2*T), 1./T, dtype=torch.float64)
    clock = perf_counter()
    for _ in range(max(10, repeats//10)):
        net(full, bags=net.accumulators())
    batched = (perf_counter() - clock)/max(10, repeats//10)
    acc = bags[0, :ACCUMULATOR].clone()
    row = net.transform.weight[0]
    clock = perf_counter()
    for _ in range(repeats):
        acc = acc + row
    incremental = (perf_counter() - clock)/repeats
    clock = perf_counter()
    for _ in range(repeats):
        net.accumulators()
    refresh = (perf_counter() - clock)/repeats
    return dict(single=single, batched=batched, batched_rows=len(chart.seat), incremental_update=incremental,
                full_accumulator_refresh=refresh)


@torch.no_grad()
def analytic_fit(net, chart, p, regret, average, targets, coupling_seed=411):
    """Exact finite-chart projection (generalises Codex's `factor_supervised`, PR #49, to T types).

    Two sub-charts share the clipped trunk's linear region. The belief
    sub-chart holds an SVD of the masked log-belief logits (rank <= number
    of observations, so it fits 13-card Kuhn's 169 channels in at most 4
    coordinates). The strategic sub-chart holds an SVD of the concatenated
    policy scores, value, CFVs and regret/average memories. Every head is a
    linear readout of its sub-chart. Beliefs feed layer 2 through a small
    random coupling into the strategic coordinates, compensated in the chart
    on the fitted distribution (Codex's construction). The fit ignores range
    inputs, so it does not generalise across ranges at a fixed public
    history. Returns the total chart rank, or None if it exceeds the width.
    """
    O, T, A = len(chart.seat), chart.types, chart.width
    width = net.dense1.out_features

    def chart_of(y):
        mean = y.mean(0)
        u, s, v = np.linalg.svd(y - mean, full_matrices=False)
        rank = int(np.sum(s > 1e-13*max(1., s[0] if len(s) else 1.)))
        coords = u[:, :rank]*s[:rank]
        scale = np.maximum(np.abs(coords).max(0), 1e-15)/.23
        h = coords/scale + .5
        factors = (v[:rank]*scale[:, None]).T
        return h, factors, mean - .5*factors.sum(1), rank

    heads = [(net.policy, policy_scores(chart, p).reshape(O, -1)), (net.value, targets.value[:, None]),
             (net.cfv, targets.cfv.reshape(O, -1)), (net.regret, chart.dense(regret).reshape(O, -1)),
             (net.average, chart.dense(average).reshape(O, -1))]
    hs, fs, bs, ds = chart_of(np.concatenate([t for _, t in heads], axis=1))
    if net.belief is not None:
        logb = np.where(chart.valid, np.log(np.maximum(targets.joint, 1e-30)), 0.).reshape(O, -1)
        hb, fb, bb, db = chart_of(logb)
    else:
        hb, fb, bb, db = np.zeros((O, 0)), None, None, 0
    if db + ds > width:
        return None
    for param in net.parameters():
        param.zero_()
    path = torch.as_tensor([chart.tokens[2*o][0] for o in range(O)])
    code = np.zeros((O, ACCUMULATOR))
    code[:, :db] = hb
    code[:, db:db+ds] = hs
    if net.variant in 'BD' and ds:
        coupling = np.random.default_rng(coupling_seed).uniform(-.025, .025, (ds, T*T))
        net.dense2.weight[db:db+ds, width:] = torch.as_tensor(coupling)
        code[:, db:db+ds] = hs - targets.joint.reshape(O, -1) @ coupling.T
    net.transform.weight[path] = torch.as_tensor(code)
    net.dense1.weight[:, :width] = torch.eye(width, dtype=torch.float64)
    net.dense2.weight[:, :width] = torch.eye(width, dtype=torch.float64)
    k = 0
    for head, target in heads:
        n = head.out_features
        head.weight[:, db:db+ds] = torch.as_tensor(fs[k:k+n])
        head.bias.copy_(torch.as_tensor(bs[k:k+n]))
        k += n
    if db:
        net.belief.weight[:, :db] = torch.as_tensor(fb)
        net.belief.bias.copy_(torch.as_tensor(bb))
    return db + ds
