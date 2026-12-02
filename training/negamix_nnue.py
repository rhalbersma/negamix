# SPDX-License-Identifier: BSL-1.0
"""NegamixNNUE: one network, three learned playing heads (belief, value, policy).

Reference implementation of the intended Negamix playing architecture for the exhaustive finite-game
experiments, following the specification of the PR #64 revision. FP64, established Gaussian initialization.

Topology (T private types per player, A actions, two perspectives):

    sparse public features --(incremental feature transformation, 256 per perspective)--> 2 x 256
    concatenate -> 512 -> CReLU -> shared linear 512 -> 64 -> CReLU                         (latent h)
    belief head:      h -> 2T, masked normalization per player       -> range factors r0, r1
    joint posterior:  B(i,j) = C(i,j) r0(i) r1(j) / sum C r0 r1   (C: known chance compatibility)
    exact override:   externally supplied ranges replace r0, r1 (then B is rebuilt from them)
    strategic layer:  [h, r0, r1, vec B] -> (64 + 2T + T^2) -> 64 -> CReLU                   (latent z)
    value head:       z -> 2T   conditional continuation values u_i(k), in pot units
    policy head:      z -> 2TA  per player and type, illegal actions masked before normalization

There are no scalar-value, action-CFV, global/local policy, cumulative-regret or realization-average heads.
Strategic optimizer state (PDCFR+ regrets, innovations, realization averages) lives outside the network.

Derived quantities (`derived_values`): the scalar value of the public state for player i is
sum_k marginal_i(k) u_i(k); counterfactual values are m_i^-(k) u_i(k), where the absolute counterfactual
reach mass m_i^- (chance x opponent reach, excluding own reach) is supplied by the strategic solver.

Boundary conventions (documented in docs/negamix-nnue.md):
* zero own reach does not imply zero counterfactual value: u_i(k) is defined, and supervised, whenever the
  counterfactual mass m_i^-(k) > 0, whatever player i's own reach of type k;
* zero counterfactual reach (m_i^-(k) = 0): u_i(k) is undefined and masked from supervision;
* impossible public belief states (sum C r0 r1 = 0): the joint is returned as all zeros together with an
  `impossible` flag, never silently renormalized; such states are masked from belief supervision.
"""

import torch
from torch import nn
import torch.nn.functional as F


def crelu(x):
    return x.clamp(0.0, 1.0)


def masked_softmax(logits, mask, dim=-1):
    """Inactive rows return zero, not NaN."""
    active = mask.any(dim=dim, keepdim=True)
    z = logits.masked_fill(~mask, -torch.inf)
    z = torch.where(active, z, torch.zeros_like(z))
    p = F.softmax(z, dim=dim)
    return torch.where(mask, p, torch.zeros_like(p))


def normalize(x, dim=-1):
    z = x.sum(dim=dim, keepdim=True)
    safe_z = torch.where(z > 0, z, torch.ones_like(z))
    return x / safe_z


class NegamixNNUE(nn.Module):
    """
    Three learned heads:
        belief:  public private-type ranges
        value:   conditional continuation values
        policy:  behavioral strategy
    No learned strategic optimizer state.
    """

    def __init__(self, num_features, num_types, num_actions, accumulator=256, width=64, joint_input=True,
                 independent_chance=False):
        super().__init__()
        T, A = num_types, num_actions
        self.T, self.A = T, A
        # Belief representation (configurable, not game-specific):
        # joint_input       - True: the strategic layer reads [h, r0, r1, vec B] (the #64 reference); False: [h, r0, r1].
        #                     B = C * r0 r1^T / sum is reconstructible from C and the factors in every game, so the
        #                     dense joint input is an inductive bias, not additional information.
        # independent_chance - the compatibility factorizes, C = c0 (x) c1 (no card removal, e.g. LD6): the exact
        #                     joint is then b0 (x) b1 and is formed only when requested; the belief loss uses the
        #                     exact KL decomposition over the factors (no T^2 tensor in training).
        self.joint_input = joint_input
        self.independent_chance = independent_chance
        self.transform = nn.EmbeddingBag(num_features, accumulator, mode='sum',
                                         include_last_offset=True)              # incremental accumulators (NegamixB)
        self.transform_bias = nn.Parameter(torch.zeros(accumulator))
        self.shared = nn.Linear(2*accumulator, width)
        self.belief = nn.Linear(width, 2*T)
        self.strategic = nn.Linear(width + 2*T + (T*T if joint_input else 0), width)
        self.value = nn.Linear(width, 2*T)
        self.policy = nn.Linear(width, 2*T*A)

    def initialize(self, seed):
        """Established Gaussian initialization (Codex's make_net): N(0, 0.025^2), +0.08 on the clipped layers'
        biases, +0.25 on the policy bias. Uses its own seeded generator."""
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.empty_like(p).normal_(0., .025, generator=gen))
            for b in (self.transform_bias, self.shared.bias, self.strategic.bias):
                b.add_(.08)
            self.policy.bias.add_(.25)
        return self

    def accumulators(self, features):
        """Two perspective accumulators per public state, concatenated: [N, 512] after CReLU."""
        acc = self.transform(features.indices, features.offsets) + self.transform_bias
        return crelu(acc.reshape(-1, 2*acc.shape[-1]))

    def forward(self, features, compatibility, type_mask, legal, ranges=None, need_joint=True):
        """
        features:      public sparse features (two perspective bags per public state)
        compatibility: [N, T, T] chance compatibility C_h (absolute chance mass of each deal)
        type_mask:     [N, 2, T] types of each player compatible with the public state
        legal:         [N, A] legal actions at the public state
        ranges:        optional [N, 2, T] exact range factors (override); normalized here per player
        """
        h = crelu(self.shared(self.accumulators(features)))
        logits = self.belief(h).reshape(-1, 2, self.T)
        learned = masked_softmax(logits, type_mask)
        r = learned if ranges is None else normalize(ranges*type_mask)
        factors = None
        if not self.independent_chance:
            mass = compatibility*r[:, 0, :, None]*r[:, 1, None, :]
            total = mass.sum(dim=(1, 2), keepdim=True)
            impossible = (total <= 0).reshape(-1)
            joint = mass/torch.where(total > 0, total, torch.ones_like(total))
        else:
            # independent private chance: C = c0 (x) c1 / sum C, so B = b0 (x) b1 with b_s = normalize(c_s * r_s);
            # the joint is formed only when requested (evaluation), the belief loss uses the factors exactly
            c0, c1 = compatibility if isinstance(compatibility, tuple) else (compatibility.sum(dim=2),
                                                                            compatibility.sum(dim=1))
            m0, m1 = c0*r[:, 0], c1*r[:, 1]
            t0, t1 = m0.sum(dim=1, keepdim=True), m1.sum(dim=1, keepdim=True)
            impossible = ((t0 <= 0) | (t1 <= 0)).reshape(-1)
            b0 = m0/torch.where(t0 > 0, t0, torch.ones_like(t0))
            b1 = m1/torch.where(t1 > 0, t1, torch.ones_like(t1))
            b0 = torch.where(impossible[:, None], torch.zeros_like(b0), b0)
            b1 = torch.where(impossible[:, None], torch.zeros_like(b1), b1)
            factors = (b0, b1)
            joint = b0[:, :, None]*b1[:, None, :] if (need_joint or self.joint_input) else None
        parts = (h, r.flatten(1), joint.flatten(1)) if self.joint_input else (h, r.flatten(1))
        z = crelu(self.strategic(torch.cat(parts, dim=1)))
        values = self.value(z).reshape(-1, 2, self.T)
        policy_logits = self.policy(z).reshape(-1, 2, self.T, self.A)
        action_mask = legal[:, None, None, :].expand_as(policy_logits)
        return dict(ranges=r, learned_ranges=learned, joint=joint, factors=factors, impossible=impossible, values=values,
                    policy=masked_softmax(policy_logits, action_mask), policy_logits=policy_logits, latent=h,
                    strategic_latent=z)


def derived_values(values, joint, cf_mass):
    """
    values:  [N, 2, T], conditional values
    joint:   [N, T, T], normalized public belief
    cf_mass: [N, 2, T], absolute CF reach mass
    cf_mass must come from the strategic solver.
    """
    marginals = torch.stack((joint.sum(dim=2), joint.sum(dim=1)), dim=1)
    scalar = (marginals*values).sum(dim=-1)
    cfv = cf_mass*values
    return scalar, cfv


def distribution_kl(target, prediction):
    """KL(target || prediction). Zero target entries contribute zero."""
    tiny = torch.finfo(prediction.dtype).tiny
    return (torch.xlogy(target, target) - target*prediction.clamp_min(tiny).log()).sum(dim=-1)


def weighted_mean(x, weight):
    z = weight.sum()
    safe_z = torch.where(z > 0, z, torch.ones_like(z))
    return (x*weight).sum()/safe_z


def relative_logit_loss(policy_logits, target_log, row_weight, delta=1.0):
    """Shift-invariant supervision of relative log-probabilities.

    For each supervised row (state, acting player, type) let S be the legal actions whose target probability is
    strictly positive (finite log target). Exact zeros (-inf) and illegal actions are masked: no finite target is
    invented for them. With c(x) = x - mean_S x the loss compares centered logits with centered target
    log-probabilities, which equals comparing log-probability ratios and is invariant to additive logit shifts
    (logits and log-softmax give the same value). Rows with |S| < 2 carry no relative information.

    Normalization: Huber (delta = 1 nat, the value-loss convention), averaged over valid (row, action) pairs, so a
    single nat of relative log-probability error costs about as much as one unit of the other losses, and the
    gradient of a far-off rare-action logit is bounded instead of growing with the error (log ratios of 40 nats
    occur in Leduc's teacher)."""
    valid = torch.isfinite(target_log) & (row_weight[..., None] > 0)
    count = valid.sum(dim=-1, keepdim=True)
    usable = valid & (count >= 2)
    n = count.clamp_min(1)
    z = torch.where(usable, policy_logits, torch.zeros_like(policy_logits))
    t = torch.where(usable, target_log, torch.zeros_like(policy_logits))
    cz = z - z.sum(dim=-1, keepdim=True)/n
    ct = t - t.sum(dim=-1, keepdim=True)/n
    err = F.huber_loss(cz, ct, reduction='none', delta=delta)
    pairs = usable.sum()
    return torch.where(usable, err, torch.zeros_like(err)).sum()/pairs.clamp_min(1)


def playing_loss(out, target_belief, target_values, target_policy, belief_weight, value_weight, policy_weight,
                 lambdas=(1.0, 1.0, 1.0), huber_delta=1.0, target_factors=None):
    """Three primary losses, each normalized over its valid targets.

    belief:  KL(exact joint || predicted joint) per public state; belief_weight masks impossible/undefined
             states. With sampled deals the target is one-hot and this is the deal's negative log-likelihood.
    value:   Huber on conditional continuation values; value_weight masks zero counterfactual reach.
    policy:  KL(target strategy || policy) per (public state, acting player, type); policy_weight selects the
             acting player's valid rows, including types of zero own reach.
    """
    if out.get('factors') is not None and (target_factors is not None or out.get('joint') is None):
        # product posterior (independent private chance): KL(b0 x b1 || p0 x p1) = KL(b0 || p0) + KL(b1 || p1);
        # exact, without forming the joint. Summed, not averaged, so the belief-loss weight is unchanged.
        b0, b1 = out['factors']
        if target_factors is not None:
            t0, t1 = target_factors[:, 0], target_factors[:, 1]
        else:
            t0, t1 = target_belief.sum(dim=2), target_belief.sum(dim=1)
        belief_kl = distribution_kl(t0, b0) + distribution_kl(t1, b1)
    else:
        belief_kl = distribution_kl(target_belief.flatten(1), out['joint'].flatten(1))
    belief = weighted_mean(belief_kl, belief_weight)
    value_error = F.huber_loss(out['values'], target_values, reduction='none', delta=huber_delta)
    value = weighted_mean(value_error, value_weight)
    policy_kl = distribution_kl(target_policy, out['policy'])
    policy = weighted_mean(policy_kl, policy_weight)
    lb, lv, lp = lambdas
    terms = dict(belief=belief, value=value, policy=policy)
    return lb*belief + lv*value + lp*policy, terms
