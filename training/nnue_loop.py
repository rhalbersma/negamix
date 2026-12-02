# SPDX-License-Identifier: BSL-1.0
"""Training the three-headed NegamixNNUE in the exhaustive Q3 loop: phases A-D.

Strategic computation stays exact and external (PDCFR+ regrets, innovations, realization averages in the
four-quadrant scaffolding of PR #61-#63). The playing network learns belief, conditional continuation values
and policy at canonical belief contexts.

Phases (`--phase`):
  A  stationary supervised learning on a frozen exact teacher (a Q1 PDCFR+ checkpoint's realization average);
  B  sequential distillation: a continuing exact PDCFR+ teacher from the uniform start, independent of every
     network; after each 17-round batch the playing network fits the new snapshot (weights and persistent
     Adam moments carried forward);
  C  closed loop: as in Codex's Q3-C, the separate policy-only proposal network (the #63 recipe) supplies the
     behaviour at each batch boundary and fits the post-batch proposal; the playing network fits the
     realization-average snapshot and is deployed. The proposal network has its own parameters, so measured
     interference is among the playing heads only;
  D  as C, but the strategic layer reads the learned ranges instead of the exact override, in training and
     deployment;
  E  as D, but without the separate proposal network: the behaviour that PDCFR+ receives at each batch boundary
     is the playing network's own policy head under its learned beliefs (untrembled, as the proposal network's
     was). The snapshot behind every phase-E target is therefore the post-batch PDCFR+ current iterate
     (state[0], the proposal the separate network used to fit), not the realization average; the deployed policy
     is the policy head itself (last iterate). The exact realization average and current iterate stay in the
     external memory and are evaluated as references (`exact_average`, `exact_current`).

Forks (`--fork CHECKPOINT`, D1-D3 of the fitting-lag isolation): continue a checkpoint bitwise (strategic arrays,
both networks, all Adam moments) under a changed Setup: more fits (D1), `--freeze-teacher` (D2) or
`--playing-steps 256` (D3). `fit` counts fits, `rounds` strategic rounds, `schedule_rounds` the round count that
drives the learning-rate schedule, `adam_steps` the playing network's cumulative Adam steps (fitting work).

Strategy snapshot behind every target: in all phases the belief, value and policy targets come from one
snapshot, the exact realization-average policy sigma-bar after the batch (A: the frozen teacher's
sigma-bar). Belief target = exact Bayesian posterior and range factors induced by sigma-bar; value target =
conditional continuation values of each player's types when both follow sigma-bar; policy target =
sigma-bar's rows. Targets and belief contexts are frozen during each fit.

Belief contexts for global play of the single policy head, all three always reported:
  teacher-conditioned (`teacher_conditioned`, = `deployed_snapshot`): the exact Bayesian ranges of the strategic
      snapshot, supplied by the exact scaffolding and identical to the training contexts. This measures
      representational quality given the teacher's beliefs, NOT autonomous deployment;
  autonomous, own-strategy (`autonomous_own`): exact ranges propagated level by level from the network's own
      policy. Discontinuous where the snapshot has exactly zero reach and the softmax policy tiny positive reach;
  autonomous, learned (`autonomous_learned`): the belief head's ranges.
`deployed` is the context the phase optimizes (teacher-conditioned in A-C, learned in D). Autonomous Bayesian
equilibrium learning is established only when both autonomous contexts reach acceptable exploitability.
`belief_*_own` compares the learned belief with the posterior of the `deployed` policy (in A-C thus the
teacher-conditioned one); `belief_*_selfinduced_{own,learned}` compares it with the posterior induced by each
autonomous policy.
"""

from argparse import ArgumentParser
import copy
from dataclasses import asdict, dataclass, replace
import gzip
import json
from math import cos, pi
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.special import logsumexp
import torch

from closed_loop_cfr import ClosedLoop, Experiment, distance
from generic_neural_tree import policy
from logspace import log_inputs, log_posterior, log_ranges, safe_log
from negamix_nnue import NegamixNNUE, derived_values, distribution_kl, playing_loss, relative_logit_loss
from perturbation import Perturbation, action_values

RECIPES = {'equal': (1., 1., 1.), 'policy': (0., 0., 1.), 'sog': (1., 1., .01), 'policy10': (1., 1., 10.)}


@dataclass(frozen=True)
class Setup:
    phase: str                  # 'A', 'B', 'C', 'D'
    recipe: str = 'equal'       # loss weights (belief, value, policy)
    stop_belief_gradient: bool = False   # diagnostic only: detach learned ranges before the strategic layer
    tremble: float = 0.         # controlled trembling hand: uniform tremble eps over legal actions, shared by the
                                # belief/value targets and contexts (posterior of the trembled snapshot) and by
                                # every deployment; policy targets stay the untrembled snapshot rows
    playing_steps: int = 128    # Adam steps per fit of the playing network (D3 fork: 256)
    freeze_teacher: bool = False   # D2 fork: the strategic state stops; the playing network keeps fitting the frozen
                                   # snapshot with the continuing learning-rate schedule
    target: str = ''            # strategy snapshot behind every target: 'average' (realization average sigma-bar)
                                # or 'current' (post-batch PDCFR+ iterate p); '' = phase default (E current, else
                                # average)
    proposal: str = ''          # behaviour p supplied to PDCFR+ at each batch boundary: 'exact' (none supplied: the
                                # optimizer keeps its own p), 'net' (separate policy-only proposal network fitted to
                                # p), 'playing' (the playing network's policy head, learned beliefs, untrembled);
                                # '' = phase default (B exact, C/D net, E playing)

    perturbation: str = 'uniform'   # 'uniform' (eps tremble) or 'quantal' ((1-eps) sigma + eps softmax(Q/tau))
    tau: float = 0.             # quantal temperature, in units of the game's maximum payoff
    logspace: bool = False      # beliefs, ranges and own-strategy propagation computed in log space
    relative_logit: float = 0.  # weight of the shift-invariant centered log-probability loss (0: off)
    q_source: str = 'self'      # quantal action values for the autonomous contexts: 'self' (exact evaluation of
                                # the network's own learned-belief policy) or 'oracle' (frozen teacher; labelled)

    belief_input: str = 'joint'  # strategic-layer belief input: 'joint' ([h, r0, r1, vec B]; the frozen #64
                                # reference) or 'factors' ([h, r0, r1]); B stays the exact joint for supervision

    def perturbation_(self):
        return Perturbation(self.perturbation, self.tremble, self.tau)

    def classic(self):
        """True when the PR #64 code path applies bitwise (uniform tremble in probability space)."""
        return self.perturbation == 'uniform' and not self.logspace

    def target_kind(self):
        return self.target or ('current' if self.phase == 'E' else 'average')

    def proposal_kind(self):
        return self.proposal or {'B': 'exact', 'C': 'net', 'D': 'net', 'E': 'playing'}.get(self.phase, 'exact')


def tremble(game, sigma, eps):
    """(1 - eps) sigma + eps uniform(legal). eps = 0 returns sigma itself (bitwise unchanged)."""
    if eps == 0:
        return sigma
    legal = game.legal[game.row_obs][:, :sigma.shape[1]].astype(sigma.dtype)
    return (1. - eps)*sigma + eps*legal/legal.sum(1, keepdims=True)


def snapshot_targets(game, sigma, eps=0., setup=None):
    """Targets of the strategy snapshot sigma-bar: beliefs, contexts and values of the perturbed snapshot,
    policy targets the unperturbed rows (the network predicts sigma-bar; the perturbation is applied externally,
    once, at deployment and in the belief/value targets).

    Quantal perturbations use the snapshot's own exact action values (the teacher's), which are also the oracle
    values for the teacher-conditioned context."""
    if setup is None or setup.classic():
        targets = Targets(game, tremble(game, sigma, eps))
        targets.policy_target = sigma
        targets.action_values = None
        return targets
    perturb = setup.perturbation_()
    values = action_values(game, sigma) if perturb.kind == 'quantal' else None
    log_sigma = perturb.log_apply(game, safe_log(sigma), values)
    targets = Targets(game, np.exp(log_sigma), log_sigma=log_sigma, logspace=setup.logspace)
    targets.policy_target = sigma
    targets.action_values = values
    return targets


class Targets:
    """Exact quantities of one strategy snapshot (materialized game)."""

    def __init__(self, game, sigma, log_sigma=None, logspace=False):
        C = game.channels
        self.type_mask = np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1)     # [N, 2, T]
        self._joint, self.factors = None, None
        if getattr(game, 'independent_chance', False):
            # product posterior: exact factors b_s = normalize(c_s * reach_s); no T^2 tensor (joint is lazy).
            # In log space the reaches are accumulated additively and each factor is normalized with log-sum-exp.
            if logspace:
                log_sigma = safe_log(sigma) if log_sigma is None else log_sigma
                self.log_reach = log_inputs(game, log_sigma)
                reach = np.exp(self.log_reach)
                factors = []
                for side, c in enumerate(game.chance_factors):
                    lm = safe_log(c) + self.log_reach[:, side]
                    lz = logsumexp(lm, axis=1, keepdims=True)
                    ok = np.isfinite(lz)
                    lb = np.where(ok, lm - np.where(ok, lz, 0.), -np.inf)
                    factors.append((np.exp(lb), ok[:, 0]))
                (b0, p0), (b1, p1) = factors
                self.possible = p0 & p1
                b0, b1 = np.where(self.possible[:, None], b0, 0.), np.where(self.possible[:, None], b1, 0.)
                lr, self.range_defined = log_ranges(game, self.log_reach)
                self.ranges = np.exp(lr)
            else:
                reach = game.inputs(sigma)
                b0, b1, self.possible = game.posterior_factors(reach)
                own = reach*self.type_mask
                own_total = own.sum(-1, keepdims=True)
                self.ranges = np.divide(own, own_total, out=np.zeros_like(own), where=own_total > 0)
                self.range_defined = (own_total[..., 0] > 0)
                self.log_reach = safe_log(reach)
            self.factors = (b0, b1)
            t = game.targets(sigma, reach)
        elif logspace:
            log_sigma = safe_log(sigma) if log_sigma is None else log_sigma
            self.log_reach = log_inputs(game, log_sigma)
            reach = np.exp(self.log_reach)
            joint, log_z, self.log_joint = log_posterior(game, self.log_reach)
            lr, self.range_defined = log_ranges(game, self.log_reach)
            self.ranges = np.exp(lr)
            self.possible = np.isfinite(log_z)
            self._joint = joint
            t = game.targets(sigma, reach)
        else:
            reach = game.inputs(sigma)
            joint, total = game.posterior(reach)
            t = game.targets(sigma, reach)
            own = reach*self.type_mask
            own_total = own.sum(-1, keepdims=True)
            self.ranges = np.divide(own, own_total, out=np.zeros_like(own), where=own_total > 0)
            self.range_defined = (own_total[..., 0] > 0)                                      # [N, 2]
            self.possible = total > 0
            self._joint = np.where(self.possible[:, None], joint, 0.).reshape(-1, C, C)
            self.log_reach = safe_log(reach)
        self.values = t.conditional[..., 0]                                                   # [N, 2, T]
        self.cf_mass = t.opponent_mass                                                        # [N, 2, T]
        self.cfv = t.cfv[..., 0]                                                              # [N, 2, T]
        self.value_mask = self.type_mask & (self.cf_mass > 0)
        if game.matrix:
            for s in (0, 1):            # matrix encoding: the waiting seat's value is undefined at its observation
                self.value_mask[game.seat != s, s] = False
        self.scalar = t.value
        self.sigma = sigma
        self.policy_target = sigma

    @property
    def joint(self):
        """Exact joint public belief [N, T, T]; built lazily (diagnostics) for product posteriors."""
        if self._joint is None and self.factors is not None:
            b0, b1 = self.factors
            self._joint = b0[:, :, None]*b1[:, None, :]
        return self._joint

    def tensors(self, game):
        C, A = game.channels, game.width
        N = len(game.seat)
        policy_target = np.zeros((N, 2, C, A))
        policy_weight = np.zeros((N, 2, C))
        policy_target[game.row_obs, game.seat[game.row_obs], game.row_rank] = self.policy_target
        policy_weight[game.row_obs, game.seat[game.row_obs], game.row_rank] = 1.      # every row, even zero reach
        policy_log = np.full((N, 2, C, A), -np.inf)                 # exact zeros and illegal actions: -inf, masked
        policy_log[game.row_obs, game.seat[game.row_obs], game.row_rank] = safe_log(self.policy_target)
        if self.factors is not None:            # training tensors of a product posterior: no T^2 storage
            compatibility = tuple(torch.from_numpy(x) for x in game.chance_factors)
            belief, factors = None, torch.from_numpy(np.stack(self.factors, axis=1))     # [N, 2, T]
        else:
            compatibility, belief, factors = torch.from_numpy(game.chance), torch.from_numpy(self.joint), None
        return dict(compatibility=compatibility, type_mask=torch.from_numpy(self.type_mask),
                    legal=torch.from_numpy(game.legal), ranges=torch.from_numpy(self.ranges),
                    joint=belief, belief_factors=factors, belief_weight=torch.from_numpy(self.possible.astype(float)),
                    values=torch.from_numpy(self.values), value_weight=torch.from_numpy(self.value_mask.astype(float)),
                    policy=torch.from_numpy(policy_target), policy_weight=torch.from_numpy(policy_weight),
                    policy_log=torch.from_numpy(policy_log),
                    cf_mass=torch.from_numpy(self.cf_mass))


class PlayingFitter:
    """Persistent-Adam fitting of the playing network with Codex's 128-step sparse recipe."""

    def __init__(self, game, net, setup):
        self.game, self.net, self.setup = game, net, setup
        self.full = self.sparse = None
        token_mask = torch.zeros_like(net.transform.weight[:, :1])
        token_mask[torch.from_numpy(game.tokens.ravel())] = 1.
        self.token_mask = token_mask
        self.adam_steps = 0
        self.seconds = 0.

    def forward(self, tensors):
        ranges = None if self.setup.phase in ('D', 'E') else tensors['ranges']
        out = self.net(self.game.features, tensors['compatibility'], tensors['type_mask'], tensors['legal'], ranges,
                       need_joint=False)
        if self.setup.stop_belief_gradient and ranges is None:
            out = self.net(self.game.features, tensors['compatibility'], tensors['type_mask'], tensors['legal'],
                           out['learned_ranges'].detach())
            learned = self.net(self.game.features, tensors['compatibility'], tensors['type_mask'], tensors['legal'])
            out['joint'] = learned['joint']
        return out

    def losses(self, tensors):
        out = self.forward(tensors)
        if self.setup.phase not in ('D', 'E'):
            # belief head supervised through its own (learned) joint even when the exact override is consumed
            learned = self.net(self.game.features, tensors['compatibility'], tensors['type_mask'], tensors['legal'],
                               need_joint=False)
            out = dict(out, joint=learned['joint'], factors=learned['factors'], learned_ranges=learned['learned_ranges'])
        total, terms = playing_loss(out, tensors['joint'], tensors['values'], tensors['policy'],
                                    tensors['belief_weight'], tensors['value_weight'], tensors['policy_weight'],
                                    lambdas=RECIPES[self.setup.recipe], target_factors=tensors.get('belief_factors'))
        if self.setup.relative_logit:
            rel = relative_logit_loss(out['policy_logits'], tensors['policy_log'], tensors['policy_weight'])
            total = total + self.setup.relative_logit*rel
            terms = dict(terms, relative=rel)
        return total, terms, out

    def fit(self, tensors, rounds, steps=128):
        start = perf_counter()
        net = self.net
        lr = 1e-3*(1. + rounds/16.)**-.5
        if self.full is None:
            self.full = torch.optim.Adam(net.parameters(), lr=lr)
            self.sparse = torch.optim.Adam([net.transform.weight], lr=.3*lr)
        joint = steps // 2
        before = {n: p.detach().clone() for n, p in net.named_parameters()}
        adam = self.full
        for k in range(steps):
            if k == joint:
                net.requires_grad_(False)
                net.transform.weight.requires_grad_(True)
                adam = self.sparse
            if k < joint:
                scale, phase = lr, k/max(1, joint - 1)
            else:
                scale, phase = .3*lr, (k - joint)/max(1, steps - joint - 1)
            adam.param_groups[0]['lr'] = scale*.5*(1 + cos(pi*phase))
            adam.zero_grad(set_to_none=True)
            total, _, _ = self.losses(tensors)
            total.backward()
            if k >= joint:
                net.transform.weight.grad.mul_(self.token_mask)
            adam.step()
        net.requires_grad_(True)
        self.adam_steps += steps
        self.seconds += perf_counter() - start
        groups = dict(transform=('transform.weight', 'transform_bias'), shared=('shared.weight', 'shared.bias'),
                      belief=('belief.weight', 'belief.bias'), strategic=('strategic.weight', 'strategic.bias'),
                      value=('value.weight', 'value.bias'), policy=('policy.weight', 'policy.bias'))
        return {g: float(torch.sqrt(sum(((dict(net.named_parameters())[n].detach() - before[n])**2).sum()
                                        for n in names))) for g, names in groups.items()}

    def interference(self, tensors):
        """Per-head gradients (unit and recipe-weighted norms, pairwise cosines) on the shared trunk and on the
        strategic layer shared by value and policy."""
        _, terms, _ = self.losses(tensors)
        net = self.net
        parts = dict(trunk=[net.transform.weight, net.transform_bias, net.shared.weight, net.shared.bias],
                     strategic=[net.strategic.weight, net.strategic.bias])
        weights = dict(zip(('belief', 'value', 'policy'), RECIPES[self.setup.recipe]), relative=self.setup.relative_logit)
        result = dict(loss={k: float(v.detach()) for k, v in terms.items()})
        for part, params in parts.items():
            grads = {}
            for name, loss in terms.items():
                g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
                if all(x is None for x in g):
                    continue
                grads[name] = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1)
                                         for x, p in zip(g, params)])
            names = sorted(grads)
            cosine = {}
            for i, a in enumerate(names):
                for b in names[i+1:]:
                    na, nb = grads[a].norm(), grads[b].norm()
                    cosine[f'{a}|{b}'] = float(grads[a] @ grads[b]/(na*nb)) if na > 0 and nb > 0 else 0.
            result[part] = dict(cosine=cosine, grad_norm={k: float(v.norm()) for k, v in grads.items()},
                                weighted_grad_norm={k: float(weights[k]*v.norm()) for k, v in grads.items()})
        return result


def network_log_policy(game, out):
    """Untrembled log-policy rows of the policy head (log-softmax of the masked logits; illegal -inf)."""
    logits = out['policy_logits']
    legal = torch.from_numpy(game.legal)[:, None, None, :].expand_as(logits)
    logp = torch.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=-1)
    rows = (game.row_obs, game.seat[game.row_obs], game.row_rank)
    return logp.numpy()[rows]


@torch.no_grad()
def deployed_policy_log(game, net, mode, setup, snapshot_ranges=None, values=None):
    """`deployed_policy` for quantal perturbations and log-space inference: the perturbation is applied to the
    policy head's log-policy with log-add-exp; in the 'own' context the exact log reach of the network's
    perturbed policy is accumulated additively and normalized with log-sum-exp. Returns (perturbed policy rows,
    out) with out['log_policy_rows'] (untrembled head) and out['log_perturbed_rows'] for the whole game.
    `values`: quantal action values (rows) used for this context's perturbation."""
    perturb = setup.perturbation_()
    compat = torch.from_numpy(game.chance)
    type_mask = torch.from_numpy(np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1))
    legal = torch.from_numpy(game.legal)
    if mode in ('learned', 'snapshot'):
        out = net(game.features, compat, type_mask, legal, None if mode == 'learned' else snapshot_ranges)
        logp = network_log_policy(game, out)
        logq = perturb.log_apply(game, logp, values)
        out = dict(out, log_policy_rows=logp, log_perturbed_rows=logq)
        return np.exp(logq), out
    A = game.width
    legal_rows = game.legal[game.row_obs][:, :A]
    logp = np.where(legal_rows, -np.log(legal_rows.sum(1, keepdims=True)), -np.inf)
    logq = logp.copy()
    out = None
    for group in game.levels:
        if setup.logspace:
            lr, _ = log_ranges(game, log_inputs(game, logq))
            ranges = np.exp(lr)
        else:
            reach = game.inputs(np.exp(logq))*type_mask.numpy()
            tot = reach.sum(-1, keepdims=True)
            ranges = np.divide(reach, tot, out=np.zeros_like(reach), where=tot > 0)
        out = net(game.features, compat, type_mask, legal, torch.from_numpy(ranges))
        head = network_log_policy(game, out)
        perturbed = perturb.log_apply(game, head, values)
        sel = np.isin(game.row_obs, group)
        logp[sel], logq[sel] = head[sel], perturbed[sel]
    out = dict(out, log_policy_rows=logp, log_perturbed_rows=logq)
    return np.exp(logq), out


@torch.no_grad()
def deployed_policy(game, net, mode, snapshot_ranges=None, eps=0.):
    """Global play of the single policy head under a belief context:
    'snapshot' - teacher-conditioned: exact Bayesian ranges of the strategic snapshot (trained context of
                 phases A-C; requires the exact scaffolding, so not autonomous deployment);
    'own'      - autonomous: exact ranges propagated from the network's own policy, level by level ( discontinuous where the snapshot has exactly zero reach but the softmax policy has
                 tiny positive reach, since normalizing tiny reach yields contexts never seen in training);
    'learned'  - autonomous: the belief head's ranges (trained context of phase D)."""
    C, A = game.channels, game.width
    compat = torch.from_numpy(game.chance)
    type_mask = torch.from_numpy(np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1))
    legal = torch.from_numpy(game.legal)
    rows = (game.row_obs, game.seat[game.row_obs], game.row_rank)
    if mode == 'learned':
        out = net(game.features, compat, type_mask, legal)
        return tremble(game, out['policy'].numpy()[rows], eps), out
    if mode == 'snapshot':
        out = net(game.features, compat, type_mask, legal, snapshot_ranges)
        return tremble(game, out['policy'].numpy()[rows], eps), out
    counts = game.game.counts
    p = np.zeros((len(counts), A))
    for i, n in enumerate(counts):
        p[i, :n] = 1./n
    out = None
    for group in game.levels:
        reach = game.inputs(p)*type_mask.numpy()
        tot = reach.sum(-1, keepdims=True)
        ranges = torch.from_numpy(np.divide(reach, tot, out=np.zeros_like(reach), where=tot > 0))
        out = net(game.features, compat, type_mask, legal, ranges)
        dense = tremble(game, out['policy'].numpy()[rows], eps)
        sel = np.isin(game.row_obs, group)
        p[sel] = dense[sel]
    return p, out


class NNUELoop(ClosedLoop):
    """Q3 scaffolding (exact PDCFR+ memory, policy-only proposal network) with a NegamixNNUE playing network."""

    def __init__(self, cfg, setup, chart=None):
        super().__init__(cfg, chart)
        self.setup = setup
        if cfg.topology.startswith('cpp-'):
            # compiled public tables and exact targets (cpp/), bitwise equal to the Python benchmarks
            from cpp_backend import CppBenchmark
            self.game = CppBenchmark(cfg.game, chart, cfg.topology)
        elif cfg.game == 'ld6':
            if cfg.topology != 'materialized':
                raise NotImplementedError('three-headed LD6 is materialized (Q3) only for now')
            from ld6_benchmark import LD6Benchmark
            self.game = LD6Benchmark()
        elif cfg.topology != 'materialized':
            # Q4: exact belief/value targets from the rules engine, bitwise equal to the materialized ones
            from procedural_benchmark import ProceduralBenchmark
            self.game = ProceduralBenchmark(cfg.game, chart)
        game = self.game
        self.average_net = None                    # the playing network replaces the deployed policy-only net
        self.playing = NegamixNNUE(len(game.features.vocabulary), game.channels, game.width,
                                   joint_input=setup.belief_input == 'joint',
                                   independent_chance=getattr(game, 'independent_chance', False)).double()
        self.playing.initialize(30_000 + cfg.seed)
        self.fitter = PlayingFitter(game, self.playing, setup)
        self.last_update = {}
        if setup.proposal_kind() != 'net':
            self.current_net = None                # exact: the teacher is independent of every network;
                                                   # playing: the playing network's policy head is the proposal
        self.fits_done = 0
        self.schedule_rounds = 0

    def snapshot_policy(self):
        """Strategy snapshot behind every target: the realization average (A-D) or the post-batch current
        iterate (E)."""
        if self.setup.target_kind() == 'current':
            return self.state[0].copy()
        return policy(self.state[2], self.game.game.counts)

    def update(self):
        self.fits_done += 1
        self.schedule_rounds += self.cfg.batch
        if self.setup.freeze_teacher:
            if getattr(self, 'snapshot', None) is None:
                self.snapshot = snapshot_targets(self.game, self.snapshot_policy(), self.setup.tremble, self.setup)
            self.last_update = self.fitter.fit(self.snapshot.tensors(self.game), self.schedule_rounds,
                                               self.setup.playing_steps)
            return
        kind = self.setup.proposal_kind()
        own_iterate = self.state[0].copy()             # the optimizer's own p = f(regrets, innovation)
        if kind == 'net':
            self.state[0][:] = self.read(self.current_net)
            self.neural_batches += 1
        elif kind == 'playing':
            self.state[0][:] = deployed_policy(self.game, self.playing, 'learned')[0]
            self.neural_batches += 1
        tv = .5*np.abs(self.state[0] - own_iterate).sum(1)
        self.proposal_error = dict(proposal_tv_mean=float(tv.mean()), proposal_tv_max=float(tv.max()))
        end = self.rounds + self.cfg.batch
        start = perf_counter()
        self.backend.advance(self.state, self.rounds, end)
        self.training_seconds += perf_counter() - start
        self.training_passes += self.backend.passes_per_round*self.cfg.batch
        self.rounds = end
        if kind == 'net':
            ClosedLoop.fit(self, self.current_net, self.state[0], 'current')
        previous = getattr(self, 'snapshot', None)
        snapshot = snapshot_targets(self.game, self.snapshot_policy(), self.setup.tremble, self.setup)
        if previous is not None:
            drift = .5*np.abs(snapshot.policy_target - previous.policy_target).sum(1)
            self.proposal_error.update(target_drift_tv_mean=float(drift.mean()), target_drift_tv_max=float(drift.max()))
        self.last_update = self.fitter.fit(snapshot.tensors(self.game), self.schedule_rounds,
                                           self.setup.playing_steps)
        self.snapshot = snapshot

    def metrics(self, interference=False):
        return measure(self, interference)

    def save(self, path, row):
        temp = path.with_suffix('.tmp')
        with gzip.open(temp, 'wb', compresslevel=3) as s:
            torch.save(dict(cfg=asdict(self.cfg), setup=asdict(self.setup), state=self.state,
                            current=None if self.current_net is None else self.current_net.state_dict(),
                            playing=self.playing.state_dict(),
                            optimizers={label: {k: o.state_dict() for k, o in pair.items()}
                                        for label, pair in self.optimizers.items()},
                            playing_optimizers=None if self.fitter.full is None else
                            dict(full=self.fitter.full.state_dict(), sparse=self.fitter.sparse.state_dict()),
                            progress=row, adam_playing=self.fitter.adam_steps, fits_done=self.fits_done,
                            schedule_rounds=self.schedule_rounds), s)
        temp.replace(path)

    def restore(self, path, fork=False, switch_topology=False):
        """Resume (identical configuration) or fork (same Experiment, changed Setup; the fork keeps everything
        the checkpoint holds that the new Setup uses)."""
        with gzip.open(path, 'rb') as s:
            data = torch.load(s, weights_only=False)
        saved = Experiment(**data['cfg'])
        if switch_topology:                        # Q3 <-> Q4: identical state, other topology backend
            saved = replace(saved, topology=self.cfg.topology)
        if saved != self.cfg or (not fork and Setup(**data['setup']) != self.setup):
            raise ValueError('resume configuration differs')
        self.state = data['state']
        if self.current_net is not None and data['current'] is not None:
            self.current_net.load_state_dict(data['current'])
            for label, pair in data['optimizers'].items():
                self.optimizers[label] = dict(full=torch.optim.Adam(self.current_net.parameters()),
                                              sparse=torch.optim.Adam([self.current_net.transform.weight]))
                for k, o in self.optimizers[label].items():
                    o.load_state_dict(pair[k])
        self.playing.load_state_dict(data['playing'])
        if data['playing_optimizers'] is not None:
            self.fitter.full = torch.optim.Adam(self.playing.parameters())
            self.fitter.sparse = torch.optim.Adam([self.playing.transform.weight])
            self.fitter.full.load_state_dict(data['playing_optimizers']['full'])
            self.fitter.sparse.load_state_dict(data['playing_optimizers']['sparse'])
        self.fitter.adam_steps = data['adam_playing']
        progress = data['progress']
        self.rounds = progress['rounds']
        self.elapsed = progress['seconds']
        self.adam_steps = progress.get('proposal_adam_steps', progress['adam_steps'])
        self.fits_done = data.get('fits_done', self.rounds//self.cfg.batch)
        self.schedule_rounds = data.get('schedule_rounds', self.rounds)
        return data


def centered_log_errors(log_net, log_target):
    """Relative log-probability errors over the actions with positive target probability: max and mean of
    |c(log net) - c(log target)|, c = centering over those actions (shift-invariant); rows with < 2 such actions
    are skipped. Also the maximum absolute probability error over legal actions."""
    finite = np.isfinite(log_target)
    count = finite.sum(1, keepdims=True)
    use = finite & (count >= 2)
    n = np.maximum(count, 1)
    z = np.where(use, log_net, 0.)
    t = np.where(use, log_target, 0.)
    d = np.abs((z - z.sum(1, keepdims=True)/n) - (t - t.sum(1, keepdims=True)/n))[use]
    legal = np.isfinite(log_net)
    absdiff = np.abs(np.exp(np.where(legal, log_net, -np.inf)) - np.exp(log_target))[legal]
    return dict(rel_max=float(d.max()) if d.size else 0., rel_mean=float(d.mean()) if d.size else 0.,
                abs_max=float(absdiff.max()))


def consistency(game, teacher, log_rows):
    """Bayesian consistency of a perturbed deployed policy against the perturbed teacher, in log space:
    maximum log-reach error per public-history depth (finite entries; a finite/-inf mismatch is counted
    separately), the history log-reach error delta_h per public state, the observed maximum joint log-ratio and
    the number of states violating exp(+-2 delta_h); posterior TV (max and posterior-weighted)."""
    lr = log_inputs(game, log_rows)
    tr = teacher.log_reach
    mask = teacher.type_mask
    both = mask & np.isfinite(lr) & np.isfinite(tr)
    mismatch = int((mask & (np.isfinite(lr) != np.isfinite(tr))).sum())
    err = np.where(both, np.abs(lr - tr), 0.)
    by_depth = [float(err[g].max()) if len(g) else 0. for g in game.levels]
    joint, log_z, log_joint = log_posterior(game, lr)
    compat = game.chance > 0
    hist = np.where(compat, np.abs((lr[:, 0, :, None] - tr[:, 0, :, None]) + (lr[:, 1, None, :] - tr[:, 1, None, :])),
                    0.)
    hist = np.nan_to_num(hist, nan=np.inf, posinf=np.inf)
    delta = hist.max(axis=(1, 2))
    tl = teacher.log_joint if hasattr(teacher, 'log_joint') else safe_log(teacher.joint)
    ok = compat & np.isfinite(log_joint) & np.isfinite(tl)
    with np.errstate(invalid='ignore'):
        ratio = np.where(ok, np.abs(log_joint - tl), 0.).max(axis=(1, 2))
    finite_delta = np.isfinite(delta)
    violations = int((ratio[finite_delta] > 2*delta[finite_delta] + 1e-9).sum())
    tv = .5*np.abs(joint - teacher.joint).sum(axis=(1, 2))
    possible = teacher.possible
    weight = np.exp(np.where(possible, log_z, -np.inf))
    weight = weight/max(weight.sum(), 1e-300)
    return dict(log_reach_err_by_depth=by_depth, log_reach_inf_mismatch=mismatch,
                history_delta_max=float(delta[finite_delta].max()) if finite_delta.any() else 0.,
                joint_log_ratio_max=float(ratio.max()), bound_violations=violations,
                bound_tightness=float(np.max(ratio[finite_delta]/np.maximum(2*delta[finite_delta], 1e-300)))
                if finite_delta.any() else 0.,
                posterior_tv_max=float(tv[possible].max()), posterior_tv_weighted=float((weight*tv)[possible].sum()))


def measure_perturbed(run, snapshot, tens, row, deploy_mode):
    """Three belief contexts under a quantal or log-space perturbation. The perturbation of each context uses:
    teacher-conditioned - the teacher's exact action values (teacher-conditioned anyway);
    own, learned        - `setup.q_source`: 'self' = exact action values of the network's own untrembled
                          learned-belief policy (no teacher information), 'oracle' = the teacher's (labelled).
    With q_source 'self' and a quantal perturbation the oracle-assisted variant is also reported
    (`*_oracleQ`). Exploitability is always exact, in the original (unperturbed) game."""
    game, net, setup = run.game, run.playing, run.setup
    teacher_values = snapshot.action_values
    self_values = None
    if setup.perturbation == 'quantal':
        _, learned_out = deployed_policy_log(game, net, 'learned', setup, values=teacher_values)
        self_values = action_values(game, np.exp(learned_out['log_policy_rows']))
    auto_values = self_values if setup.q_source == 'self' else teacher_values
    policies, logs = {}, {}
    for mode in ('snapshot', 'own', 'learned'):
        values = teacher_values if mode == 'snapshot' else auto_values
        p, out = deployed_policy_log(game, net, mode, setup, tens['ranges'], values)
        policies[mode], logs[mode] = p, out
        row[f'deployed_{mode}'] = run.backend.exploit(p)
        row[f'deployed_{mode}_untrembled'] = run.backend.exploit(np.exp(out['log_policy_rows']))
        row[f'policy_tv_mean_{mode}'], row[f'policy_tv_max_{mode}'] = distance(p, snapshot.sigma)
        kl = distribution_kl(torch.from_numpy(snapshot.sigma), torch.from_numpy(p)).numpy()
        row[f'policy_kl_mean_{mode}'], row[f'policy_kl_max_{mode}'] = float(kl.mean()), float(kl.max())
        err = centered_log_errors(out['log_policy_rows'], safe_log(snapshot.policy_target))
        row[f'policy_rel_logprob_max_{mode}'], row[f'policy_rel_logprob_mean_{mode}'] = err['rel_max'], err['rel_mean']
        row[f'policy_abs_prob_max_{mode}'] = err['abs_max']
        row[f'consistency_{mode}'] = consistency(game, snapshot, out['log_perturbed_rows'])
        if setup.perturbation == 'quantal' and setup.q_source == 'self' and mode != 'snapshot':
            p_oracle, _ = deployed_policy_log(game, net, mode, setup, tens['ranges'], teacher_values)
            row[f'deployed_{mode}_oracleQ'] = run.backend.exploit(p_oracle)
    row['perturbation_cost'] = run.backend.exploit(snapshot.sigma) - run.backend.exploit(snapshot.policy_target)
    return policies, policies[deploy_mode]


@torch.no_grad()
def measure(run, interference=False):
    """Exact diagnostics of the playing network (never used for training)."""
    game, net = run.game, run.playing
    start = perf_counter()
    eps = run.setup.tremble
    snapshot = getattr(run, 'snapshot', None) or snapshot_targets(game, run.snapshot_policy(), eps, run.setup)
    tens = snapshot.tensors(game)
    row = dict(rounds=run.rounds, fit=run.fits_done, schedule_rounds=run.schedule_rounds,
               adam_steps=run.fitter.adam_steps, proposal_adam_steps=run.adam_steps,
               fit_seconds=run.fitter.seconds, update_norm=run.last_update)
    deploy_mode = 'learned' if run.setup.phase in ('D', 'E') else 'snapshot'
    row['exact_average'] = run.backend.exploit(policy(run.state[2], game.game.counts))
    row['exact_current'] = run.backend.exploit(run.state[0])
    policies = {}
    if not run.setup.classic():
        policies, deployed = measure_perturbed(run, snapshot, tens, row, deploy_mode)
    for mode in (('snapshot', 'own', 'learned') if run.setup.classic() else ()):
        p, out = deployed_policy(game, net, mode, tens['ranges'], eps)
        row[f'deployed_{mode}'] = run.backend.exploit(p)
        if eps:
            legal = game.legal[game.row_obs][:, :p.shape[1]]
            row[f'deployed_{mode}_untrembled'] = run.backend.exploit((p - eps*legal/legal.sum(1, keepdims=True))/(1 - eps))
        row[f'policy_tv_mean_{mode}'], row[f'policy_tv_max_{mode}'] = distance(p, snapshot.sigma)
        kl = distribution_kl(torch.from_numpy(snapshot.sigma), torch.from_numpy(p)).numpy()
        row[f'policy_kl_mean_{mode}'] = float(kl.mean())
        row[f'policy_kl_max_{mode}'] = float(kl.max())
        if mode == deploy_mode:
            deployed = p
        policies[mode] = p
    row['deployed'] = row[f'deployed_{deploy_mode}']
    row.update(getattr(run, 'proposal_error', {}))
    last = getattr(run, 'last_deployed', None)
    if last is not None:
        drift = .5*np.abs(deployed - last).sum(1)
        row['deployed_drift_tv_mean'], row['deployed_drift_tv_max'] = float(drift.mean()), float(drift.max())
    run.last_deployed = deployed
    # explicit labels: only the two autonomous contexts measure deployment without the exact scaffolding
    row['teacher_conditioned'] = row['deployed_snapshot']
    row['autonomous_own'] = row['deployed_own']
    row['autonomous_learned'] = row['deployed_learned']
    row['teacher_average'] = run.backend.exploit(snapshot.sigma)       # the trembled snapshot when eps > 0
    if eps:
        row['teacher_untrembled'] = run.backend.exploit(snapshot.policy_target)
    # belief and value accuracy: the learned belief head and the value head at the teacher's exact context
    learned = net(game.features, tens['compatibility'], tens['type_mask'], tens['legal'])
    teacher_ctx = net(game.features, tens['compatibility'], tens['type_mask'], tens['legal'], tens['ranges'])
    possible = snapshot.possible
    weight = game.posterior(game.inputs(snapshot.sigma))[1]*possible
    weight = weight/max(weight.sum(), 1e-300)
    jl = learned['joint'].numpy().reshape(len(possible), -1)
    jt = snapshot.joint.reshape(len(possible), -1)
    tv = .5*np.abs(jl - jt).sum(1)
    row['belief_tv_max_teacher'] = float(tv[possible].max())
    row['belief_tv_weighted_teacher'] = float((weight*tv).sum())
    row['belief_kl_mean_teacher'] = float(distribution_kl(torch.from_numpy(jt[possible]),
                                                          torch.from_numpy(jl[possible])).mean())
    rd = snapshot.range_defined
    rtv = .5*np.abs(learned['learned_ranges'].numpy() - snapshot.ranges).sum(-1)
    row['range_tv_max_teacher'] = float(rtv[rd].max())
    # consistency with the network's own deployed strategy (exact posterior and continuation values)
    own = Targets(game, deployed)
    deployed_for_weights = deployed
    jo = own.joint.reshape(len(possible), -1)
    tv_own = .5*np.abs(jl - jo).sum(1)
    w_own = game.posterior(game.inputs(deployed_for_weights))[1]*own.possible
    w_own = w_own/max(w_own.sum(), 1e-300)
    row['belief_tv_max_own'] = float(tv_own[own.possible].max())
    row['belief_tv_weighted_own'] = float((w_own*tv_own).sum())
    # Bayesian self-consistency of the learned belief head against the exact posterior induced by each
    # autonomous deployment ('own' is a fixed point by construction for its own ranges, not for the head)
    for mode in ('own', 'learned'):
        induced = Targets(game, policies[mode])
        ji = induced.joint.reshape(len(possible), -1)
        tv_i = .5*np.abs(jl - ji).sum(1)
        w_i = game.posterior(game.inputs(policies[mode]))[1]*induced.possible
        w_i = w_i/max(w_i.sum(), 1e-300)
        row[f'belief_tv_max_selfinduced_{mode}'] = float(tv_i[induced.possible].max())
        row[f'belief_tv_weighted_selfinduced_{mode}'] = float((w_i*tv_i).sum())
    for label, ref, ctx in (('teacher', snapshot, teacher_ctx),
                            ('own', own, net(game.features, tens['compatibility'], tens['type_mask'],
                                             tens['legal'], torch.from_numpy(own.ranges)))):
        m = ref.value_mask
        u = ctx['values'].numpy()
        err = np.abs(u - ref.values)[m]
        row[f'value_mae_{label}'] = float(err.mean())
        row[f'value_max_{label}'] = float(err.max())
        scalar, cfv = derived_values(ctx['values'], torch.from_numpy(ref.joint), torch.from_numpy(ref.cf_mass))
        cerr = np.abs(cfv.numpy() - ref.cfv)[m]
        row[f'cfv_mae_{label}'] = float(cerr.mean())
        row[f'cfv_max_{label}'] = float(cerr.max())
        seat = game.seat
        s_err = np.abs(np.where(seat == 0, scalar.numpy()[:, 0], -scalar.numpy()[:, 1]) - ref.scalar)[ref.possible]
        row[f'scalar_mae_{label}'] = float(s_err.mean())
    row['impossible_states_teacher'] = int((~snapshot.possible).sum())
    row['peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    row['seconds'] = run.elapsed + perf_counter() - run.started
    if interference:
        with torch.enable_grad():
            row['interference'] = run.fitter.interference(tens)
    row['eval_seconds'] = perf_counter() - start
    return row


def phase_a(game_name, seed, setup, teacher, fits, output):
    """Stationary supervised learning on a frozen exact teacher."""
    cfg = Experiment(game_name, seed, 'sparse', 128, adam='persistent')
    run = NNUELoop(cfg, setup)
    if str(teacher).endswith('.npz'):                  # exact tabular (Q1) checkpoint of four_quadrant_cfr
        with np.load(teacher) as z:
            data = dict(state=tuple(np.array(z[k]) for k in ('current', 'regret', 'average', 'innovation')),
                        progress=dict(rounds=int(z['iteration'])))
    else:
        with gzip.open(teacher, 'rb') as s:
            data = torch.load(s, weights_only=False)
    run.state = data['state']
    run.snapshot = snapshot_targets(run.game, policy(run.state[2], run.game.game.counts), setup.tremble, setup)
    tensors = run.snapshot.tensors(run.game)
    log = output/'trace.jsonl'
    with log.open('w', buffering=1) as stream:
        row = measure(run, True)
        print(json.dumps(row), file=stream)
        for k in range(1, fits + 1):
            run.last_update = run.fitter.fit(tensors, 17*k)       # the same lr schedule as phases B-D
            run.rounds = data['progress']['rounds']
            row = measure(run, k % 4 == 0 or k == fits)
            row['fit'] = k
            print(json.dumps(row), file=stream)
    run.save(output/'checkpoint.pt.gz', row)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--phase', choices=('A', 'B', 'C', 'D', 'E'), required=True)
    parser.add_argument('--recipe', choices=tuple(RECIPES), default='equal')
    parser.add_argument('--stop-belief-gradient', action='store_true')
    parser.add_argument('--tremble', type=float, default=0.)
    parser.add_argument('--perturbation', choices=('uniform', 'quantal'), default='uniform')
    parser.add_argument('--tau', type=float, default=0.)
    parser.add_argument('--logspace', action='store_true')
    parser.add_argument('--relative-logit', type=float, default=0.)
    parser.add_argument('--q-source', choices=('self', 'oracle'), default='self')
    parser.add_argument('--belief-input', choices=('joint', 'factors'), default='joint')
    parser.add_argument('--playing-steps', type=int, default=128)
    parser.add_argument('--freeze-teacher', action='store_true')
    parser.add_argument('--fork', type=Path, help='checkpoint to fork (bitwise state, changed Setup)')
    parser.add_argument('--topology', choices=('materialized', 'procedural', 'cpp-materialized', 'cpp-procedural'),
                        default='materialized')
    parser.add_argument('--chart', type=Path, help='procedural topology: public chart of the game')
    parser.add_argument('--target', choices=('', 'average', 'current'), default='')
    parser.add_argument('--proposal', choices=('', 'exact', 'net', 'playing'), default='')
    parser.add_argument('--fits', type=int, default=128)
    parser.add_argument('--teacher', type=Path, help='phase A: exact checkpoint whose realization average is frozen')
    parser.add_argument('--interference-every', type=int, default=4)
    parser.add_argument('--snapshot-every', type=int, default=16)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    setup = Setup(args.phase, args.recipe, args.stop_belief_gradient, args.tremble, args.playing_steps,
                  args.freeze_teacher, args.target, args.proposal, args.perturbation, args.tau, args.logspace,
                  args.relative_logit, args.q_source, args.belief_input)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == 'A':
        return phase_a(args.game, args.seed, setup, args.teacher, args.fits, args.output)
    cfg = Experiment(args.game, args.seed, 'sparse', 128, topology=args.topology, adam='persistent')
    run = NNUELoop(cfg, setup, args.chart)
    checkpoint, log = args.output/'checkpoint.pt.gz', args.output/'trace.jsonl'
    if checkpoint.exists():
        run.restore(checkpoint)
        rows = [l for l in log.read_text().splitlines()
                if l.strip() and json.loads(l).get('fit', json.loads(l)['rounds']//cfg.batch) <= run.fits_done]
        log.write_text(''.join(r + '\n' for r in rows))
    elif args.fork is not None:
        data = run.restore(args.fork, fork=True)
        row = dict(run.metrics(True), fork_of=str(args.fork), fork_setup=data['setup'])
        log.write_text(json.dumps(row) + '\n')
        run.save(checkpoint, row)
    with log.open('a', buffering=1) as stream:
        if run.fits_done == 0:
            print(json.dumps(run.metrics(True)), file=stream)
        for fit in range(run.fits_done + 1, args.fits + 1):
            run.update()
            row = run.metrics(fit % args.interference_every == 0 or fit == args.fits)
            print(json.dumps(row), file=stream)
            if fit % args.snapshot_every == 0 or fit == args.fits:
                run.save(checkpoint, row)


if __name__ == '__main__':
    main()
