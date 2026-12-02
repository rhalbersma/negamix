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
import torch

from closed_loop_cfr import ClosedLoop, Experiment, distance
from generic_neural_tree import policy
from negamix_nnue import NegamixNNUE, derived_values, distribution_kl, playing_loss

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


def snapshot_targets(game, sigma, eps=0.):
    """Targets of the strategy snapshot sigma-bar: beliefs, contexts and values of the trembled snapshot,
    policy targets the untrembled rows (the deployed policy is trembled explicitly)."""
    targets = Targets(game, tremble(game, sigma, eps))
    targets.policy_target = sigma
    return targets


class Targets:
    """Exact quantities of one strategy snapshot (materialized game)."""

    def __init__(self, game, sigma):
        C = game.channels
        reach = game.inputs(sigma)
        joint, total = game.posterior(reach)
        t = game.targets(sigma, reach)
        self.type_mask = np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1)     # [N, 2, T]
        own = reach*self.type_mask
        own_total = own.sum(-1, keepdims=True)
        self.ranges = np.divide(own, own_total, out=np.zeros_like(own), where=own_total > 0)
        self.range_defined = (own_total[..., 0] > 0)                                          # [N, 2]
        self.possible = total > 0
        self.joint = np.where(self.possible[:, None], joint, 0.).reshape(-1, C, C)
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

    def tensors(self, game):
        C, A = game.channels, game.width
        N = len(game.seat)
        policy_target = np.zeros((N, 2, C, A))
        policy_weight = np.zeros((N, 2, C))
        policy_target[game.row_obs, game.seat[game.row_obs], game.row_rank] = self.policy_target
        policy_weight[game.row_obs, game.seat[game.row_obs], game.row_rank] = 1.      # every row, even zero reach
        return dict(compatibility=torch.from_numpy(game.chance), type_mask=torch.from_numpy(self.type_mask),
                    legal=torch.from_numpy(game.legal), ranges=torch.from_numpy(self.ranges),
                    joint=torch.from_numpy(self.joint), belief_weight=torch.from_numpy(self.possible.astype(float)),
                    values=torch.from_numpy(self.values), value_weight=torch.from_numpy(self.value_mask.astype(float)),
                    policy=torch.from_numpy(policy_target), policy_weight=torch.from_numpy(policy_weight),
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
        out = self.net(self.game.features, tensors['compatibility'], tensors['type_mask'], tensors['legal'], ranges)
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
            learned = self.net(self.game.features, tensors['compatibility'], tensors['type_mask'], tensors['legal'])
            out = dict(out, joint=learned['joint'], learned_ranges=learned['learned_ranges'])
        total, terms = playing_loss(out, tensors['joint'], tensors['values'], tensors['policy'],
                                    tensors['belief_weight'], tensors['value_weight'], tensors['policy_weight'],
                                    lambdas=RECIPES[self.setup.recipe])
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
        weights = dict(zip(('belief', 'value', 'policy'), RECIPES[self.setup.recipe]))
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
        if cfg.topology != 'materialized':
            # Q4: exact belief/value targets from the rules engine, bitwise equal to the materialized ones
            from procedural_benchmark import ProceduralBenchmark
            self.game = ProceduralBenchmark(cfg.game, chart)
        game = self.game
        self.average_net = None                    # the playing network replaces the deployed policy-only net
        self.playing = NegamixNNUE(len(game.features.vocabulary), game.channels, game.width).double()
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
                self.snapshot = snapshot_targets(self.game, self.snapshot_policy(), self.setup.tremble)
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
        snapshot = snapshot_targets(self.game, self.snapshot_policy(), self.setup.tremble)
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


@torch.no_grad()
def measure(run, interference=False):
    """Exact diagnostics of the playing network (never used for training)."""
    game, net = run.game, run.playing
    start = perf_counter()
    eps = run.setup.tremble
    snapshot = getattr(run, 'snapshot', None) or snapshot_targets(game, run.snapshot_policy(), eps)
    tens = snapshot.tensors(game)
    row = dict(rounds=run.rounds, fit=run.fits_done, schedule_rounds=run.schedule_rounds,
               adam_steps=run.fitter.adam_steps, proposal_adam_steps=run.adam_steps,
               fit_seconds=run.fitter.seconds, update_norm=run.last_update)
    deploy_mode = 'learned' if run.setup.phase in ('D', 'E') else 'snapshot'
    row['exact_average'] = run.backend.exploit(policy(run.state[2], game.game.counts))
    row['exact_current'] = run.backend.exploit(run.state[0])
    policies = {}
    for mode in ('snapshot', 'own', 'learned'):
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
    with gzip.open(teacher, 'rb') as s:
        data = torch.load(s, weights_only=False)
    run.state = data['state']
    run.snapshot = snapshot_targets(run.game, policy(run.state[2], run.game.game.counts), setup.tremble)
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
    parser.add_argument('--playing-steps', type=int, default=128)
    parser.add_argument('--freeze-teacher', action='store_true')
    parser.add_argument('--fork', type=Path, help='checkpoint to fork (bitwise state, changed Setup)')
    parser.add_argument('--topology', choices=('materialized', 'procedural'), default='materialized')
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
                  args.freeze_teacher, args.target, args.proposal)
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
