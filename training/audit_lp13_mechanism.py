# SPDX-License-Identifier: BSL-1.0
"""Paired, matched-work LP13 Phase B mechanism screen forked from archived B states.

Every arm restores the same archived checkpoint (default: the LP13-BR fit-64 pair), the same Adam moments,
RNG state and independent moving teacher, and performs the same number of 128-step fits, so all arms consume
identical Adam steps and teacher rounds. Arms change exactly one factor of the archived LP13-BR recipe:

  base           the archived LP13-BR recipe (B3 own-realization policy weight, A's fixed denominator,
                 dual teacher/own-range policy KL, belief weight 0, value weight 1); must reproduce the trace
  frozen         base with the teacher frozen at the fork (the archived frozen replay)
  tabular        free per-information-set logits under the same weighted policy loss, targets and schedule
  tabular-converged  the same free logits fitted to convergence at every fit (4,096 Adam steps at lr 1e-2;
                 a diagnostic of the objective's minimizer, not matched work)
  policy-only    value coefficient 0 (belief is already 0): no shared-trunk value gradient
  policy-belief  value 0, belief 1 (LP3's unweighted belief supervision)
  belief-on      base plus belief 1
  teacher-range  policy KL at the teacher's exact ranges only (B3, no own-range term)
  own-range      policy KL at the student's own exact ranges only
  adam-reset     fresh Adam moments for both playing optimizers at the fork
  lr-phase       the Adam learning-rate schedule clock restarts with the phase's teacher clock
                 (lr = 1e-3 (1 + rounds/16)^-1/2 with the B teacher's rounds instead of lifetime fits x 17)
  wide           function-preserving widening of 128/64 to 256/128 (zero fan-out for new units; Adam moments
                 of new entries start at zero)
  anchored       realization-anchored transit (projection note, Theorem P3): the policy term is
                 (1-t) [entry student's own plan: own-realization-weighted KL at own ranges]
                 + t [the archived dual-range teacher term], t = min(1, fit/ramp); t = 1 equals base
  anchored-lr    anchored with the lr-phase clock
Belief warm-start study (diagnosis; added to a base arm such as lr-phase with '+'):
  belief-b2      belief coefficient 1 with LP3's public-mass-weighted belief KL (B2; denominator fixed at the fork)
  belief-head    the B2 belief KL on the detached shared latent: only the belief head learns, so the
                 teacher-conditioned and own contexts are unchanged by the belief term
  belief-ramp    the B2 belief coefficient ramps 0 -> 1 over `--ramp` fits while the policy term adds
                 (1-t) x the frozen entry plan's own-realization-weighted KL at own ranges (policy anchor)
  learned        the fit consumes the learned ranges (phase D semantics with the independent teacher kept)

Teacher entry (`--teacher`):
  keep           continue the forked checkpoint's teacher (default)
  cold           Phase B entry: the independent teacher restarts from its established cold state at round 0,
                 fit numbering restarts at 0 (from A3R-096 this reproduces the archived LP13-BR fits 1-16)
  pdcfr          same-selection A control: the teacher is frozen at the archived 4,096-round PDCFR+ average
                 (`results/leduc-ranks/lp13/pdcfr+.npz`), the selection the Phase B teacher converges to
`--save PATH` writes a forkable checkpoint (with the calibration metadata) every 32 fits and at the end.

Scores are exact best-response exploitability of the deployed (quantal, log-space) policy in each context."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from audit_leduc_priority import adjust, evaluate, phase_snapshot, policy_mass
from audit_lp13_common import CONTEXTS, load_run, parity
from negamix_nnue import NegamixNNUE, distribution_kl, masked_softmax
from nnue_loop import Targets, action_values, deployed_policy, deployed_policy_log, safe_log

ARMS = ('base', 'frozen', 'tabular', 'tabular-converged', 'policy-only', 'policy-belief', 'belief-on', 'teacher-range',
        'own-range', 'adam-reset', 'lr-phase', 'wide', 'anchored', 'anchored-lr', 'belief-b2', 'belief-head',
        'belief-ramp', 'learned')
ROOT = Path(__file__).resolve().parents[1]


def pdcfr_teacher(game):
    from cfr_optimizer import state_from
    from generic_neural_tree import policy
    with np.load(ROOT/'results/leduc-ranks/lp13/pdcfr+.npz', allow_pickle=False) as data:
        sigma = policy(data['average'], game.game.counts)
    state = state_from(sigma, regret_mass=0.)
    state[2][:] = sigma
    return state


def own_plan(run):
    """The student's untrembled own-context rows (target) and its perturbed own realization weight."""
    from types import SimpleNamespace
    g = run.game
    with torch.no_grad():
        q = action_values(g, deployed_policy(g, run.playing, 'own')[0])
        p, out = deployed_policy_log(g, run.playing, 'own', run.setup, values=q)
    rows = np.exp(out['log_policy_rows'])
    target = np.zeros((len(g.seat), 2, g.channels, g.width))
    target[g.row_obs, g.seat[g.row_obs], g.row_rank] = rows
    return torch.from_numpy(target), policy_mass(g, SimpleNamespace(sigma=p))


def anchored_loss(fitter, original, teacher_weight, anchor, anchor_weight, denominator, ranges, t):
    def losses(self, target):
        total, terms, out = original(target)
        alternate = self.net(self.game.features, target['compatibility'], target['type_mask'], target['legal'],
                             ranges, need_joint=False)
        teacher = .5*(distribution_kl(target['policy'], out['policy'])
                      + distribution_kl(target['policy'], alternate['policy']))*teacher_weight
        own = distribution_kl(anchor, alternate['policy'])*anchor_weight
        terms = dict(terms, policy=((1-t)*own + t*teacher).sum()/denominator)
        return sum(self.weights[k]*v for k, v in terms.items()), terms, out
    fitter.losses = MethodType(losses, fitter)


def belief_term(fitter, mode, weight, bd, coefficient, anchor=None, anchor_scale=0., ranges=None, denominator=1.):
    """Replace the belief term by the B2 mass-weighted KL (optionally on the detached latent) with the given
    coefficient; optionally add anchor_scale x the frozen entry plan's KL at own ranges to the policy term."""
    inner = fitter.losses

    def losses(self, target):
        total, terms, out = inner(target)
        if mode == 'head':
            logits = self.net.belief(out['latent'].detach()).reshape(-1, 2, self.net.T)
            r = masked_softmax(logits, target['type_mask'])
            mass = target['compatibility']*r[:, 0, :, None]*r[:, 1, None, :]
            total_mass = mass.sum(dim=(1, 2), keepdim=True)
            joint = mass/torch.where(total_mass > 0, total_mass, torch.ones_like(total_mass))
        else:
            joint = out['joint']
        rows = distribution_kl(target['joint'].flatten(1), joint.flatten(1))
        terms = dict(terms, belief=(rows*weight).sum()/bd)
        if anchor is not None and anchor_scale > 0:
            alternate = self.net(self.game.features, target['compatibility'], target['type_mask'], target['legal'],
                                 ranges, need_joint=False)
            own = (distribution_kl(anchor[0], alternate['policy'])*anchor[1]).sum()/denominator
            terms = dict(terms, policy=terms['policy'] + anchor_scale*own)
        weights = dict(self.weights, belief=coefficient)
        return sum(weights[k]*v for k, v in terms.items()), terms, out
    fitter.losses = MethodType(losses, fitter)


def save(run, path, arm, meta, record):
    import gzip
    from dataclasses import asdict
    from audit_ld6_transition import optimizers
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with gzip.open(temporary, 'wb', compresslevel=3) as f:
        torch.save(dict(cfg=asdict(run.cfg), setup=asdict(run.setup), state=run.state, current=None,
                        playing=run.playing.state_dict(), optimizers={},
                        playing_optimizers=optimizers(run)['playing'],
                        progress=dict(record, rounds=run.rounds, seconds=run.elapsed, proposal_adam_steps=0,
                                      adam_steps=run.fitter.adam_steps, fit_seconds=run.fitter.seconds,
                                      training_passes=run.training_passes, training_seconds=run.training_seconds),
                        adam_playing=run.fitter.adam_steps, fits_done=run.fits_done,
                        schedule_rounds=run.schedule_rounds,
                        calibration_experiment=dict(meta, recipe=arm, rng=dict(
                            python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state()))), f)
    temporary.replace(path)


def own_ranges(run):
    with torch.no_grad():
        q = action_values(run.game, deployed_policy(run.game, run.playing, 'own')[0])
        own, _ = deployed_policy_log(run.game, run.playing, 'own', run.setup, values=q)
    return torch.from_numpy(Targets(run.game, own).ranges)


def single_context(fitter, original, policy_weight, denominator, ranges):
    """Policy KL at one range context only (ranges None: the teacher's exact ranges)."""
    def losses(self, target):
        total, terms, out = original(target)
        if ranges is not None:
            out = self.net(self.game.features, target['compatibility'], target['type_mask'], target['legal'],
                           ranges, need_joint=False) | dict(joint=out['joint'], factors=out['factors'])
        rows = distribution_kl(target['policy'], out['policy'])*policy_weight
        terms = dict(terms, policy=rows.sum()/denominator)
        return sum(self.weights[k]*v for k, v in terms.items()), terms, out
    fitter.losses = MethodType(losses, fitter)


def widen(run, accumulator=256, width=128, seed=0):
    """Function-preserving widening: new units get fresh Gaussian fan-in and exactly zero fan-out."""
    old = run.playing
    T, A = old.T, old.A
    a0, w0 = old.transform.weight.shape[1], old.shared.weight.shape[0]
    new = NegamixNNUE(old.transform.num_embeddings, T, A, accumulator=accumulator, width=width,
                      joint_input=old.joint_input, independent_chance=old.independent_chance).double()
    new.initialize(50_000 + seed)
    tail = old.strategic.weight.shape[1] - w0
    index = {}
    with torch.no_grad():
        new.transform.weight[:, :a0] = old.transform.weight
        new.transform_bias[:a0] = old.transform_bias
        cols = torch.cat((torch.arange(a0), accumulator + torch.arange(a0)))
        new.shared.weight.zero_()
        new.shared.weight[:w0].index_copy_(1, cols, old.shared.weight)
        new.shared.weight[w0:] = torch.empty_like(new.shared.weight[w0:]).normal_(0., .025)
        new.shared.bias[:w0] = old.shared.bias
        new.belief.weight.zero_()
        new.belief.weight[:, :w0] = old.belief.weight
        new.belief.bias.copy_(old.belief.bias)
        new.strategic.weight.zero_()
        new.strategic.weight[:w0, :w0] = old.strategic.weight[:, :w0]
        new.strategic.weight[:w0, width:] = old.strategic.weight[:, w0:]
        fan_in = torch.empty(width - w0, width + tail, dtype=new.strategic.weight.dtype).normal_(0., .025)
        new.strategic.weight[w0:] = fan_in
        new.strategic.bias[:w0] = old.strategic.bias
        for head in ('value', 'policy'):
            layer = getattr(new, head)
            layer.weight.zero_()
            layer.weight[:, :w0] = getattr(old, head).weight
            layer.bias.copy_(getattr(old, head).bias)
    # Index maps (new parameter -> slices holding the old entries) for the Adam moments.
    index['transform.weight'] = (slice(None), slice(0, a0))
    index['transform_bias'] = (slice(0, a0),)
    index['shared.weight'] = None
    index['shared.bias'] = (slice(0, w0),)
    index['belief.weight'] = (slice(None), slice(0, w0))
    index['belief.bias'] = (slice(None),)
    index['strategic.bias'] = (slice(0, w0),)
    index['value.weight'] = (slice(None), slice(0, w0))
    index['value.bias'] = (slice(None),)
    index['policy.weight'] = (slice(None), slice(0, w0))
    index['policy.bias'] = (slice(None),)
    fitter = run.fitter
    old_params = dict(old.named_parameters())
    full = torch.optim.Adam(new.parameters(), lr=fitter.full.param_groups[0]['lr'])
    sparse = torch.optim.Adam([new.transform.weight], lr=fitter.sparse.param_groups[0]['lr'])
    for opt_new, opt_old in ((full, fitter.full), (sparse, fitter.sparse)):
        for name, p in new.named_parameters():
            q = old_params[name]
            if q not in opt_old.state or (opt_new is sparse and name != 'transform.weight'):
                continue
            s = opt_old.state[q]
            state = dict(step=s['step'].clone(), exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
            for key in ('exp_avg', 'exp_avg_sq'):
                if name == 'shared.weight':
                    state[key][:w0].index_copy_(1, cols, s[key])
                elif name == 'strategic.weight':
                    state[key][:w0, :w0] = s[key][:, :w0]
                    state[key][:w0, width:] = s[key][:, w0:]
                else:
                    state[key][index[name]] = s[key]
            opt_new.state[p] = state
    run.playing = fitter.net = new
    fitter.full, fitter.sparse = full, sparse
    return new


class Tabular:
    """Free logits per (public state, seat, private type, action), fitted with the network's Adam schedule."""

    def __init__(self, run):
        game = run.game
        with torch.no_grad():
            t = run.snapshot.tensors(game)
            out = run.playing(game.features, t['compatibility'], t['type_mask'], t['legal'], t['ranges'],
                              need_joint=False)
        self.logits = out['policy_logits'].detach().clone().requires_grad_(True)
        self.legal = torch.from_numpy(game.legal)[:, None, None, :].expand_as(self.logits)
        self.adam = torch.optim.Adam([self.logits], lr=1e-3)
        self.game = game

    def policy(self):
        return masked_softmax(self.logits, self.legal)

    def fit(self, target, rounds, steps, weight, denominator, converge=False):
        if converge:
            self.adam.param_groups[0]['lr'] = 1e-2
            for _ in range(4096):
                self.adam.zero_grad(set_to_none=True)
                loss = (distribution_kl(target['policy'], self.policy())*weight).sum()/denominator
                loss.backward()
                self.adam.step()
            return float(loss.detach())
        lr = 1e-3*(1. + rounds/16.)**-.5
        joint = steps//2
        for k in range(steps):
            scale, phase = (lr, k/max(1, joint-1)) if k < joint else (.3*lr, (k-joint)/max(1, steps-joint-1))
            self.adam.param_groups[0]['lr'] = scale*.5*(1 + np.cos(np.pi*phase))
            self.adam.zero_grad(set_to_none=True)
            loss = (distribution_kl(target['policy'], self.policy())*weight).sum()/denominator
            loss.backward()
            self.adam.step()
        return float(loss.detach())

    @torch.no_grad()
    def deployed(self, run):
        game = self.game
        rows = (game.row_obs, game.seat[game.row_obs], game.row_rank)
        logits = self.logits.masked_fill(~self.legal, -torch.inf)
        logp = torch.log_softmax(logits, -1).numpy()[rows]
        values = action_values(game, np.exp(logp))
        return np.exp(run.setup.perturbation_().log_apply(game, logp, values))


def run_arm(args, arm, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    parts = set(arm.split('+'))
    path = Path(args.fork) if args.fork.endswith('.pt.gz') else None
    run, row, data = load_run('lp13', args.fork, seed, path=path)
    _, _, ok = parity(run, row)
    assert ok, 'fork checkpoint does not reproduce its trace row'
    meta = data['calibration_experiment']
    denominator = meta['policy_denominator']
    fit0 = data['progress']['fit']
    if args.teacher == 'keep':
        random.setstate(meta['rng']['python']); np.random.set_state(meta['rng']['numpy'])
        torch.set_rng_state(meta['rng']['torch'])
    elif args.teacher == 'cold':
        run.setup = run.fitter.setup = replace(run.setup, phase='B', freeze_teacher=False)
        run.state, run.rounds = tuple(x.copy() for x in run.cold), 0
        run.snapshot = phase_snapshot(run)
        fit0 = 0
    else:
        run.setup = run.fitter.setup = replace(run.setup, phase='A', freeze_teacher=True)
        run.state, run.rounds = pdcfr_teacher(run.game), 0
        run.snapshot = phase_snapshot(run)
        fit0 = 0
    anchor = own_plan(run) if parts & {'anchored', 'anchored-lr'} else None
    belief_mode = 'head' if 'belief-head' in parts else 'joint' if parts & {'belief-b2', 'belief-ramp'} else None
    if belief_mode is not None:
        from audit_leduc_priority import belief_mass
        bd = float(belief_mass(run.game, run.snapshot).sum())
    belief_anchor = own_plan(run) if 'belief-ramp' in parts else None
    if 'learned' in parts:
        run.setup = run.fitter.setup = replace(run.setup, phase='D', proposal='exact')
        run.fitter.exact_ranges = False
    if 'frozen' in parts:
        run.setup = run.fitter.setup = replace(run.setup, freeze_teacher=True)
    if parts & {'policy-only', 'policy-belief'}:
        run.fitter.weights = dict(run.fitter.weights, value=0.)
    if parts & {'policy-belief', 'belief-on'}:
        run.fitter.weights = dict(run.fitter.weights, belief=1.)
    if 'wide' in parts:
        before = evaluate(run)
        widen(run, seed=seed)
        score = evaluate(run)
        assert all(abs(score[k]-before[k]) < 1e-9 for k in CONTEXTS), 'widening changed the function'
    if 'adam-reset' in parts:
        run.fitter.full = torch.optim.Adam(run.playing.parameters())
        run.fitter.sparse = torch.optim.Adam([run.playing.transform.weight])
    tabular = Tabular(run) if parts & {'tabular', 'tabular-converged'} else None
    start = evaluate(run)
    if tabular is not None:
        p = tabular.deployed(run)
        start = dict(start, tabular=run.backend.exploit(p))
    header = dict(arm=arm, seed=seed, fork=args.fork, teacher=args.teacher, ramp=args.ramp, fork_fit=fit0, adam=run.fitter.adam_steps, rounds=run.rounds,
                  schedule_rounds=run.schedule_rounds, weights=run.fitter.weights, start=start,
                  parameters=sum(p.numel() for p in run.playing.parameters()))
    rows = [header]
    print(json.dumps(header), flush=True)
    for fit in range(fit0+1, fit0+args.fits+1):
        t = perf_counter()
        fitter = run.fitter
        original = fitter.losses
        normal = fitter.fit
        record = {}

        def fitting(self, target, rounds, steps):
            snapshot = phase_snapshot(run)
            weight = policy_mass(run.game, snapshot)
            if parts & {'lr-phase', 'anchored-lr'}:
                rounds = run.rounds
            if tabular is not None:
                record['tabular_loss'] = tabular.fit(target, rounds, steps, weight, denominator, 'tabular-converged' in parts)
                self.adam_steps += steps
                return {}
            if 'teacher-range' in parts:
                single_context(self, original, weight, denominator, None)
            elif 'own-range' in parts:
                single_context(self, original, weight, denominator, own_ranges(run))
            elif anchor is not None:
                t = min(1., (fit - fit0)/args.ramp)
                record['anchor_t'] = t
                anchored_loss(self, original, weight, anchor[0], anchor[1], denominator, own_ranges(run), t)
            else:
                adjust(self, original, None, weight, None, denominator, own_ranges(run))
            if belief_mode is not None:
                from audit_leduc_priority import belief_mass
                ramp = min(1., (fit - fit0)/args.ramp) if 'belief-ramp' in parts else 1.
                record['belief_coefficient'] = ramp
                belief_term(self, belief_mode, belief_mass(run.game, snapshot), bd, ramp, belief_anchor, 1.-ramp,
                            own_ranges(run), denominator)
            try:
                if fit in (fit0+1, fit0+args.fits):
                    record['gradient'] = self.interference(target)
                return normal(target, rounds, steps)
            finally:
                self.losses = original
        fitter.fit = MethodType(fitting, fitter)
        try:
            run.update()
        finally:
            fitter.fit = normal
        out = dict(evaluate(run), **record, arm=arm, seed=seed, fit=fit, adam=fitter.adam_steps,
                   teacher_rounds=run.rounds, schedule_rounds=run.schedule_rounds, elapsed_s=perf_counter()-t)
        if tabular is not None:
            out['tabular'] = run.backend.exploit(tabular.deployed(run))
            for k in CONTEXTS:
                out[f'network_{k}'] = out.pop(k)
            out['teacher_conditioned'] = out['autonomous_own'] = out['tabular']
        rows.append(out)
        print(json.dumps(out, allow_nan=False), flush=True)
        if args.save is not None and ((fit - fit0) % 32 == 0 or fit == fit0 + args.fits):
            save(run, Path(str(args.save).format(arm=arm, seed=seed)), arm,
                 dict(meta, input=dict(meta.get('input', {}), fork=args.fork, teacher=args.teacher)),
                 {k: v for k, v in out.items() if not isinstance(v, dict)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--arms', nargs='+', required=True, help="arms; combine factors with '+'")
    parser.add_argument('--fork', default='BR-064')
    parser.add_argument('--fits', type=int, default=16)
    parser.add_argument('--teacher', choices=('keep', 'cold', 'pdcfr'), default='keep')
    parser.add_argument('--ramp', type=int, default=16)
    parser.add_argument('--save', help='forkable checkpoint path; {arm} and {seed} are substituted')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not all(part in ARMS for arm in args.arms for part in arm.split('+')):
        parser.error(f'unknown arm; choose from {ARMS}')
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for arm in args.arms:
        rows = run_arm(args, arm, args.seed)
        with args.output.open('a') as stream:
            stream.write(''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows))


if __name__ == '__main__':
    main()
