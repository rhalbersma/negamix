# SPDX-License-Identifier: BSL-1.0
"""Versioned Leduc B–E calibration recipes with realization-anchored transit (B-AT lineage).

Recipes (each a versioned fork; the archived recipes are reproduced bit for bit and never modified):

  B3R      the archived moving-teacher B recipe (LP3 B3R; on LP13 the archived LP13-BR): B3 own-realization policy
           weight with the denominator fixed at the fork, policy KL averaged over the teacher's exact ranges and
           the student's exact own-strategy ranges, belief/value terms of the configured arm, lifetime LR clock
  B-AT     B3R entered through realization-anchored transit and run on the teacher-round LR clock:
             policy term (1-t) KL(entry plan || student at own ranges; own-realization weight of the entry plan)
                         + t [the B3R term],            t = min(1, fit/K), K = 16 (`--transit`)
             the entry plan is the student's frozen own-context policy at phase entry; from fit K on the
             objective is exactly B3R. The Adam LR schedule reads the independent teacher's rounds
             (lr = 1e-3 (1 + rounds/16)^-1/2), the clock the proposal network already uses, instead of the
             lifetime fit count x 17. Steps per fit, coefficients and width are unchanged.
  C-tiny   LP3 C-tiny: separate proposal network, admission alpha = 1/4096 of the proposal into the optimizer's
           current iterate, mass-weighted belief and dual-range realized policy supervision with denominators
           fixed at C entry (same denominator rule as the parent phase)
  D-tiny   LP3 D-tiny: as C-tiny, but the fit consumes the learned ranges and the deployed context is learned
           (on an exact-range arm the fitter is switched to learned ranges, as in LP3)
  D-tiny-H D-tiny with the mass-weighted belief KL (coefficient 1) taken on the detached shared latent: the belief
           loss trains the belief head only, while the policy loss reaches the trunk and the head through the
           learned ranges (on SoG-PV the arm's belief coefficient is 0, and belief KL through the trunk at
           coefficient 1 displaces the policy by 50-100 mBB; see stage3/belief)
  D-AT     D-tiny-H entered through the same realization-anchored transit as B-AT: for K fits the policy term is
           (1-t) KL(entry plan || student at own ranges) + t [the D policy term]
  E-avg    LP3 E-avg: the playing network's learned-belief policy is the proposal (alpha = 1/4096) and targets
           stay the realization average
  E-current  the original E (current-iterate targets); a labelled control only

The LR clock and the transit belong to the lineage: successors of B-AT keep the teacher-round clock (recorded in
every row as `clock`). Each fit logs the exact best-response exploitability of the deployed quantal policy in all
three contexts, the teacher's own exact scores, Adam clocks, teacher rounds, the LR used and, from C on, the
pre-admission scores, the admission coefficient and the admission rate.

Gate (never relaxed): 32 consecutive fits strictly below 1 mBB/hand in every required context on both seeds.
Required contexts (`REQUIRED`): B and C teacher-conditioned and own Bayesian; D and E all three, learned included.

Checkpoints are written locally (gzip, with RNG, both Adam states, teacher state, clocks and denominators):
`--save-dir` holds a rolling resume file, the state at the first fit of the current passing streak and the end
state. `--resume` continues from the trace's last resume checkpoint after verifying its score."""
import argparse
from dataclasses import asdict, replace
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
from time import perf_counter
from types import MethodType

import numpy as np
import torch

from audit_ld6_transition import optimizers
from audit_leduc_priority import GATE, adjust, belief_mass, evaluate, phase_snapshot, policy_mass
from audit_lp13_common import CONTEXTS, MATRIX, load_run
from calibration_state import load
from negamix_nnue import distribution_kl, masked_softmax
from nnue_loop import Targets, action_values, deployed_policy, deployed_policy_log

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {'B': ('teacher_conditioned', 'autonomous_own'), 'C': ('teacher_conditioned', 'autonomous_own'),
            'D': CONTEXTS, 'E': CONTEXTS}
STAGE = {'B3R': 'B', 'B-AT': 'B', 'C-tiny': 'C', 'D-tiny': 'D', 'D-tiny-H': 'D', 'D-AT': 'D', 'E-avg': 'E',
         'E-current': 'E'}
PARENT = {'C': ('B3R', 'B-AT'), 'D': ('C-tiny',), 'E': ('D-tiny', 'D-tiny-H', 'D-AT')}
TRANSIT = ('B-AT', 'D-AT')
HEAD = ('D-tiny-H', 'D-AT')
WINDOW = 32


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def own_context(run, snapshot):
    """The student's deployed own-Bayesian policy exactly as the gate scores it (perturbed rows) and its
    untrembled head rows; identical to the archived B3R/LP13-BR range term."""
    game, net, setup = run.game, run.playing, run.setup
    with torch.no_grad():
        if getattr(run.fitter, 'exact_ranges', False) and setup.q_source == 'self':
            values = action_values(game, deployed_policy(game, net, 'own')[0])
            p, out = deployed_policy_log(game, net, 'own', setup, values=values)
        else:
            q = snapshot.action_values
            if setup.q_source == 'self':
                _, probe = deployed_policy_log(game, net, 'learned', setup, values=q)
                q = action_values(game, np.exp(probe['log_policy_rows']))
            p, out = deployed_policy_log(game, net, 'own', setup, snapshot.tensors(game)['ranges'], values=q)
    return p, np.exp(out['log_policy_rows'])


def entry_plan(run, snapshot):
    """Frozen anchor of the transit: the entry student's untrembled own-context rows as a policy target and the
    own-realization weight (chance x own reach) of its deployed own-context policy."""
    from types import SimpleNamespace
    game = run.game
    p, rows = own_context(run, snapshot)
    target = np.zeros((len(game.seat), 2, game.channels, game.width))
    target[game.row_obs, game.seat[game.row_obs], game.row_rank] = rows
    return torch.from_numpy(target), policy_mass(game, SimpleNamespace(sigma=p))


def denominator(run, snapshot):
    """Policy denominator rule of the archived B3/A3 recipes, fixed at a phase entry."""
    total = float(policy_mass(run.game, snapshot).sum())
    if run.fitter.objective.policy_reduction == 'public-sum':
        valid = float(snapshot.tensors(run.game)['policy_weight'].sum())
        total *= len(run.game.seat)/valid
    return total


def transit(fitter, original, belief, policy, bd, pd, ranges, anchor, t):
    """B3R (`adjust`) with the policy term blended toward the frozen entry plan: (1-t) anchor + t B3R."""
    adjust(fitter, original, belief, policy, bd, pd, ranges)
    blended = fitter.losses

    def losses(self, target):
        total, terms, out = blended(target)
        if t >= 1.:
            return total, terms, out
        alternate = self.net(self.game.features, target['compatibility'], target['type_mask'], target['legal'],
                             ranges, need_joint=False)
        own = (distribution_kl(anchor[0], alternate['policy'])*anchor[1]).sum()/pd
        terms = dict(terms, policy=(1-t)*own + t*terms['policy'])
        return sum(self.weights[k]*v for k, v in terms.items()), terms, out
    fitter.losses = MethodType(losses, fitter)


def head_belief(fitter, weight, bd, coefficient):
    """Replace the belief term by the mass-weighted belief KL of the belief head on the detached shared latent."""
    inner = fitter.losses

    def losses(self, target):
        total, terms, out = inner(target)
        logits = self.net.belief(out['latent'].detach()).reshape(-1, 2, self.net.T)
        r = masked_softmax(logits, target['type_mask'])
        mass = target['compatibility']*r[:, 0, :, None]*r[:, 1, None, :]
        total_mass = mass.sum(dim=(1, 2), keepdim=True)
        joint = mass/torch.where(total_mass > 0, total_mass, torch.ones_like(total_mass))
        rows = distribution_kl(target['joint'].flatten(1), joint.flatten(1))
        terms = dict(terms, belief=(rows*weight).sum()/bd)
        weights = dict(self.weights, belief=coefficient)
        return sum(weights[k]*v for k, v in terms.items()), terms, out
    fitter.losses = MethodType(losses, fitter)


def save(run, path, meta, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with gzip.GzipFile(temporary, 'wb', compresslevel=3, mtime=0) as f:
        torch.save(dict(cfg=asdict(run.cfg), setup=asdict(run.setup), state=run.state,
                        current=None if run.current_net is None else run.current_net.state_dict(),
                        playing=run.playing.state_dict(),
                        optimizers={label: {part: v.state_dict() for part, v in slots.items()}
                                    for label, slots in run.optimizers.items()},
                        playing_optimizers=optimizers(run)['playing'],
                        progress=dict(record, rounds=run.rounds, seconds=run.elapsed, proposal_adam_steps=run.adam_steps,
                                      adam_steps=run.fitter.adam_steps, fit_seconds=run.fitter.seconds,
                                      training_passes=run.training_passes, training_seconds=run.training_seconds),
                        adam_playing=run.fitter.adam_steps, fits_done=run.fits_done,
                        schedule_rounds=run.schedule_rounds,
                        calibration_experiment=dict(meta, rng=dict(python=random.getstate(),
                                                                   numpy=np.random.get_state(),
                                                                   torch=torch.get_rng_state()))), f)
    temporary.replace(path)
    return dict(path=str(path), sha256=digest(path))


def rows_of(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def passing(rows, stage, end=None):
    """The last 32 fits up to `end` (default: the last fit), if every required context is strictly below 1."""
    fits = [r for r in rows if r.get('fit')]
    if end is not None:
        fits = [r for r in fits if r['fit'] <= end]
    tail = fits[-WINDOW:]
    ok = (len(tail) == WINDOW and [r['fit'] for r in tail] == list(range(tail[0]['fit'], tail[0]['fit']+WINDOW))
          and all(max(r[k] for k in REQUIRED[stage]) < GATE for r in tail))
    return ok, tail


def parent_state(args, seed):
    """(run, metadata, entry fit) for a phase entry or a resume."""
    game = args.game
    if args.resume:
        rows = rows_of(args.output)
        saved = [r for r in rows if r.get('resume_checkpoint')]
        last = max(saved, key=lambda r: r['fit'])
        artifact = last['resume_checkpoint']
        assert digest(artifact['path']) == artifact['sha256'], 'resume checkpoint hash mismatch'
        run, _, data = load_run(game, None, seed, path=Path(artifact['path']), stage=args.matrix_stage)
        meta = data['calibration_experiment']
        run.fitter.exact_ranges = meta.get('exact_ranges', run.fitter.exact_ranges)
        score = evaluate(run)
        assert all(abs(score[k]-last[k]) < 1e-12 for k in CONTEXTS), 'resume state does not reproduce its row'
        random.setstate(meta['rng']['python']); np.random.set_state(meta['rng']['numpy'])
        torch.set_rng_state(meta['rng']['torch'])
        return run, meta, last['fit'], True
    if args.parent.endswith('.pt.gz'):
        path = Path(args.parent)
        if args.parent_trace is not None:
            stage = STAGE[args.recipe]
            rows = rows_of(args.parent_trace)
            ok, tail = passing(rows, chr(ord(stage)-1))
            assert ok and tail[-1]['recipe'] in PARENT[stage], 'parent window is not certified'
            assert tail[-1]['end_checkpoint']['sha256'] == digest(path), 'parent checkpoint is not the window end'
        elif args.parent_sha256:
            assert digest(path) == args.parent_sha256, 'parent checkpoint hash mismatch'
        run, row, data = load_run(game, None, seed, path=path, stage=args.matrix_stage)
    else:
        run, row, data = load_run(game, args.parent, seed, stage=args.matrix_stage)
    # A D/E state was fitted (and is scored) with the learned-range fitter.
    run.fitter.exact_ranges = data.get('calibration_experiment', {}).get('exact_ranges', run.fitter.exact_ranges)
    score = evaluate(run)
    if 'autonomous_own' in row:
        assert all(abs(score[k]-row[k]) < 1e-12 for k in CONTEXTS if k in row), 'parent does not reproduce'
    meta = dict(data.get('calibration_experiment', {}))
    meta.pop('rng', None)
    return run, meta, 0, False


def run_seed(args, seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    recipe, stage = args.recipe, STAGE[args.recipe]
    run, meta, fit0, resumed = parent_state(args, seed)
    if not resumed:
        parent_meta = meta
        fork = run.snapshot                              # the parent's own snapshot: denominators/anchor fix here
        parent_score = evaluate(run)
        anchor = entry_plan(run, fork) if recipe == 'B-AT' else None
        if stage == 'B':
            # Phase B entry: the independent teacher restarts from its established cold state at round 0.
            run.setup = run.fitter.setup = replace(run.setup, phase='B', freeze_teacher=False, target='')
            run.state, run.rounds = tuple(x.copy() for x in run.cold), 0
        else:
            run.setup = run.fitter.setup = replace(run.setup, phase=stage, freeze_teacher=False,
                                                   target='average' if recipe == 'E-avg' else '')
            if stage in ('D', 'E'):
                run.fitter.exact_ranges = False          # LP3 D/E: the fit consumes the learned ranges
            if recipe in TRANSIT:
                anchor = entry_plan(run, fork)           # the entry plan in this phase's own context
        if stage == 'B':
            if parent_meta.get('policy_denominator'):
                pd = parent_meta['policy_denominator']   # B3 lineage: A's fixed denominator (archived LP13-BR)
            else:
                pd = denominator(run, fork)              # fixed at the fork, as the archived B3
            bd = None
        run.snapshot = phase_snapshot(run)
        start = evaluate(run)
        if stage != 'B':                                 # LP3 C-E: both denominators fixed at the phase entry
            pd = denominator(run, run.snapshot)
            bd = float(belief_mass(run.game, run.snapshot).sum())
        clock = 'teacher' if recipe == 'B-AT' or parent_meta.get('clock') == 'teacher' else 'lifetime'
        belief = 'head' if recipe in HEAD or parent_meta.get('belief') == 'head' else 'arm'
        meta = dict(recipe=recipe, stage=stage, game=args.game, seed=seed, clock=clock, belief=belief,
                    transit=args.transit if recipe in TRANSIT else 0,
                    parent=args.parent, parent_recipe=parent_meta.get('recipe'), policy_denominator=pd,
                    belief_denominator=bd, alpha=None if stage in 'B' else 1/4096,
                    starting_adam=run.fitter.adam_steps, starting_rounds=run.rounds,
                    starting_schedule_rounds=run.schedule_rounds, exact_ranges=run.fitter.exact_ranges,
                    weights=run.fitter.weights, parent_score=parent_score, start=start)
        if anchor is not None:
            meta['anchor'] = anchor_path = str(Path(args.save_dir)/f'anchor-{recipe}-{seed}.pt')
            Path(args.save_dir).mkdir(parents=True, exist_ok=True)
            torch.save(anchor, anchor_path)
            meta['anchor_sha256'] = digest(anchor_path)
        with args.output.open('a') as stream:
            stream.write(json.dumps(meta, allow_nan=False)+'\n')
        print(json.dumps(meta, allow_nan=False), flush=True)
    else:
        if meta['stage'] in ('D', 'E'):
            run.fitter.exact_ranges = False
        anchor = None
        if meta.get('anchor'):
            assert digest(meta['anchor']) == meta['anchor_sha256']
            anchor = torch.load(meta['anchor'])
    pd, bd, clock, alpha = meta['policy_denominator'], meta['belief_denominator'], meta['clock'], meta['alpha']
    belief = meta.get('belief', 'arm')
    rows = [r for r in rows_of(args.output) if r.get('fit')] if resumed else []
    streak = 0
    for r in rows:
        streak = streak + 1 if max(r[k] for k in REQUIRED[stage]) < GATE else 0
    save_dir = Path(args.save_dir)
    for fit in range(fit0+1, args.fits+1):
        t0 = perf_counter()
        fitter = run.fitter
        original, perform = fitter.losses, fitter.fit
        default_read, exact = run.read, run.backend.exploit
        old_playing = run.playing_proposal
        record = {}
        if stage != 'B':
            pre = run.state[0].copy()
            proposed = old_playing() if stage == 'E' else default_read(run.current_net)
            candidate = (1-alpha)*pre + alpha*proposed
            record.update(proposal_before=exact(pre), proposal_after=exact(candidate),
                          raw_proposal_exploit=exact(proposed), admitted=True, alpha=alpha,
                          admission_tv=float((.5*np.abs(pre-candidate).sum(1)).mean()))

            def read(net):
                return candidate.copy() if net is run.current_net else default_read(net)
            run.read = read
            if stage == 'E':
                run.playing_proposal = lambda: candidate.copy()

        def fitting(self, tensors, rounds, steps):
            snapshot = phase_snapshot(run)
            p, _ = own_context(run, snapshot)
            ranges = torch.from_numpy(Targets(run.game, p).ranges)
            weight_b = belief_mass(run.game, snapshot) if bd is not None else None
            weight_p = policy_mass(run.game, snapshot)
            if anchor is not None and fit <= meta['transit']:
                t = fit/meta['transit']
                record['transit_t'] = t
                transit(self, original, weight_b, weight_p, bd, pd, ranges, anchor, t)
            else:
                adjust(self, original, weight_b, weight_p, bd, pd, ranges)
            if belief == 'head':
                head_belief(self, weight_b, bd, 1.)
            if clock == 'teacher':
                rounds = run.rounds
            record['lr'] = 1e-3*(1. + rounds/16.)**-.5
            try:
                return perform(tensors, rounds, steps)
            finally:
                self.losses = original
        fitter.fit = MethodType(fitting, fitter)
        try:
            run.update()
        finally:
            fitter.fit, run.read, run.playing_proposal = perform, default_read, old_playing
        score = evaluate(run)
        streak = streak + 1 if max(score[k] for k in REQUIRED[stage]) < GATE else 0
        row = dict(**score, **record, recipe=recipe, stage=stage, game=args.game, seed=seed, fit=fit,
                   adam=fitter.adam_steps, proposal_adam=run.adam_steps, teacher_rounds=run.rounds,
                   schedule_rounds=run.schedule_rounds, clock=clock, target_kind=run.setup.target_kind(),
                   required=list(REQUIRED[stage]), belief=belief, streak=streak, elapsed_s=perf_counter()-t0)
        flat = {k: v for k, v in row.items() if not isinstance(v, (dict, list))}
        if streak == 1:
            row['window_start_checkpoint'] = save(run, save_dir/f'{recipe}-{seed}-streak.pt.gz', meta, flat)
        done = streak >= WINDOW and args.stop_on_window
        if fit % args.save_every == 0 or fit == args.fits or done:
            artifact = save(run, save_dir/f'{recipe}-{seed}-resume.pt.gz', meta, flat)
            row['resume_checkpoint'] = artifact
            if streak >= WINDOW:
                end = save_dir/f'{recipe}-{seed}-{fit:03d}.pt.gz'
                shutil.copyfile(artifact['path'], end)
                row['end_checkpoint'] = dict(path=str(end), sha256=digest(end))
        with args.output.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')
        print(json.dumps({k: v for k, v in row.items() if k in (*CONTEXTS, 'fit', 'streak', 'lr', 'transit_t',
                                                                 'teacher_average', 'proposal_after')}), flush=True)
        if done:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--game', choices=('lp13', 'lp3', 'kuhn13'), default='lp13')
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--recipe', choices=tuple(STAGE), required=True)
    parser.add_argument('--parent', help='archived label (e.g. A3R-096) or a .pt.gz state')
    parser.add_argument('--parent-trace', type=Path, help='trace whose certified window ends at --parent')
    parser.add_argument('--parent-sha256', help='expected SHA-256 of a .pt.gz parent without a trace')
    parser.add_argument('--matrix-stage', default=None, help='matrix record that configures the run (default A)')
    parser.add_argument('--fits', type=int, required=True, help='absolute phase fit limit')
    parser.add_argument('--transit', type=int, default=16)
    parser.add_argument('--stop-on-window', action='store_true')
    parser.add_argument('--save-every', type=int, default=16)
    parser.add_argument('--save-dir', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.resume and args.parent is None:
        parser.error('--parent is required unless --resume')
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run_seed(args, args.seed)


if __name__ == '__main__':
    main()
