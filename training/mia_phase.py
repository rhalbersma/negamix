# SPDX-License-Identifier: BSL-1.0
"""Mia Phases B–E on the certified Phase A network (recipe mia-completion-v1).

Common to all phases (inherited from the certified A recipe, mia_completion.py):
  W64 three-head NNUE, persistent Adam (model, Adam, RNG restored), value head trunk-detached,
  dual-context (teacher + detached own-Bayesian) realization/occupancy-weighted policy KL, role batch 384,
  LR = lr_scale * .002/(1+3 step/S) with lr_scale .25, 128 Adam steps per fit.
Phase B: moving exact tabular teacher, a fresh Learner('bh','depth-first') advanced 17 rounds per fit; the
  network fits the teacher's realization average (targets and occupancy recomputed every fit).
B v1b (--burn-in 1024): the fresh teacher first runs 1,024 rounds (0.026 mBB/hand) before the first fit;
  v1 (cold teacher, 96 mBB at fit 1) dragged the certified network to 96 mBB in one fit and is archived.
C–E (transferred LD6/LD4 late recipe): the belief head is trained (coefficient 1, public-mass weighted,
  trunk-detached like the value head, so it cannot interfere with the certified policy trunk). A separate proposal
  network (initialized from the playing network) fits the teacher's CURRENT iterate; its policy is admitted into the
  tabular iterate with alpha = 1/4096 before each teacher block. C: proposal and playing policy inputs use explicit
  ranges. D: the proposal reads learned beliefs and the playing policy's second context is learned beliefs.
  E: no separate proposal; the playing network's learned-belief policy is admitted; target = realization average.
Gate: every evaluated fit of a 32-fit window < 1 mBB/hand in each gated context (B: teacher, own)."""
import argparse, gzip, hashlib, json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from audit_mia_calibration import coefficients, expected_sum, measures, occupancy_weights, own_range, terms
from mia import best_response_interval
from mia_autonomous import Learner
from mia_completion import load, save
from mia_nnue import Encoder, deployment_outputs
from mia_nnue_loop import snapshot_values
from mia_units import MBB_PER_CASH_UNIT
from mia_value_phase_a import network
from mia_nnue import forward_chunks

GATED = dict(B=('teacher', 'own'), C=('teacher', 'own', 'learned'), D=('teacher', 'own', 'learned'),
             E=('teacher', 'own', 'learned'))
ALPHA = 1 / 4096


def mbb(profile):
    lo, hi = best_response_interval(profile)
    return MBB_PER_CASH_UNIT * float((hi - lo) / 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=tuple(GATED)); p.add_argument('parent', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--fits', type=int, default=96)
    p.add_argument('--rounds', type=int, default=17); p.add_argument('--steps', type=int, default=128)
    p.add_argument('--lr-scale', type=float, default=.25); p.add_argument('--role-batch', type=int, default=384)
    p.add_argument('--burn-in', type=int, default=0)
    p.add_argument('--lp-ramp', type=int, default=0, help='ramp the lp weight linearly from 0 over this many fits')
    p.add_argument('--learned-policy', type=float, default=0.,
                   help='diagnostic arm (LD4 C-lp1/D-lp4): extra weighted policy KL under learned ranges')
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    recipe = dict(recipe='mia-completion-v1' + ('b' if a.burn_in else ''), burn_in=a.burn_in, phase=a.phase, rounds=a.rounds, steps=a.steps, lr_scale=a.lr_scale,
                  role_batch=a.role_batch, parent=str(a.parent),
                  parent_sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest())
    if a.learned_policy:
        recipe.update(recipe=recipe['recipe'] + '-lp%g' % a.learned_policy, learned_policy=a.learned_policy)
    if a.lp_ramp:
        recipe.update(recipe=recipe['recipe'] + '-ramp%d' % a.lp_ramp, lp_ramp=a.lp_ramp)
    meta = a.out / 'recipe.json'
    if meta.exists():
        assert json.loads(meta.read_text()) == recipe, 'recipe mismatch'
    meta.write_text(json.dumps(recipe, indent=1))
    resume = a.out / 'resume.pt.gz'
    state = load(resume if resume.exists() else a.parent)
    assert state['seed'] == a.seed
    enc = Encoder(); seed = a.seed
    torch.manual_seed(seed)
    model = network(enc, state['width'], seed); model.load_state_dict(state['model'])
    model.value.register_forward_pre_hook(lambda m, i: (i[0].detach(),))
    cde = a.phase in 'CDE'
    if cde:
        model.belief.register_forward_pre_hook(lambda m, i: (i[0].detach(),))
    prop = prop_opt = None
    if a.phase in 'CD':
        prop = network(enc, state['width'], seed)
        prop.load_state_dict(state.get('proposal_model') or state['model'])
        prop_opt = torch.optim.Adam(prop.parameters(), lr=.002)
        if state.get('proposal_adam'):
            prop_opt.load_state_dict(state['proposal_adam'])
    rng = torch.Generator().manual_seed(seed); rng.set_state(state['rng'])
    opt = torch.optim.Adam(model.parameters(), lr=.002); opt.load_state_dict(state['adam'])
    S = state['schedule_steps']; step = state['step']
    learner = Learner('bh', 'depth-first')
    fit0 = 0
    if 'learner' in state:          # resume, or continue the predecessor phase's moving teacher
        learner.tables, learner.clocks, learner.values, learner.account = (state['learner'][k] for k in
                                                                          ('tables', 'clocks', 'values', 'account'))
    if resume.exists():
        fit0 = state['fit']
        base = state['teacher_base']
    else:
        base = max(learner.clocks.values()) + a.burn_in
    coeff = coefficients('dual_bpv_detached' if cde else 'dual_value_detached_occupancy', state['policy_coefficient'],
                         state['value_weight'])
    B = a.role_batch
    log = (a.out / 'fits.jsonl').open('a')
    examples = state.get('phase_examples', 0); wall = state.get('phase_wall', 0.)
    for fit in range(fit0 + 1, a.fits + 1):
        t0 = perf_counter()
        if cde:
            with torch.no_grad():
                if a.phase in 'CD':
                    prior = None if a.phase == 'D' else enc.beliefs(learner.profiles(False))
                    pol = forward_chunks(enc, prop, prior)['policy']
                else:
                    pol = forward_chunks(enc, model, None)['policy']
            for key, (pp, dd) in enc.decode(pol).items():
                x, y = learner.tables[key][0], learner.tables[key][1]
                x[:] = (1 - ALPHA) * x + ALPHA * pp
                y[:] = (1 - ALPHA) * y + ALPHA * np.stack((dd, 1 - dd), axis=-1)
        learner.step(base + fit * a.rounds)
        average = learner.profiles(True)
        target = enc.targets(average, snapshot_values(average))
        _, own = measures(enc, average, target)
        weights = occupancy_weights(enc, average, own)
        pd = float(expected_sum(weights, enc)) * B
        public, _ = measures(enc, average, target)
        bd = float(expected_sum(public, enc)) * B
        if prop is not None:
            current = learner.profiles(False)
            ctarget = enc.targets(current, snapshot_values(current))
            _, cw = measures(enc, current, ctarget)
            cpd = float(expected_sum(cw, enc)) * B
            for k in range(a.steps):
                ids = torch.cat([r[torch.randint(len(r), (B,), generator=rng)] for r in
                                 (enc.roller_indices, enc.receiver_indices)])
                out = enc.forward(prop, ids, None if a.phase == 'D' else ctarget.belief[ids])
                from negamix_nnue import distribution_kl
                loss = (distribution_kl(ctarget.policy[ids], out['policy']) * cw[ids]).sum() / cpd
                for g in prop_opt.param_groups:
                    g['lr'] = a.lr_scale * .002 / (1 + 3 * step / S)
                prop_opt.zero_grad(); loss.backward(); prop_opt.step()
        alt = None
        for k in range(a.steps):
            if k == 0 or step % 128 == 0:
                if a.phase in 'DE':
                    with torch.no_grad():
                        alt = forward_chunks(enc, model, None)['learned_ranges'].detach()
                else:
                    alt = own_range(enc, model, target)
            ids = torch.cat([r[torch.randint(len(r), (B,), generator=rng)] for r in
                             (enc.roller_indices, enc.receiver_indices)])
            parts = terms(model, enc, ids, target, alt, public if cde else None, weights, bd if cde else 1., pd)
            if a.learned_policy:
                from negamix_nnue import distribution_kl as _kl
                lo = enc.forward(model, ids, None)['policy']
                parts['learned_policy'] = (_kl(target.policy[ids], lo) * weights[ids]).sum() / pd
                coeff = dict(coeff, learned_policy=a.learned_policy * coeff['policy']
                             * (min(1., fit / a.lp_ramp) if a.lp_ramp else 1.))
            opt.param_groups[0]['lr'] = a.lr_scale * .002 / (1 + 3 * step / S)
            opt.zero_grad(); sum(coeff[c] * v for c, v in parts.items() if coeff[c]).backward(); opt.step()
            step += 1; examples += 2 * B
        wall += perf_counter() - t0
        with torch.no_grad():
            out = deployment_outputs(enc, model, target, include_learned=True)
        scores = {c: mbb(enc.decode(o['policy'])) for c, o in out.items()}
        row = dict(seed=seed, phase=a.phase, fit=fit, rounds=base + fit * a.rounds, adam_step=step, phase_examples=examples,
                   phase_wall_s=wall, teacher_average=mbb(average), **scores,
                   gate=max(scores[c] for c in GATED[a.phase]))
        log.write(json.dumps(row) + '\n'); log.flush()
        print(seed, fit, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
        if fit % 8 == 0 or fit == a.fits:
            st = dict(state, model=model.state_dict(), adam=opt.state_dict(), rng=rng.get_state(), step=step, fit=fit,
                      phase=a.phase, phase_examples=examples, phase_wall=wall, teacher_base=base,
                      learner=dict(tables=learner.tables, clocks=learner.clocks, values=learner.values,
                                   account=learner.account),
                      proposal_model=None if prop is None else prop.state_dict(),
                      proposal_adam=None if prop is None else prop_opt.state_dict())
            save(resume, st)
        rows = [json.loads(l) for l in (a.out / 'fits.jsonl').read_text().splitlines()]
        if len(rows) >= 32 and all(r['gate'] < 1 for r in rows[-32:]):
            st = dict(state, model=model.state_dict(), adam=opt.state_dict(), rng=rng.get_state(), step=step, fit=fit,
                      phase=a.phase, phase_examples=examples, phase_wall=wall, teacher_base=base,
                      learner=dict(tables=learner.tables, clocks=learner.clocks, values=learner.values,
                                   account=learner.account),
                      proposal_model=None if prop is None else prop.state_dict(),
                      proposal_adam=None if prop is None else prop_opt.state_dict())
            save(resume, st); save(a.out / 'certified.pt.gz', st)
            print('CERTIFIED', seed, a.phase, fit, flush=True)
            break


if __name__ == '__main__':
    main()
