# SPDX-License-Identifier: BSL-1.0
"""Mia Phases B–E on the certified Phase A network (recipe mia-completion-v1).

Common to all phases (inherited from the certified A recipe, mia_completion.py):
  W64 three-head NNUE, persistent Adam (model, Adam, RNG restored), value head trunk-detached,
  dual-context (teacher + detached own-Bayesian) realization/occupancy-weighted policy KL, role batch 384,
  LR = lr_scale * .002/(1+3 step/S) with lr_scale .25, 128 Adam steps per fit.
Phase B: moving exact tabular teacher, a fresh Learner('bh','depth-first') advanced 17 rounds per fit; the
  network fits the teacher's realization average (targets and occupancy recomputed every fit).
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

GATED = dict(B=('teacher', 'own'))


def mbb(profile):
    lo, hi = best_response_interval(profile)
    return MBB_PER_CASH_UNIT * float((hi - lo) / 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=tuple(GATED)); p.add_argument('parent', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--fits', type=int, default=96)
    p.add_argument('--rounds', type=int, default=17); p.add_argument('--steps', type=int, default=128)
    p.add_argument('--lr-scale', type=float, default=.25); p.add_argument('--role-batch', type=int, default=384)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    recipe = dict(recipe='mia-completion-v1', phase=a.phase, rounds=a.rounds, steps=a.steps, lr_scale=a.lr_scale,
                  role_batch=a.role_batch, parent=str(a.parent),
                  parent_sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest())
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
    rng = torch.Generator().manual_seed(seed); rng.set_state(state['rng'])
    opt = torch.optim.Adam(model.parameters(), lr=.002); opt.load_state_dict(state['adam'])
    S = state['schedule_steps']; step = state['step']
    learner = Learner('bh', 'depth-first')
    fit0 = 0
    if resume.exists():
        learner.tables, learner.clocks, learner.values, learner.account = (state['learner'][k] for k in
                                                                          ('tables', 'clocks', 'values', 'account'))
        fit0 = state['fit']
    coeff = coefficients('dual_value_detached_occupancy', state['policy_coefficient'], state['value_weight'])
    B = a.role_batch
    log = (a.out / 'fits.jsonl').open('a')
    examples = state.get('phase_examples', 0); wall = state.get('phase_wall', 0.)
    for fit in range(fit0 + 1, a.fits + 1):
        t0 = perf_counter()
        learner.step(fit * a.rounds)
        average = learner.profiles(True)
        target = enc.targets(average, snapshot_values(average))
        _, own = measures(enc, average, target)
        weights = occupancy_weights(enc, average, own)
        pd = float(expected_sum(weights, enc)) * B
        alt = None
        for k in range(a.steps):
            if k == 0 or step % 128 == 0:
                alt = own_range(enc, model, target)
            ids = torch.cat([r[torch.randint(len(r), (B,), generator=rng)] for r in
                             (enc.roller_indices, enc.receiver_indices)])
            parts = terms(model, enc, ids, target, alt, None, weights, 1., pd)
            opt.param_groups[0]['lr'] = a.lr_scale * .002 / (1 + 3 * step / S)
            opt.zero_grad(); sum(coeff[c] * v for c, v in parts.items() if coeff[c]).backward(); opt.step()
            step += 1; examples += 2 * B
        wall += perf_counter() - t0
        with torch.no_grad():
            out = deployment_outputs(enc, model, target, include_learned=True)
        scores = {c: mbb(enc.decode(o['policy'])) for c, o in out.items()}
        row = dict(seed=seed, phase=a.phase, fit=fit, rounds=fit * a.rounds, adam_step=step, phase_examples=examples,
                   phase_wall_s=wall, teacher_average=mbb(average), **scores,
                   gate=max(scores[c] for c in GATED[a.phase]))
        log.write(json.dumps(row) + '\n'); log.flush()
        print(seed, fit, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
        if fit % 8 == 0 or fit == a.fits:
            st = dict(state, model=model.state_dict(), adam=opt.state_dict(), rng=rng.get_state(), step=step, fit=fit,
                      phase=a.phase, phase_examples=examples, phase_wall=wall,
                      learner=dict(tables=learner.tables, clocks=learner.clocks, values=learner.values,
                                   account=learner.account))
            save(resume, st)
        rows = [json.loads(l) for l in (a.out / 'fits.jsonl').read_text().splitlines()]
        if len(rows) >= 32 and all(r['gate'] < 1 for r in rows[-32:]):
            st = dict(state, model=model.state_dict(), adam=opt.state_dict(), rng=rng.get_state(), step=step, fit=fit,
                      phase=a.phase, phase_examples=examples, phase_wall=wall,
                      learner=dict(tables=learner.tables, clocks=learner.clocks, values=learner.values,
                                   account=learner.account))
            save(resume, st); save(a.out / 'certified.pt.gz', st)
            print('CERTIFIED', seed, a.phase, fit, flush=True)
            break


if __name__ == '__main__':
    main()
