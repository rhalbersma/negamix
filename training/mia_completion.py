# SPDX-License-Identifier: BSL-1.0
"""Mia A completion: resumable local continuation of the archived Phase A lineages.

Identical update to audit_mia_calibration.run (same losses, weights, Adam, RNG, LR schedule), with local
gzip checkpoints instead of git blobs and exactly one optional recipe factor changed per run:
  --role-batch B      minibatch rows per role (archived: 384)
  --lr-scale s        multiplies the archived schedule .002/(1+3 step/S)
Evaluation: independent whole-game BR every --interval steps; rational evaluator confirms sub-gate rows."""
import argparse, gzip, hashlib, json
from pathlib import Path
from time import perf_counter
import torch
from audit_mia_calibration import (coefficients, evaluate, expected_sum, measures, occupancy_weights, own_range,
                                   terms)
from mia import profile_values
from mia_nnue import Encoder, read_profile
from mia_value_phase_a import network


def load(path):
    with gzip.open(path) as f:
        try:
            return torch.load(f, weights_only=True)
        except Exception:   # own completion checkpoints carry numpy teacher tables
            f.seek(0)
            return torch.load(f, weights_only=False)


def save(path, state):
    tmp = path.with_suffix('.tmp')
    with gzip.GzipFile(tmp, 'wb', mtime=0, compresslevel=3) as f:
        torch.save(state, f)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('teacher', type=Path); p.add_argument('start', type=Path); p.add_argument('out', type=Path)
    p.add_argument('--seed', type=int, required=True); p.add_argument('--end', type=int, required=True)
    p.add_argument('--arm', default='dual_value_detached_occupancy')
    p.add_argument('--role-batch', type=int, default=384); p.add_argument('--lr-scale', type=float, default=1.)
    p.add_argument('--interval', type=int, default=128); p.add_argument('--refresh', type=int, default=128)
    p.add_argument('--save-every', type=int, default=512)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    resume = a.out / 'resume.pt.gz'
    init = load(resume if resume.exists() else a.start)
    teacher_sha = hashlib.sha256(a.teacher.read_bytes()).hexdigest()
    assert init['seed'] == a.seed and init['teacher_sha256'] == teacher_sha
    recipe = dict(arm=a.arm, role_batch=a.role_batch, lr_scale=a.lr_scale, refresh=a.refresh,
                  start=str(a.start), start_sha256=hashlib.sha256(a.start.read_bytes()).hexdigest())
    meta = a.out / 'recipe.json'
    if meta.exists():
        assert json.loads(meta.read_text()) == recipe, 'recipe mismatch'
    meta.write_text(json.dumps(recipe, indent=1))
    teacher = read_profile(a.teacher); ref = profile_values(teacher); enc = Encoder()
    target = enc.targets(teacher, ref)
    seed = a.seed
    torch.manual_seed(seed)
    model = network(enc, init['width'], seed); model.load_state_dict(init['model'])
    rng = torch.Generator().manual_seed(seed); rng.set_state(init['rng'])
    opt = torch.optim.Adam(model.parameters(), lr=.002); opt.load_state_dict(init['adam'])
    start, S = init['step'], init['schedule_steps']
    arm = a.arm
    model.value.register_forward_pre_hook(lambda m, i: (i[0].detach(),))
    public, weights = measures(enc, teacher, target)
    if arm == 'dual_value_detached_occupancy':
        weights = occupancy_weights(enc, teacher, weights)
    B = a.role_batch
    pd = float(expected_sum(weights, enc)) * B
    coeff = coefficients(arm, init['policy_coefficient'], init['value_weight'])
    log = (a.out / 'fits.jsonl').open('a')
    alt = None; t0 = perf_counter(); done = init.get('examples', 0)
    for step in range(start, a.end + 1):
        if step % a.interval == 0 and (step > start or not resume.exists()):
            ctx = evaluate(enc, model, target, ref, arm)
            row = dict(seed=seed, step=step, recipe=recipe, examples=done, wall_s=perf_counter() - t0,
                       **{k: v['exploitability_mbb_per_hand'] for k, v in ctx.items()},
                       rational={k: v.get('rational_mbb') for k, v in ctx.items()},
                       kl={k: v['policy_kl'] for k, v in ctx.items()})
            log.write(json.dumps(row) + '\n'); log.flush()
            print(seed, step, {k: round(v['exploitability_mbb_per_hand'], 3) for k, v in ctx.items()}, flush=True)
            if step > start and (step % a.save_every == 0 or step == a.end):
                st = dict(init, model=model.state_dict(), adam=opt.state_dict(), rng=rng.get_state(), step=step,
                          role_batch=B, arm=arm, examples=done)
                save(resume, st)
                save(a.out / f'step-{step}.pt.gz', st)
        if step == a.end:
            break
        if step == start or step % a.refresh == 0:
            alt = own_range(enc, model, target)
        ids = torch.cat([r[torch.randint(len(r), (B,), generator=rng)] for r in (enc.roller_indices, enc.receiver_indices)])
        parts = terms(model, enc, ids, target, alt, None, weights, 1., pd)
        opt.param_groups[0]['lr'] = a.lr_scale * .002 / (1 + 3 * step / S)
        opt.zero_grad(); sum(coeff[k] * v for k, v in parts.items() if coeff[k]).backward(); opt.step()
        done += 2 * B


if __name__ == '__main__':
    main()
