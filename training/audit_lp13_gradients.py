# SPDX-License-Identifier: BSL-1.0
"""Gradient allocation, conditioning and inherited Adam moments of a saved student under its own recipe loss.

At an archived checkpoint the recipe's exact fitting loss is rebuilt (B3 own-realization policy weight with the
recorded fixed denominator and the dual teacher/own-range policy term) and measured without any update:

* per-head trunk gradients and their cosines (the existing `interference` probe);
* the share of the weighted policy loss and of its shared-parameter gradient carried by the information sets
  that carry half of the exact exploitability decomposition (autonomous own context), and the cosine between
  that gradient and the gradient of all remaining rows;
* an empirical-Fisher (Gram) spectrum of the per-row weighted policy gradients on all shared parameters
  for the rows of largest policy weight;
* the ratio of the current gradient to the inherited Adam second moment, per parameter tensor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_leduc_priority import adjust, phase_snapshot, policy_mass
from audit_lp13_common import load_run, perturbed_policies, teacher_decomposition
from audit_lp13_mechanism import own_ranges
from negamix_nnue import distribution_kl
from nnue_loop import Targets

SHARED = ('transform.weight', 'transform_bias', 'shared.weight', 'shared.bias', 'strategic.weight', 'strategic.bias')


def alternate_ranges(run):
    if run.fitter.exact_ranges:
        return own_ranges(run)
    from audit_ld6_residual_factorial import deployed
    with torch.no_grad():
        return torch.from_numpy(Targets(run.game, deployed(run, phase_snapshot(run), 'own')).ranges)


def row_losses(run, tensors, weight, denominator, ranges):
    """Weighted per-row dual-context policy KL, exactly as the recipe's policy term (before its coefficient)."""
    net, g = run.playing, run.game
    ctx = (g.features, tensors['compatibility'], tensors['type_mask'], tensors['legal'])
    a = net(*ctx, tensors['ranges'], need_joint=False)['policy']
    b = net(*ctx, ranges, need_joint=False)['policy']
    rows = .5*(distribution_kl(tensors['policy'], a) + distribution_kl(tensors['policy'], b))*weight
    return rows/denominator


def flat_grad(loss, params, retain=True):
    grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    return torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1) for x, p in zip(grads, params)])


def measure(game_name, label, seed, rows_for_gram):
    run, row, data = load_run(game_name, label, seed)
    meta = data.get('calibration_experiment') or {}
    denominator = meta.get('policy_denominator')
    snapshot = phase_snapshot(run)
    tensors = snapshot.tensors(run.game)
    weight = policy_mass(run.game, snapshot)
    ranges = alternate_ranges(run)
    fitter = run.fitter
    original = fitter.losses
    adjust(fitter, original, None, weight, None, denominator, ranges)
    out = dict(game=game_name, label=label, seed=seed, loss_weights=dict(fitter.weights))
    out['interference'] = fitter.interference(tensors)
    fitter.losses = original
    # Exploitability decomposition in the autonomous own context.
    policies, _ = perturbed_policies(run)
    c, _, _ = teacher_decomposition(policies['autonomous_own'], snapshot.sigma, run.game.tree)
    order = np.argsort(-c)
    pos = np.clip(c, 0, None)
    k50 = int(np.searchsorted(np.cumsum(pos[order])/pos.sum(), .5) + 1)
    important = np.zeros(len(c), bool)
    important[order[:k50]] = True
    g = run.game
    index = (g.row_obs, g.seat[g.row_obs], g.row_rank)
    mask = torch.zeros_like(weight, dtype=torch.bool)
    mask[index] = torch.from_numpy(important)
    params = [p for n, p in run.playing.named_parameters() if n in SHARED]
    per_row = row_losses(run, tensors, weight, denominator, ranges)
    total = per_row.sum()
    g_imp = flat_grad(per_row[mask].sum(), params)
    g_rest = flat_grad(per_row[~mask].sum(), params)
    out['important_rows'] = dict(
        rows=k50, rows_share=k50/len(c), exploit_share=.5, policy_weight_share=float(weight[mask].sum()/weight.sum()),
        loss_share=float(per_row[mask].sum()/total), grad_norm_important=float(g_imp.norm()),
        grad_norm_rest=float(g_rest.norm()),
        grad_norm_share=float(g_imp.norm()/(g_imp.norm()+g_rest.norm())),
        cosine=float(g_imp @ g_rest/(g_imp.norm()*g_rest.norm())))
    # Empirical-Fisher (Gram) spectrum on the rows of largest policy weight.
    w_rows = weight[index].numpy()
    top = np.argsort(-w_rows)[:rows_for_gram]
    J = torch.stack([flat_grad(per_row[tuple(x[i] for x in index)], params) for i in top])
    eig = torch.linalg.eigvalsh(J @ J.T).flip(0).clamp_min(0).numpy()
    rel = eig/eig[0]
    p = eig/eig.sum()
    out['gram'] = dict(rows=len(top), weight_share=float(w_rows[top].sum()/w_rows.sum()),
                       top_eig_share=float(p[0]), effective_rank=float(np.exp(-(p[p > 0]*np.log(p[p > 0])).sum())),
                       rank_1e6=int((rel > 1e-6).sum()), cond_1e6=float(eig[0]/eig[rel > 1e-6][-1]),
                       quantiles=[float(np.quantile(rel, q)) for q in (.5, .9, .99)])
    # Inherited Adam second moments versus the current full-loss gradient.
    adjust(fitter, original, None, weight, None, denominator, ranges)
    fitter.net.zero_grad(set_to_none=True)
    loss, _, _ = fitter.losses(tensors)
    loss.backward()
    fitter.losses = original
    adam = fitter.full
    beta2 = adam.param_groups[0]['betas'][1]
    ratios = {}
    for n, p in run.playing.named_parameters():
        s = adam.state.get(p)
        if s is None or p.grad is None:
            continue
        v = s['exp_avg_sq']/(1 - beta2**float(s['step']))
        r = (p.grad.abs()/(v.sqrt() + adam.param_groups[0]['eps'])).flatten()
        r = r[p.grad.flatten() != 0]
        ratios[n] = dict(median=float(r.median()) if len(r) else 0., q90=float(r.quantile(.9)) if len(r) else 0.,
                         step=float(s['step']))
    out['adam_gradient_to_second_moment'] = ratios
    run.playing.zero_grad(set_to_none=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=('lp13', 'lp3'), default='lp13')
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--gram-rows', type=int, default=256)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for label in args.labels:
        out = measure(args.game, label, args.seed, args.gram_rows)
        with args.output.open('a') as stream:
            stream.write(json.dumps(out, allow_nan=False)+'\n')
        print(json.dumps(dict(label=label, important=out['important_rows'], gram=out['gram'])), flush=True)


if __name__ == '__main__':
    main()
