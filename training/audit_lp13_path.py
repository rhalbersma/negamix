# SPDX-License-Identifier: BSL-1.0
"""Where saved LP13 students sit on the paths between the Phase A (LP-vertex) and Phase B teachers.

For each archived checkpoint the student's deployed own-context policy is compared with three exact paths
from the LP equilibrium A to the current B teacher average T (untrembled):
  behaviour    (1-t) A + t T row by row;
  logit        normalized A^(1-t) T^t row by row (softmax-coherent; zero entries floored at 1e-12);
  realization  the behaviour strategy of the realization-plan mixture (1-t) X_A + t X_T (an equilibrium).
For every path the closest point t_hat (teacher-reach-weighted TV) is found on a grid, together with the
distance to it and the exact exploitability there. Per-public-state progress toward the teacher
(coverage = 1 - TV(s, T) / TV(A, T) on states where A and T differ) measures how coherently the student moves."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_lp13_common import load_run, perturbed_policies, realization_weight, sequence_mixture
from audit_lp13_teacher import a_teacher

GRID = np.linspace(0., 1., 41)


def logit_path(A, T, t, counts):
    legal = np.arange(A.shape[1])[None, :] < counts[:, None]
    z = (1-t)*np.log(np.maximum(A, 1e-12)) + t*np.log(np.maximum(T, 1e-12))
    z = np.where(legal, z, -np.inf)
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p/p.sum(1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--labels', nargs='+', default=['A3R-096', 'BR-016', 'BR-032', 'BR-064', 'BR-080',
                                                        'frozen-080', 'delayed-016'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for label in args.labels:
        run, row, _ = load_run('lp13', label, args.seed)
        game, exact = run.game, run.backend.exploit
        counts = game.game.counts
        A, _, _ = a_teacher('lp13', game)
        T = run.snapshot.policy_target
        if label.startswith('A3R'):
            # At A the "teacher" is A itself; use the B teacher at 1,088 rounds (BR-064) as the far endpoint.
            other, _, _ = load_run('lp13', 'BR-064', args.seed)
            T = other.snapshot.policy_target
        s = perturbed_policies(run)[0]['autonomous_own']
        w = realization_weight(game, T)
        tv = lambda p, q: float((w*.5*np.abs(p-q).sum(1)).sum()/w.sum())
        paths = dict(behaviour=lambda t: (1-t)*A + t*T, logit=lambda t: logit_path(A, T, t, counts),
                     realization=lambda t: sequence_mixture(A, T, t, game.tree))
        out = dict(seed=args.seed, label=label, rounds=run.rounds, student_mbb=1e3*exact(s),
                   tv_student_A=tv(s, A), tv_student_T=tv(s, T), tv_A_T=tv(A, T), paths={})
        for name, f in paths.items():
            d = [tv(s, f(t)) for t in GRID]
            k = int(np.argmin(d))
            nc = [1e3*exact(f(t)) for t in GRID]
            out['paths'][name] = dict(t_hat=float(GRID[k]), distance=d[k], nc_at_t_hat=nc[k], peak_nc=max(nc),
                                      nc_curve=[round(x, 4) for x in nc[::4]])
        # Coherence: per (public state) progress toward the teacher.
        cover = []
        for o in range(len(game.seat)):
            m = game.row_obs == o
            wo = w[m]
            if wo.sum() <= 0:
                continue
            gap = (wo*.5*np.abs(A[m]-T[m]).sum(1)).sum()/wo.sum()
            if gap > .1:
                left = (wo*.5*np.abs(s[m]-T[m]).sum(1)).sum()/wo.sum()
                cover.append(1 - left/gap)
        cover = np.array(cover)
        out['coverage'] = dict(states=len(cover), q10=float(np.quantile(cover, .1)), median=float(np.median(cover)),
                               q90=float(np.quantile(cover, .9)), below_half=float((cover < .5).mean()))
        with args.output.open('a') as stream:
            stream.write(json.dumps(out, allow_nan=False)+'\n')
        print(label, args.seed, round(out['student_mbb'], 3), {k: (v['t_hat'], round(v['distance'], 4),
              round(v['nc_at_t_hat'], 2)) for k, v in out['paths'].items()}, out['coverage'], flush=True)


if __name__ == '__main__':
    main()
