# SPDX-License-Identifier: BSL-1.0
"""Exact localization of a saved student's exploitability (LP13, LP3, KP13).

For every deployment context the exact deployed (perturbed) policy is rebuilt and scored, the student's loss
against its own best responders is split exactly by information set against the teacher snapshot, and causal
row substitutions (teacher rows, or the same network's teacher-range rows: the range graft) are scored with
the exact best-response evaluator. The deployed checkpoint is never changed."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from audit_lp13_common import (CONTEXTS, concentration, group_sum, inheritance, load_run, observation_labels,
                               parity, perturbed_policies, realization_weight, teacher_decomposition)
from audit_lp13_teacher import a_teacher


def substitution(exact, base, donor, masks):
    out = {}
    start = exact(base)
    for name, mask in masks.items():
        test = base.copy()
        test[mask] = donor[mask]
        out[name] = start - exact(test)
    return out


def localize(run, row, top=32):
    game = run.game
    tree = game.tree
    exact = run.backend.exploit
    labels = observation_labels(game)
    teacher = run.snapshot.sigma
    policies, scored = perturbed_policies(run)
    for k, ctx in (('teacher_conditioned', 'snapshot'), ('autonomous_own', 'own'), ('autonomous_learned', 'learned')):
        assert abs(scored[f'deployed_{ctx}'] - row[k]) < 1e-12, (k, scored[f'deployed_{ctx}'], row[k])
    obs, rank, seat = game.row_obs, game.row_rank, game.seat[game.row_obs]
    rnd = np.array([labels[o]['round'] for o in obs])
    pot = np.array([labels[o]['pot'] for o in obs])
    board = np.array([labels[o]['board'] for o in obs])
    hist = np.array([labels[o]['history'] for o in obs])
    paired = (board == rank) & (rnd == 1)
    keys = dict(round=rnd, seat=seat, rank=rank, pot=pot, paired=paired.astype(int),
                round_rank=[f'{r}:{k}' for r, k in zip(rnd, rank)],
                history=[h.split('/')[-1] if r else h for h, r in zip(hist, rnd)])
    result = dict(teacher_exploit=exact(teacher), contexts={})
    previous, _, _ = a_teacher(game.name, game)
    previous_reach_zero = realization_weight(game, previous) <= 0
    weight = realization_weight(game, run.snapshot.policy_target)
    for name, p in policies.items():
        t = perf_counter()
        e = exact(p)
        c, regret, anchor = teacher_decomposition(p, teacher, tree)
        assert abs(anchor + c.sum() - e) < 1e-10
        ctx = dict(exploit=e, anchor=anchor, explained=float(c.sum()), concentration_infoset=concentration(c),
                   regret_concentration=concentration(regret),
                   by_observation=concentration(np.bincount(obs, weights=c, minlength=len(game.seat))))
        for key, values in keys.items():
            ctx[f'by_{key}'] = dict(sorted(group_sum(c, values).items(), key=lambda kv: -kv[1])[:24])
        order = np.argsort(-c)
        ctx['top_infosets'] = [dict(row=int(i), obs=int(obs[i]), rank=int(rank[i]), seat=int(seat[i]),
                                    round=int(rnd[i]), board=int(board[i]), history=str(hist[i]),
                                    contribution=float(c[i]), regret=float(regret[i]),
                                    tv=float(.5*np.abs(p[i]-teacher[i]).sum()),
                                    student=[round(float(x), 4) for x in p[i]],
                                    teacher=[round(float(x), 4) for x in teacher[i]]) for i in order[:top]]
        # Causal substitution (teacher graft) by group, by observation and by the leading infosets.
        masks = {f'round={r}': rnd == r for r in (0, 1)}
        masks |= {f'seat={s}': seat == s for s in (0, 1)}
        masks |= {f'rank={k}': rank == k for k in np.unique(rank)}
        masks |= {'paired': paired, 'unpaired_round1': (rnd == 1) & ~paired}
        for k in (8, 32, 128, 512):
            masks[f'top{k}_infosets'] = np.isin(np.arange(len(c)), order[:k])
        ctx['teacher_graft'] = substitution(exact, p, teacher, masks)
        single = []
        for o in np.unique(obs):
            m = obs == o
            test = p.copy(); test[m] = teacher[m]
            single.append((e - exact(test), int(o)))
        single.sort(reverse=True)
        patched, cumulative = p.copy(), []
        for gain, o in single[:top]:
            m = obs == o
            patched[m] = teacher[m]
            cumulative.append(dict(obs=o, single_gain=gain, label=labels[o], score=exact(patched)))
        ctx['teacher_graft_by_observation'] = cumulative
        ctx['observations_with_positive_single_gain'] = int(sum(g > 0 for g, _ in single))
        if name == 'autonomous_own':
            donor = policies['teacher_conditioned']
            ctx['range_graft'] = substitution(exact, p, donor, masks | {'all': np.ones(len(p), bool)})
        ctx['inheritance_from_A_teacher'] = inheritance(p, previous, teacher, c, weight)
        pos = np.clip(c, 0, None)
        ctx['loss_share_on_A_zero_reach_rows'] = float(pos[previous_reach_zero].sum()/pos.sum())
        ctx['seconds'] = perf_counter() - t
        result['contexts'][name] = ctx
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=('lp13', 'lp3'), default='lp13')
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--labels', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with args.output.open('a') as stream:
        for label in args.labels:
            run, row, _ = load_run(args.game, label, args.seed)
            _, _, ok = parity(run, row)
            assert ok
            out = dict(game=args.game, seed=args.seed, label=label, rounds=run.rounds, adam=run.fitter.adam_steps,
                       recorded={k: row[k] for k in CONTEXTS}, **localize(run, row))
            print(json.dumps(out, allow_nan=False), file=stream, flush=True)
            print(label, args.seed, {k: round(1e3*v['exploit'], 3) for k, v in out['contexts'].items()}, flush=True)


if __name__ == '__main__':
    main()
