# SPDX-License-Identifier: BSL-1.0
"""Shared loading helpers for the LP13 calibration audits (local, hash-verified checkpoints).

Every audit restores archived checkpoints read-only from `results/calibration/leduc-priority/checkpoints`
after verifying their SHA-256 against the trace row that produced them. Nothing under that directory is
ever written."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from audit_leduc_priority import cfg_for, evaluate, phase_snapshot
from calibration_neural import resume_metadata
from calibration_state import load
from nnue_loop import Setup

ROOT = Path(__file__).resolve().parents[1]
PRIORITY = ROOT/'results/calibration/leduc-priority'
CHECKPOINTS = PRIORITY/'checkpoints'
MATRIX = ROOT/'results/calibration/ld6-phase-c/matrix.json'
CONTEXTS = ('teacher_conditioned', 'autonomous_own', 'autonomous_learned')

# label -> (trace file pattern, recipe, fit, checkpoint file pattern); {seed} is substituted.
LP13 = {
    'A3R-096': ('leduc-lp13-range-{seed}.jsonl', 'A3R', 96, 'lp13-A3R-{seed}-096.pt.gz'),
    'BR-016': ('leduc-lp13-b-{seed}.jsonl', 'LP13-BR', 16, 'lp13-LP13-BR-{seed}-016.pt.gz'),
    'BR-032': ('leduc-lp13-b-window-{seed}.jsonl', 'LP13-BR', 32, 'lp13-LP13-BR-{seed}-032.pt.gz'),
    'BR-064': ('leduc-lp13-b-window-{seed}.jsonl', 'LP13-BR', 64, 'lp13-LP13-BR-{seed}-064.pt.gz'),
    'BR-080': ('leduc-lp13-b-moving-{seed}.jsonl', 'LP13-BR', 80, 'lp13-LP13-BR-{seed}-080.pt.gz'),
    'frozen-080': ('leduc-lp13-b-frozen-{seed}.jsonl', 'LP13-BR-frozen', 80, 'lp13-LP13-BR-frozen-{seed}-080.pt.gz'),
    'delayed-016': ('leduc-lp13-b-delayed-{seed}.jsonl', 'LP13-BR-delayed', 16,
                    'lp13-LP13-BR-delayed-{seed}-016.pt.gz'),
}
LP3 = {
    'B3-112': ('leduc-lp3-range-{seed}.jsonl', 'B3', 112, 'lp3-B3-{seed}-112.pt.gz'),
    'B3R-112': ('leduc-lp3-range-{seed}.jsonl', 'B3R', 112, 'lp3-B3R-{seed}-112.pt.gz'),
    'B3R-128': ('leduc-lp3-window-{seed}.jsonl', 'B3R', 128, 'lp3-B3R-{seed}-128.pt.gz'),
    'B3R-160': ('leduc-lp3-window-{seed}.jsonl', 'B3R', 160, 'lp3-B3R-{seed}-160.pt.gz'),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trace_row(game, label, seed):
    table = LP13 if game == 'lp13' else LP3
    trace, recipe, fit, _ = table[label]
    rows = [json.loads(line) for line in (PRIORITY/trace.format(seed=seed)).read_text().splitlines()]
    hit = [r for r in rows if r.get('fit') == fit and r.get('recipe') == recipe and r.get('checkpoint')]
    assert len(hit) == 1, (game, label, seed, len(hit))
    return hit[0], rows[0]


def checkpoint_path(game, label, seed):
    table = LP13 if game == 'lp13' else LP3
    row, _ = trace_row(game, label, seed)
    path = CHECKPOINTS/table[label][3].format(seed=seed)
    assert sha256(path) == row['checkpoint']['sha256'], f'checkpoint hash mismatch: {path}'
    return path, row


def load_run(game, label, seed, matrix=MATRIX, path=None, stage=None):
    """Restore an archived checkpoint as a fork with its own saved Setup; returns (run, trace row, raw data).
    With `path` the checkpoint is taken as given (e.g. a certified RUNS resume state) and the row is its
    saved progress."""
    torch.manual_seed(seed); np.random.seed(seed)
    stage = stage or ('A' if game == 'lp13' else 'B')
    record = load(matrix)['games'][game][stage]
    run, base = cfg_for(record['identity'], seed)
    if path is None:
        path, row = checkpoint_path(game, label, seed)
    else:
        row = None
    run.cold = tuple(x.copy() for x in run.state)      # the established cold teacher state (B entry)
    data = run.restore(path, fork=True)
    row = data['progress'] if row is None else row
    run.setup = run.fitter.setup = Setup(**data['setup'])
    resume_metadata(run, data['progress'])
    run.snapshot = phase_snapshot(run)
    return run, row, data


def parity(run, row, tolerance=1e-12):
    """Exact re-evaluation against the recorded trace row (native units)."""
    score = evaluate(run)
    keys = [k for k in (*CONTEXTS, 'exact_average', 'exact_current', 'teacher_average') if k in row]
    error = {k: abs(score[k]-row[k]) for k in keys}
    return score, error, max(error.values()) <= tolerance


# ----------------------------------------------------------------------------------------------------------------
# Generic exact diagnostics (any materialized two-player Benchmark game)

from generic_neural_tree import evaluate as tree_evaluate, forward  # noqa: E402
from audit_ld6_residual_routes import response  # noqa: E402


def observation_labels(game):
    """Per public observation: betting round, board rank (-1 before the board), betting history and pot."""
    n = len(game.seat)
    labels = [dict(round=0, board=-1, history='', pot=2) for _ in range(n)]
    if getattr(game, 'name', '') not in ('lp3', 'lp13', 'leduc'):
        for o in range(n):
            chain, (p, a) = [], game.parent[o]
            while p >= 0:
                chain.append(str(a))
                p, a = game.parent[p]
            labels[o]['history'] = ''.join(reversed(chain))
        return labels
    from standard_leduc_spectral import standard
    from generic_leduc_games import LEDUC_RANKS
    std = standard(LEDUC_RANKS[game.name])
    public = {int(h): i for i, h in enumerate(std.ids)}

    def walk(h, history, chips, owing):
        owner = std.owner[h]
        if owner == -1:
            return
        if owner == -2:
            for child in std.ch[h]:
                walk(child, history + '/', chips, False)
            return
        o = public[h]
        labels[o].update(round=int(std.pub[h] >= 0), board=int(std.pub[h]), history=history, pot=int(sum(chips)))
        kinds = ('f', 'c', 'r') if owing else ('k', 'r')
        bet = 2 if std.pub[h] < 0 else 4
        for kind, child in zip(kinds, std.ch[h]):
            paid = list(chips)
            other = 1 - owner
            if kind in ('c', 'r'):
                paid[owner] = paid[other]
            if kind == 'r':
                paid[owner] += bet
            walk(child, history + kind, tuple(paid), kind == 'r')

    walk(0, '', (1, 1), False)
    return labels


def perturbed_policies(run):
    """Deployed (perturbed) rows in the three belief contexts, exactly as `measure` scores them."""
    from nnue_loop import measure_perturbed
    snapshot = run.snapshot
    tens = snapshot.tensors(run.game)
    row = {}
    with torch.no_grad():
        policies, _ = measure_perturbed(run, snapshot, tens, row, 'own')
    return {'teacher_conditioned': policies['snapshot'], 'autonomous_own': policies['own'],
            'autonomous_learned': policies['learned']}, row


def own_reach(profile, tree):
    """Own realization reach of each information set (perfect recall: one value per set)."""
    reps, seats = tree[6], tree[9]
    reach = forward(profile, tree)
    return reach[reps, seats]


def teacher_decomposition(profile, teacher, tree):
    """Exact performance-difference split of the student's loss against its own best responder.

    For each seat d, b = BR(profile_d) and u_d(T_d, b) - u_d(p_d, b) = sum_{I in d} c(I) with
    c(I) = pi^T_d(I) <T(I) - p(I), q^p_b(I)>, q the counterfactual action values of seat d under (p_d, b).
    Exploitability (mean of both best-response values) then equals anchor + sum c / 2 with
    anchor = -sum_d u_d(T_d, b_d) / 2 <= the teacher's exploitability against the same responders.
    Also returns the own-reach-weighted immediate regret of p against b (a ranking proxy)."""
    _, owners, _, _, _, _, reps, _, counts, seats, width = tree
    contribution = np.zeros(len(counts))
    regret = np.zeros(len(counts))
    anchor = 0.
    t_reach = own_reach(teacher, tree)
    p_reach = own_reach(profile, tree)
    for d in (0, 1):
        b, _ = response(profile, tree, 1 - d)
        joint = profile.copy()
        mine = seats == d
        joint[~mine] = b[~mine]
        q, value = tree_evaluate(joint, forward(joint, tree), tree, d)
        mixed = joint.copy()
        mixed[mine] = teacher[mine]
        _, value_teacher = tree_evaluate(mixed, forward(mixed, tree), tree, d)
        v = (profile*q).sum(1)
        c = t_reach*((teacher - profile)*q).sum(1)
        legal = np.arange(width)[None, :] < counts[:, None]
        best = np.where(legal, q, -np.inf).max(1)
        contribution[mine] = c[mine]
        regret[mine] = (p_reach*(best - v))[mine]
        # Values from `evaluate` are in seat-0 orientation; convert to seat d.
        u_p, u_t = (1-2*d)*value, (1-2*d)*value_teacher
        assert abs((u_t - u_p) - c[mine].sum()) < 1e-10, (u_t - u_p, c[mine].sum())
        anchor += -u_t/2
    return contribution/2, regret/2, anchor


def concentration(values, fractions=(.5, .8, .9)):
    """How many of the largest positive entries carry each fraction of the positive total."""
    pos = np.sort(np.clip(values, 0, None))[::-1]
    total = pos.sum()
    if total <= 0:
        return {f'n{int(100*f)}': 0 for f in fractions} | dict(positive_total=0., count=int(len(values)))
    cum = np.cumsum(pos)/total
    out = {f'n{int(100*f)}': int(np.searchsorted(cum, f) + 1) for f in fractions}
    return out | dict(positive_total=float(total), negative_total=float(np.clip(values, None, 0).sum()),
                      count=int(len(values)), top1pct_share=float(cum[max(0, int(.01*len(values))-1)]))


def group_sum(values, keys):
    out = {}
    for k, v in zip(keys, values):
        k = k.item() if hasattr(k, 'item') else k
        out[str(k)] = out.get(str(k), 0.) + float(v)
    return out


def realization_weight(game, sigma):
    """chance x own realization reach of every information-set row (the B3 policy weight, unpadded)."""
    _, owners, info, chance, *_ = game.tree
    reach = forward(sigma, game.tree)
    rows = owners >= 0
    return np.bincount(info[rows], weights=chance[rows]*reach[rows, owners[rows]], minlength=len(game.row_obs))


def sequence_mixture(first, second, weight, tree):
    """Behaviour strategy of the realization-plan mixture (1-w) x_first + w x_second (an equilibrium whenever
    both are, in a two-player zero-sum game), as opposed to the row-wise behaviour mixture."""
    a, b = own_reach(first, tree), own_reach(second, tree)
    num = (1-weight)*a[:, None]*first + weight*b[:, None]*second
    den = (1-weight)*a + weight*b
    out = (1-weight)*first + weight*second
    ok = den > 0
    out[ok] = num[ok]/den[ok, None]
    return out


def row_difficulty(game, sigma, weight=None):
    """Entropy, support and near-determinism of the legal rows of a policy, unweighted and reach-weighted."""
    counts = game.game.counts
    legal = np.arange(sigma.shape[1])[None, :] < counts[:, None]
    p = np.where(legal, sigma, 0.)
    with np.errstate(divide='ignore', invalid='ignore'):
        ent = -np.where(p > 0, p*np.log(p), 0.).sum(1)
    multi = counts > 1
    support = (p > 1e-3).sum(1)
    tiny = np.where((p > 0) & (p < 1e-3), 1, 0).sum(1) > 0
    near = p.max(1) > .99
    if weight is None:
        weight = realization_weight(game, sigma)
    w = np.where(multi, weight, 0.)
    w = w/w.sum()
    return dict(rows=int(multi.sum()), entropy_mean=float(ent[multi].mean()),
                entropy_weighted=float((w*ent).sum()),
                mixed_share=float((support[multi] > 1).mean()), mixed_share_weighted=float((w*(support > 1)).sum()),
                near_deterministic_share=float(near[multi].mean()),
                near_deterministic_weighted=float((w*near).sum()),
                tiny_probability_share=float(tiny[multi].mean()),
                zero_reach_share=float((weight[multi] <= 0).mean()),
                weight_effective_rows=float(1/(w**2).sum()),
                weight_top10pct_share=float(np.sort(w)[::-1][:max(1, int(.1*multi.sum()))].sum()))


def observation_sensitivity(exact, game, sigma, eta=.01):
    """Exact exploitability increase per unit uniform tremble eta at each public observation."""
    counts = game.game.counts
    legal = (np.arange(sigma.shape[1])[None, :] < counts[:, None]).astype(float)
    uniform = legal/legal.sum(1, keepdims=True)
    base = exact(sigma)
    out = np.zeros(len(game.seat))
    for o in range(len(game.seat)):
        m = game.row_obs == o
        test = sigma.copy()
        test[m] = (1-eta)*sigma[m] + eta*uniform[m]
        out[o] = (exact(test) - base)/eta
    return out


def inheritance(student, previous, teacher, contribution, weight):
    """Where the student sits between the previous phase's teacher and the current one.

    alpha = <s - T, P - T> / |P - T|^2 per row (0: at the current teacher, 1: still at the previous one),
    averaged with the current teacher's realization weight over rows that differ by more than 0.1 TV;
    also the share of the exact loss decomposition carried by those rows and by rows the previous teacher
    never reached itself."""
    diff = previous - teacher
    norm = (diff**2).sum(1)
    tv_pt = .5*np.abs(diff).sum(1)
    moved = tv_pt > .1
    alpha = np.where(norm > 0, ((student - teacher)*diff).sum(1)/np.where(norm > 0, norm, 1.), 0.)
    w = weight*moved
    pos = np.clip(contribution, 0, None)
    return dict(rows_moved=int(moved.sum()), weight_moved_share=float(w.sum()/weight.sum()),
                alpha_weighted=float((w*alpha).sum()/w.sum()), alpha_median=float(np.median(alpha[moved])),
                loss_share_moved=float(pos[moved].sum()/pos.sum()),
                tv_to_previous_weighted=float((weight*.5*np.abs(student-previous).sum(1)).sum()/weight.sum()),
                tv_to_teacher_weighted=float((weight*.5*np.abs(student-teacher).sum(1)).sum()/weight.sum()))
