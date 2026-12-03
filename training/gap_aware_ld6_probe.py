# SPDX-License-Identifier: BSL-1.0
"""Gap-aware fitting on LD6: a pre-fit gradient probe at Codex's original-recipe control (no fitting).

Runs against Codex's controller tree at 3591bd5 (training/ is not on this branch), with no checkout:

    git archive 3591bd5 training | tar x -C CODEX
    git archive 3591bd5 results/calibration/ld6-admission-diagnostics \\
        results/calibration/ld6-b-window-96 results/ld6-four-quadrant/q1-pdcfr+/1e-6.npz | tar x -C CODEX
    tar xzf CODEX/results/calibration/ld6-b-window-96/checkpoints.tar.gz -C RUNS
    cd CODEX && PYTHONPATH=training:$BRANCH/training python $BRANCH/training/gap_aware_ld6_probe.py RUNS CODEX SEED

For each certified Phase B checkpoint (the starting points of Codex's LD6 target factorial, 3591bd5), the probe
rebuilds the B continuation and the Played C teacher at alpha = 1/4096 exactly as the factorial does, restores the
model and Adam state, and measures *before any fit*:
  * the factorial's own per-head gradient diagnostics (`fitter.interference`), to tie the restored state to the
    archived rows (loss values and trunk norms);
  * the exact deployed exploitability of the teacher-conditioned context (explicit ranges, quantal perturbation
    with the snapshot's action values, eps and tau of the recipe), as a differentiable function of the network:
    NashConv / 2 with the best responses held at their argmax plans (Danskin subgradient), checked against the
    native-tree `exploit`;
  * the gradient norms of that gap on the factorial's parameter groups (trunk = transform + shared, strategic,
    policy head), their cosines with the imitation and belief gradients, and the same norms preconditioned by the
    restored persistent Adam second moments (the step the gap term would initially receive in the original
    schedule);
  * saturation: the share of the first-order gap reduction available at rows whose most gap-reducing action has
    policy-head probability below 1e-4 (the Leduc D1 mechanism: the logit gradient is the head probability times
    the advantage, and the deployment's quantal floor does not change that factor).
Nothing is fitted; no checkpoint, recipe or admission rule is changed.
"""
import json
from pathlib import Path
import random
import sys
from time import perf_counter

from numba import njit
import numpy as np
import torch

from audit_ld6_target_factorial import hybrid
from audit_ld6_target_sensitivity import teacher_target
from audit_ld6_transition import digest, restored
from calibration_state import load, verified
from generic_neural_tree import best_responses, forward
from negamix_nnue import distribution_kl
from nnue_loop import deployed_policy_log

ALPHA = 1/4096


@njit
def br_plan(p, tree, seat):
    """Best-response plan of `seat` against p: argmax action per own information set (first maximum), mirroring
    generic_neural_tree.best_responses."""
    _, owners, _, chance, payoff, seq, _, parent, counts, seats, width = tree
    reach = forward(p, tree)
    total = 0.
    weighted = np.zeros((len(counts), width))
    choice = np.full(len(counts), -1)
    for h in range(len(owners)):
        if owners[h] != -1:
            continue
        i, a = seq[seat, h]
        val = (1-2*seat)*chance[h]*reach[h, 1-seat]*payoff[h]
        if i < 0:
            total += val
        else:
            weighted[i, a] += val
    for i in range(len(counts)-1, -1, -1):
        if seats[i] != seat:
            continue
        best = 0
        for a in range(1, counts[i]):
            if weighted[i, a] > weighted[i, best]:
                best = a
        choice[i] = best
        v = weighted[i, best]
        j, a = parent[i]
        if j < 0:
            total += v
        else:
            weighted[j, a] += v
    return choice, total


class TorchTree:
    """Exact NashConv/2 of a behavioural profile on the materialized tree, differentiable in the profile rows,
    with each best response fixed at its argmax plan (a subgradient; exact in value)."""

    def __init__(self, tree):
        self.tree = tree
        children, owners, info, chance, payoff = tree[:5]
        H = len(owners)
        par = np.full(H, -1)
        act = np.full(H, -1)
        for a in range(children.shape[1]):
            c = children[:, a]
            ok = c >= 0
            par[c[ok]] = np.flatnonzero(ok)
            act[c[ok]] = a
        depth = np.zeros(H, dtype=np.int64)
        for h in range(1, H):                       # children follow their parents in index order
            depth[h] = depth[par[h]] + 1
        self.layers = []
        for d in range(1, depth.max() + 1):
            nodes = np.flatnonzero(depth == d)
            q = par[nodes]
            self.layers.append((torch.from_numpy(nodes), torch.from_numpy(q), torch.from_numpy(owners[q]),
                                torch.from_numpy(info[q]), torch.from_numpy(act[nodes])))
        self.leaves = torch.from_numpy(np.flatnonzero(owners == -1))
        self.weight = torch.from_numpy((chance*payoff)[owners == -1])
        self.H = H

    def reach(self, p, seat):
        r = torch.ones(self.H, dtype=p.dtype)
        for nodes, q, owner, info, a in self.layers:
            own = owner == seat
            factor = torch.where(own, p[info.clamp_min(0), a], torch.ones((), dtype=p.dtype))
            r = r.index_copy(0, nodes, r[q]*factor)
        return r

    def smoothed(self, p, rho):
        """Entropic surrogate (BR_0 + BR_1)/2: every best-response max replaced by rho log sum exp(./rho) (rho in
        native units; the root mass is 1). An upper bound on the exact value at every rho, converging as rho -> 0."""
        _, owners, _, chance, payoff, seq, _, parent, counts, seats, width = self.tree
        if not hasattr(self, 'levels'):
            self.levels = {}
            for s in (0, 1):
                n = len(counts)
                depth = np.zeros(n, dtype=np.int64)
                for i in range(n):                              # parents precede children
                    j = parent[i][0]
                    depth[i] = 0 if j < 0 else depth[j] + 1
                mine = np.flatnonzero(seats == s)
                levels = []
                for d in range(depth[mine].max(), -1, -1):
                    js = mine[depth[mine] == d]
                    levels.append((torch.from_numpy(js), torch.from_numpy(parent[js][:, 0]),
                                   torch.from_numpy(parent[js][:, 1])))
                leaf = owners == -1
                i, a = seq[s][leaf][:, 0], seq[s][leaf][:, 1]
                self.levels[s] = (levels, torch.from_numpy(i), torch.from_numpy(a))
            self.legal = torch.from_numpy(np.arange(width)[None, :] < counts[:, None])
        total = 0.
        for s in (0, 1):
            levels, li, la = self.levels[s]
            w = (1 - 2*s)*self.weight*self.reach(p, 1 - s)[self.leaves]
            n, A = self.legal.shape
            q = torch.zeros(n*A + 1, dtype=p.dtype)
            inside = li >= 0
            q = q.index_add(0, li[inside]*A + la[inside], w[inside])
            value = w[~inside].sum()
            for js, par, pa in levels:
                Q = q[:-1].reshape(n, A)[js].masked_fill(~self.legal[js], -torch.inf)
                best = rho*torch.logsumexp(Q/rho, 1) if rho > 0 else Q.max(1).values
                nested = par >= 0
                q = q.index_add(0, par[nested]*A + pa[nested], best[nested])
                value = value + best[~nested].sum()
            total = total + value
        return total/2

    def gap(self, p):
        """(BR_0 + BR_1)/2 against p (torch rows), plus the plans' native values for the check."""
        pn = p.detach().numpy()
        total = 0.
        native = []
        for s in (0, 1):
            choice, value = br_plan(pn, self.tree, s)
            native.append(value)
            plan = np.zeros_like(pn)
            mine = choice >= 0
            plan[np.flatnonzero(mine), choice[mine]] = 1.
            plan_reach = forward(plan, self.tree)[:, s]
            w = torch.from_numpy((1-2*s)*plan_reach[self.leaves.numpy()])*self.weight
            total = total + (w*self.reach(p, 1-s)[self.leaves]).sum()
        return total/2, native


def head_log_policy(game, out):
    rows = (torch.from_numpy(game.row_obs), torch.from_numpy(game.seat[game.row_obs]), torch.from_numpy(game.row_rank))
    logits = out['policy_logits'][rows]                     # only acting rows: every one has a legal action
    legal = torch.from_numpy(game.legal[game.row_obs])
    return torch.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=-1)


def deployed_tc(run, ranges, values):
    """Teacher-conditioned deployed rows (probabilities), differentiable: log((1 - eps) p_head + eps q), q = softmax(Q / tau)
    where Q is defined, uniform elsewhere; as `deployed_policy_log(..., 'snapshot', ...)`."""
    game, net, setup = run.game, run.playing, run.setup
    compat = torch.from_numpy(game.chance)
    type_mask = torch.from_numpy(np.stack((game.chance.sum(2) > 0, game.chance.sum(1) > 0), axis=1))
    out = net(game.features, compat, type_mask, torch.from_numpy(game.legal), ranges)
    logp = head_log_policy(game, out)
    A = logp.shape[1]
    legal = torch.from_numpy(game.legal[game.row_obs][:, :A])
    q, defined = values
    quantal = torch.log_softmax(torch.from_numpy(q/setup.tau).masked_fill(~legal, -torch.inf), -1)
    uniform = torch.log_softmax(torch.zeros(legal.shape, dtype=logp.dtype).masked_fill(~legal, -torch.inf), -1)
    comp = torch.where(torch.from_numpy(defined)[:, None], quantal, uniform)
    eps = setup.tremble
    return (1 - eps)*logp.exp() + eps*comp.exp(), logp     # probability rows (no log round trip at exact zeros)


GROUPS = dict(trunk=('transform.weight', 'transform_bias', 'shared.weight', 'shared.bias'),
              strategic=('strategic.weight', 'strategic.bias'), policy=('policy.weight', 'policy.bias'))


def grads(net, loss):
    named = dict(net.named_parameters())
    names = [n for g in GROUPS.values() for n in g]
    g = torch.autograd.grad(loss, [named[n] for n in names], retain_graph=True, allow_unused=True)
    return {n: (x if x is not None else torch.zeros_like(named[n])) for n, x in zip(names, g)}


def flat(gr, group):
    return torch.cat([gr[n].reshape(-1) for n in GROUPS[group]])


def preconditioned(gr, group, adam, net):
    """Norm of g / (sqrt(v_hat) + eps) over the group with the restored full-Adam second moments: the size of the
    first update direction this gradient would get in the original schedule (before momentum mixing)."""
    named = dict(net.named_parameters())
    beta2, eps = adam.param_groups[0]['betas'][1], adam.param_groups[0]['eps']
    total = 0.
    for n in GROUPS[group]:
        st = adam.state[named[n]]
        step = float(st['step'])
        vhat = st['exp_avg_sq']/(1 - beta2**step)
        total += float(((gr[n]/(vhat.sqrt() + eps))**2).sum())
    return total**.5


def probe(run, tensors, snapshot, label):
    game, net = run.game, run.playing
    tt = run._torch_tree
    p, logp = deployed_tc(run, tensors['ranges'], snapshot.action_values)
    # value check against the controller's own deployment
    ref, _ = deployed_policy_log(game, net, 'snapshot', run.setup, tensors['ranges'], snapshot.action_values)
    gap, native = tt.gap(p)
    exploit = run.backend.exploit(ref)
    native_br = best_responses(ref, game.tree)
    # the controller's terms on the same tensors
    _, terms, out = run.fitter.losses(tensors)
    gg, gi, gb = grads(net, gap), grads(net, terms['policy']), grads(net, terms['belief'])
    gv = grads(net, terms['value'])
    adam = run.fitter.full
    row = dict(context=label, gap=float(gap), exploit_native=exploit,
               max_row_abs_diff_vs_controller=float(np.abs(p.detach().numpy() - ref).max()),
               br_native=[float(x) for x in native_br], br_plan=[float(x) for x in native],
               loss=dict(policy=float(terms['policy']), belief=float(terms['belief']), value=float(terms['value'])))
    for group in GROUPS:
        g_gap, g_imi, g_bel, g_val = (flat(x, group) for x in (gg, gi, gb, gv))
        cos = lambda a, b: float(a @ b/(a.norm()*b.norm())) if a.norm() > 0 and b.norm() > 0 else 0.
        row[group] = dict(norm=dict(gap=float(g_gap.norm()), imitation=float(g_imi.norm()),
                                    belief=float(g_bel.norm()), value=float(g_val.norm())),
                          adam_preconditioned=dict(gap=preconditioned(gg, group, adam, net),
                                                   imitation=preconditioned(gi, group, adam, net),
                                                   belief=preconditioned(gb, group, adam, net),
                                                   value=preconditioned(gv, group, adam, net)),
                          cosine={'gap|imitation': cos(g_gap, g_imi), 'gap|belief': cos(g_gap, g_bel),
                                  'gap|value': cos(g_gap, g_val)})
    # the entropic surrogate: value bias and gradient size against the temperature
    row['smoothed'] = {}
    exact0 = float(tt.smoothed(p, 0.))
    row['smoothed_rho0_minus_gap'] = exact0 - float(gap)
    for rho in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        sm = tt.smoothed(p, rho)
        gs = grads(net, sm)
        row['smoothed'][f'{rho:g}'] = dict(bias=float(sm) - float(gap),
                                           **{group: dict(norm=float(flat(gs, group).norm()),
                                                          adam_preconditioned=preconditioned(gs, group, adam, net),
                                                          cosine_exact=float(flat(gs, group) @ flat(gg, group)
                                                                             / (flat(gs, group).norm()*flat(gg, group).norm())))
                                              for group in GROUPS})
    # saturation of the first-order gap reduction (gradient wrt the deployed rows)
    leaf = p.detach().clone().requires_grad_(True)
    g_rows = torch.autograd.grad(tt.gap(leaf)[0], leaf)[0].numpy()
    pd = leaf.detach().numpy()
    legal = game.legal[game.row_obs][:, :pd.shape[1]]
    adv = np.where(legal, g_rows - (pd*g_rows).sum(1, keepdims=True), np.inf)
    best = adv.argmin(1)
    potential = -adv[np.arange(len(best)), best]          # first-order gain of moving a row to its best action
    head = logp.detach().exp().numpy()[np.arange(len(best)), best]
    for cut in (1e-2, 1e-4, 1e-6):
        row[f'potential_share_head_below_{cut:g}'] = float(potential[head < cut].sum()/max(potential.sum(), 1e-300))
    row['potential_total'] = float(potential.sum())
    row['rows_with_potential'] = int((potential > 1e-12).sum())
    return row


def main():
    runs, codex, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    start = perf_counter()
    stage = load(codex/'results/calibration/ld6-b-window-96/matrix.json')['games']['ld6']['B']
    assert stage['status'] == 'Certified'
    source = stage['seeds'][str(seed)]['artifact']
    checkpoint = verified(runs, source)
    guard = {r['seed']: r for r in map(json.loads,
                                       (codex/'results/calibration/ld6-admission-diagnostics/guard.jsonl')
                                       .read_text().splitlines())}
    expected = next(t for t in guard[seed]['results']['tests'] if t['alpha'] == ALPHA)['trace']
    run, _, _ = restored(stage['identity']['config'], seed, 'C', checkpoint)
    saved = tuple(a.copy() for a in run.state)
    clock = run.rounds
    proposal = run.read(run.current_net)
    b = teacher_target(run, clock, saved, proposal, 'exact')
    c = teacher_target(run, clock, saved, proposal, 'played')
    teacher_digests = [digest(a) for a in run.state]
    run._torch_tree = TorchTree(run.game.tree)
    bt, ct = b.tensors(run.game), c.tensors(run.game)
    out = dict(seed=seed, source=source, codex_commit='3591bd5',
               teacher_digest_match=[x == y for x, y in zip(teacher_digests, expected['teacher_state'])],
               teacher_exploit=dict(B=run.backend.exploit(b.sigma), C=run.backend.exploit(c.sigma)),
               cells={})
    # the factorial's anchors: all-B with B inputs (B continuation control) and all-C with C inputs (Played)
    for name, bits, inp, snap in (('BBB|B', (0, 0, 0), 0, b), ('CCC|C', (1, 1, 1), 1, c),
                                  ('BCB|B', (0, 1, 0), 0, b), ('CBB|B', (1, 0, 0), 0, b)):
        tensors = hybrid(bt, ct, bits, inp)
        interference = run.fitter.interference(tensors)
        row = probe(run, tensors, snap, name)
        row['interference_loss'] = interference['loss']
        row['interference_trunk_grad_norm'] = interference['trunk']['grad_norm']
        # deployment readout with the C teacher's ranges and values (the factorial's teacher-conditioned score)
        ref, _ = deployed_policy_log(run.game, run.playing, 'snapshot', run.setup, ct['ranges'], c.action_values)
        row['teacher_conditioned_C_context_milli'] = 1e3*run.backend.exploit(ref)
        out['cells'][name] = row
        print(name, json.dumps(row, default=float)[:600], flush=True)
    out['seconds'] = perf_counter() - start
    print('RESULT', json.dumps(out, default=float), flush=True)


if __name__ == '__main__':
    main()
