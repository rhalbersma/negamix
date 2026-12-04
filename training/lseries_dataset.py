"""Deterministic, versioned frozen dataset of exact PBS -> typed value supervision (L1 infrastructure).
SPDX-License-Identifier: BSL-1.0.

Smoke-scale only (G-L0/3c).  The equilibrium selection is pluggable; the current HiGHS LP selection is a
**provisional reference**, not the agreed learning target (G5-EQ, #139, owns that decision).

Per example (one PBS at a public decision node):
* game, node, observation, public path, depth, trajectory id, split (train / validation by trajectory);
* raw ranges r[2, H]; normalized beliefs b[2, H] (uniform where a range is all zero, flagged);
* counterfactual masses M_0 = C r_1, M_1 = C^T r_0 (per type);
* typed counterfactual best-response values v[2, H] against the selected rival equilibrium (cf units);
  conditional values v / M where M > 0;
* mask[2, H] = (M > 0) — **never** derived from the own reach; own_zero[2, H] flags x = 0 separately;
* category: reached | rare_type | exact_zero_own | zero_rival_mass;
* selection provenance: selector name/version and solver residuals (primal-dual gap, leaf NashConv of the
  selected profile, worst counterfactual regret after completion).
Dataset hash: sha256 over the canonical bytes of every array (fixed order, float64 little-endian) plus the JSON
metadata; recorded in the manifest.
"""

import hashlib
import json
import sys
from dataclasses import dataclass

import numpy as np

from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, vstack

from lseries_closure import complete, cf_regret, lp_data, nashconv
from lseries_kernel import ExactLeafOracle, IterationSampler, PublicTree, Solver, Subgame, reaches, traverse
from lseries_kp3 import KP3PublicTree
from lseries_rng import Streams

SCHEMA = 'lseries-pbs-values/v1'          # G-L0/3c, deal='uniform_type' (archival fixtures)
SCHEMA_V2 = 'lseries-pbs-values/v2'       # G-L0/3d, persistent-deal self-play + realizability/selection fields


def typed_minima(oracle, node, b0, b1, seat, joint=None, tol=1e-9):
    """min over rival equilibria y in Y* of each own type's BR value B_h(y) (per unit rival mass, normalized beliefs):
    the right derivative V'(rho; e_h) of #142 EQ2 (the 'safe' value at zero own reach).  With ``joint`` (a boolean
    type mask), also min over Y* of sum_{h in joint} B_h; ``joint_gap`` = that minus the sum of individual minima
    is 0 iff one rival equilibrium attains all those minima simultaneously (an instance check, not a proof of
    O-EQ1).  Y* is relaxed by ``tol`` on the game value."""
    H = oracle.tree.hands
    A, cons, n = lp_data(oracle, node, b0, b1)
    ones = np.ones(H)
    Aown = lp_data(oracle, node, ones, b1)[0] if seat == 0 else lp_data(oracle, node, b0, ones)[0]
    if seat == 1:
        A, Aown = -A.T.tocsr(), -Aown.T.tocsr()
    (E, e, eh), (F, f, _) = cons[seat], cons[1 - seat]
    no, nr, nw = n[seat], n[1 - seat], E.shape[0]
    res = linprog(np.r_[np.zeros(nr), e], A_ub=hstack([A, -E.T]).tocsr(), b_ub=np.zeros(no),
                  A_eq=hstack([F, coo_matrix((F.shape[0], nw))]).tocsr(), b_eq=f,
                  bounds=[(0, None)] * nr + [(None, None)] * nw, method='highs')
    v = res.fun
    Z = lambda r, c: coo_matrix((r, c))
    A_ub = vstack([hstack([A, -E.T, Z(no, nw)]), hstack([Aown, Z(no, nw), -E.T]),
                   hstack([Z(1, nr), coo_matrix(e[None, :]), Z(1, nw)])]).tocsr()
    b_ub = np.r_[np.zeros(2 * no), v + tol * max(1., abs(v))]
    A_eq = hstack([F, Z(F.shape[0], 2 * nw)]).tocsr()
    bounds = [(0, None)] * nr + [(None, None)] * (2 * nw)

    def solve(weights):
        c = np.zeros(nr + 2 * nw)
        c[nr + nw + np.asarray(eh)] = weights
        r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=f, bounds=bounds, method='highs')
        if r.status != 0:
            raise RuntimeError(r.message)
        return r.fun

    mins = np.array([solve(np.eye(H)[h]) for h in range(H)])
    gap = None
    if joint is not None and np.any(joint):
        gap = float(solve(np.asarray(joint, float)) - mins[np.asarray(joint)].sum())
    return mins, gap


# ---------------------------------------------------------------- pluggable selection

@dataclass
class Selection:
    values: tuple            # (v0, v1) counterfactual BR values, cf units
    masks: tuple             # (M_0 > 0, M_1 > 0)
    residuals: dict


class LPHighsBRSelector:
    """Provisional reference: HiGHS sequence-form LP equilibrium; each type's value is its counterfactual BR
    value against the selected rival equilibrium (= #137-completed on-policy value).  Off-support types depend on
    which equilibrium HiGHS returns (#140 §5); this selector does not resolve that."""

    name = 'lp-highs-br'
    version = 'v1-provisional'

    def __init__(self, tree):
        self.tree = tree
        self.oracle = ExactLeafOracle(tree)

    def __call__(self, node, r0, r1):
        v0, v1, masks = self.oracle(node, r0, r1)
        H = self.tree.hands
        b = [x / x.sum() if x.sum() > 0 else np.full(H, 1. / H) for x in (r0, r1)]
        sub, eq, primal, dual = self.oracle.solve(node, *b)
        B = np.stack(b)
        c = eq
        for s in (0, 1):
            c, _ = complete(sub, B, c, s, 1e-9)
        residuals = dict(primal_dual_gap=abs(primal - dual), leaf_nashconv_normalized=nashconv(sub, B, eq),
                         completed_cf_regret=max(cf_regret(sub, B, c, s) for s in (0, 1)))
        # joint realizability: both seats' targets are the on-policy values of ONE completed profile pair (x*, y*)
        R = reaches(sub, B, c)
        res = 0.
        for s, mass, v, m in ((0, r1.sum(), v0, masks[0]), (1, r0.sum(), v1, masks[1])):
            on = mass * traverse(sub, R, c, s)[0][node]
            if (~m).any():
                res = max(res, float(np.abs(on - v)[~m].max()))
        residuals['joint_residual'] = res
        return Selection((v0, v1), masks, residuals)


SELECTORS = {LPHighsBRSelector.name: LPHighsBRSelector}


# ---------------------------------------------------------------- trajectories and variants

def trajectory(tree, k, entropy, horizon=2, T=16, deal='uniform_type', cache=None, max_subgames=None):
    """Public path from the root, each subgame solved by lcfr-upstream with exact leaves; the deployed played
    profile is drawn from the iteration stream of actor k, actions from the env stream.

    deal='uniform_type' (schema v1, G-L0/3c; archival): the acting type is redrawn uniformly at every decision.
      This is NOT self-play (G-L0/3d Part A): it ignores the posterior and can enter zero-probability public states.
    deal='persistent' (schema v2): one private deal (h0, h1) ~ chance per trajectory, drawn first from the env
      stream; every action is the acting seat's own type's action.  This is self-play under re-solving.
    ``cache`` (optional, ``lseries_trajectory.SolveCache``) memoizes the deterministic solves; draws are unchanged."""
    st = Streams(entropy, actor=k)
    oracle = ExactLeafOracle(tree)
    sampler = IterationSampler('played_only')
    H = tree.hands
    if deal == 'persistent':
        flat = tree.chance.ravel() / tree.chance.sum()
        d = int(st['env'].choice(H * H, p=flat))
        hands = (d // H, d % H)
    elif deal != 'uniform_type':
        raise ValueError(deal)
    node, r = 0, np.ones((2, H))
    out = []
    nsub = 0
    while tree.actor[node] >= 0 and (max_subgames is None or nsub < max_subgames):
        solver = cache(node, r) if cache is not None else Solver(Subgame(tree, node, horizon), r, oracle=oracle).run(T)
        prof = solver.profile(sampler.draw(T, st['iteration']))
        cur = node
        while cur in prof:
            out.append((cur, r.copy()))
            s = tree.actor[cur]
            typ = hands[s] if deal == 'persistent' else st['env'].integers(H)
            a = int(st['env'].choice(len(tree.children[cur]), p=prof[cur][typ]))
            r = r.copy()
            r[s] = r[s] * prof[cur][:, a]
            cur = tree.children[cur][a]
        node = cur
        nsub += 1
        if tree.actor[node] < 0 or r[0].sum() <= 0 or r[1].sum() <= 0:
            break
    return out, st


def variants(r, rng):
    """reached; rare type (1e-6 of the mean); exact-zero own type; zero rival mass for one seat."""
    H = r.shape[1]
    yield 'reached', r
    s, h = int(rng.integers(2)), int(rng.integers(H))
    x = r.copy(); x[s, h] = 1e-6 * r[s].mean(); yield 'rare_type', x
    x = r.copy(); x[s, h] = 0.; yield 'exact_zero_own', x
    x = r.copy(); x[1 - s] = 0.; yield 'zero_rival_mass', x


V2_FIELDS = ('typed_min', 'selection_excess', 'reached_kink', 'offsupport_min_joint_gap', 'joint_residual',
             'jointly_realizable')
JOINT_TOL = 1e-9          # relative, on the Lemma R1 joint residual
KINK_TOL = 1e-7           # relative, on value - min_{Y*}: certified non-uniqueness at a reached type


def build(game, trajectories, entropy, validation_every=4, deal='persistent'):
    """deal='persistent' -> schema v2 (default, G-L0/3d); deal='uniform_type' -> schema v1 bit-for-bit (archival)."""
    v2 = deal == 'persistent'
    tree = KP3PublicTree() if game == 'kp3' else PublicTree()
    selector = LPHighsBRSelector(tree)
    C = tree.chance
    rec = {k: [] for k in ('traj', 'split', 'node', 'obs', 'depth', 'category', 'ranges', 'beliefs', 'empty_range',
                           'mass', 'values', 'conditional', 'mask', 'own_zero', 'gap', 'leaf_nc', 'cf_regret')
           + (V2_FIELDS if v2 else ())}
    for k in range(trajectories):
        path, st = trajectory(tree, k, entropy, deal=deal)
        rng = np.random.default_rng([entropy, k, 7])
        split = 1 if k % validation_every == validation_every - 1 else 0
        for node, r in path:
            for cat, x in variants(r, rng):
                sel = selector(node, x[0], x[1])
                M = np.stack([C @ x[1], C.T @ x[0]])
                v = np.stack(sel.values)
                rec['traj'].append(k); rec['split'].append(split); rec['node'].append(node)
                rec['obs'].append(int(tree.obs[node])); rec['depth'].append(int(tree.depth[node]))
                rec['category'].append(cat); rec['ranges'].append(x)
                tot = x.sum(1, keepdims=True)
                rec['beliefs'].append(np.where(tot > 0, x / np.where(tot > 0, tot, 1.), 1. / tree.hands))
                rec['empty_range'].append(tot[:, 0] <= 0)
                rec['mass'].append(M); rec['values'].append(v)
                rec['conditional'].append(np.divide(v, M, out=np.zeros_like(v), where=M > 0))
                rec['mask'].append(M > 0); rec['own_zero'].append(x <= 0)
                rec['gap'].append(sel.residuals['primal_dual_gap'])
                rec['leaf_nc'].append(sel.residuals['leaf_nashconv_normalized'])
                rec['cf_regret'].append(sel.residuals['completed_cf_regret'])
                if v2:
                    extra(rec, selector.oracle, node, x, M, v, sel)
    arrays = {k: np.asarray(v) for k, v in rec.items()}
    meta = dict(schema=SCHEMA_V2 if v2 else SCHEMA, game=game, trajectories=trajectories, entropy=entropy,
                validation='trajectory k with k % {0} == {1}'.format(validation_every, validation_every - 1),
                selector=dict(name=selector.name, version=selector.version, status='provisional'),
                oracle=selector.oracle.version, examples=len(rec['node']),
                mask_rule='mask = rival counterfactual mass > 0; own reach never masks',
                value_units='counterfactual, seat units, chance absolute')
    if v2:
        meta.update(
            trajectory_sampler='persistent private deal ~ chance per trajectory (self-play under re-solving); '
                               'variants are deliberate coverage perturbations of on-trajectory PBSs',
            selection_fields=dict(
                typed_min='min over rival equilibria of each type BR value (cf units; #142 right derivative); '
                          'diagnostic only, NOT a target: coordinate-wise minima need not be jointly feasible',
                selection_excess='values - typed_min',
                reached_kink='reached type (own reach > 1e-9 of max, rival mass > 0) with selection_excess > '
                             '{} (relative): certified non-unique reached value (#142 EQ2 kink)'.format(KINK_TOL),
                offsupport_min_joint_gap='per seat: min over Y* of the summed off-support BR values minus the sum of '
                                         'their individual minima; 0 iff one rival equilibrium attains all (instance '
                                         'check only; O-EQ1 open in G5-EQ)',
                joint_residual='max |on-policy value of the single completed pair (x*, y*) - target| (cf units)',
                jointly_realizable='joint_residual <= {} * max(1, |values|): the whole target vector is realized by '
                                   'one equilibrium of the leaf subgame'.format(JOINT_TOL)))
    return arrays, meta


def extra(rec, oracle, node, x, M, v, sel):
    H = oracle.tree.hands
    tot = x.sum(1)
    b = [x[s] / tot[s] if tot[s] > 0 else np.full(H, 1. / H) for s in (0, 1)]
    tmin = np.full((2, H), np.nan)
    gap = np.full(2, np.nan)
    kink = np.zeros((2, H), bool)
    for s in (0, 1):
        mass = tot[1 - s]
        if mass <= 0.:
            continue
        reached = (x[s] > 1e-9 * x[s].max()) & (M[s] > 0) if tot[s] > 0 else np.zeros(H, bool)
        off = (M[s] > 0) & ~reached
        mins, g = typed_minima(oracle, node, b[0], b[1], s, joint=off if off.any() else None)
        tmin[s] = np.where(M[s] > 0, mass * mins, np.nan)
        if g is not None:
            gap[s] = mass * g
        scale = max(1., float(np.abs(v[s]).max()))
        kink[s] = reached & (v[s] - tmin[s] > KINK_TOL * scale)
    res = sel.residuals['joint_residual']
    rec['typed_min'].append(tmin)
    rec['selection_excess'].append(v - tmin)
    rec['reached_kink'].append(kink)
    rec['offsupport_min_joint_gap'].append(gap)
    rec['joint_residual'].append(res)
    rec['jointly_realizable'].append(res <= JOINT_TOL * max(1., float(np.abs(v).max())))


def digest(arrays, meta):
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = arrays[k]
        h.update(k.encode())
        if a.dtype.kind in 'US':
            h.update('\x00'.join(map(str, a.ravel())).encode())
        else:
            h.update(np.ascontiguousarray(a.astype('<f8') if a.dtype.kind == 'f' else a.astype('<i8')).tobytes())
    h.update(json.dumps(meta, sort_keys=True).encode())
    return h.hexdigest()


def main():
    out, game, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    deal = sys.argv[4] if len(sys.argv) > 4 else 'persistent'
    arrays, meta = build(game, n, entropy=20261209, deal=deal)
    meta['sha256'] = digest(arrays, {k: v for k, v in meta.items() if k != 'sha256'})
    np.savez_compressed(out + '.npz', **arrays)
    json.dump(meta, open(out + '.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
