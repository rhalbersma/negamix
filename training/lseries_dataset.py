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

from lseries_closure import complete, cf_regret, nashconv
from lseries_kernel import ExactLeafOracle, IterationSampler, PublicTree, Solver, Subgame, reaches, traverse
from lseries_kp3 import KP3PublicTree
from lseries_rng import Streams

SCHEMA = 'lseries-pbs-values/v1'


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
        return Selection((v0, v1), masks, residuals)


SELECTORS = {LPHighsBRSelector.name: LPHighsBRSelector}


# ---------------------------------------------------------------- trajectories and variants

def trajectory(tree, k, entropy, horizon=2, T=16):
    """Public path from the root, each subgame solved by lcfr-upstream with exact leaves; the deployed played
    profile and the walk are drawn from the iteration and env streams of actor k."""
    st = Streams(entropy, actor=k)
    oracle = ExactLeafOracle(tree)
    sampler = IterationSampler('played_only')
    node, r = 0, np.ones((2, tree.hands))
    out = []
    while tree.actor[node] >= 0:
        sub = Subgame(tree, node, horizon)
        prof = Solver(sub, r, oracle=oracle).run(T).profile(sampler.draw(T, st['iteration']))
        cur = node
        while cur in prof:
            out.append((cur, r.copy()))
            s = tree.actor[cur]
            deal = st['env'].integers(tree.hands)            # the acting type whose action is sampled
            a = int(st['env'].choice(len(tree.children[cur]), p=prof[cur][deal]))
            r = r.copy()
            r[s] = r[s] * prof[cur][:, a]
            cur = tree.children[cur][a]
        node = cur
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


def build(game, trajectories, entropy, validation_every=4):
    tree = KP3PublicTree() if game == 'kp3' else PublicTree()
    selector = LPHighsBRSelector(tree)
    C = tree.chance
    rec = {k: [] for k in ('traj', 'split', 'node', 'obs', 'depth', 'category', 'ranges', 'beliefs', 'empty_range',
                           'mass', 'values', 'conditional', 'mask', 'own_zero', 'gap', 'leaf_nc', 'cf_regret')}
    for k in range(trajectories):
        path, st = trajectory(tree, k, entropy)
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
    arrays = {k: np.asarray(v) for k, v in rec.items()}
    meta = dict(schema=SCHEMA, game=game, trajectories=trajectories, entropy=entropy,
                validation='trajectory k with k % {0} == {1}'.format(validation_every, validation_every - 1),
                selector=dict(name=selector.name, version=selector.version, status='provisional'),
                oracle=selector.oracle.version, examples=len(rec['node']),
                mask_rule='mask = rival counterfactual mass > 0; own reach never masks',
                value_units='counterfactual, seat units, chance absolute')
    return arrays, meta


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
    arrays, meta = build(game, n, entropy=20261209)
    meta['sha256'] = digest(arrays, {k: v for k, v in meta.items() if k != 'sha256'})
    np.savez_compressed(out + '.npz', **arrays)
    json.dump(meta, open(out + '.json', 'w'), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
