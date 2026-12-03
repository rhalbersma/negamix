# SPDX-License-Identifier: BSL-1.0
"""S7b: controlled retraining of the three-headed NegamixNNUE on search contexts.

Architecture, heads, belief representation (dense joint input for Leduc, factorized for LD6) and the fitting recipe
family are #64/#71's: persistent Adam, fits of 128 steps (64 full-network steps at lr, then 64 sparse
embedding-only steps at 0.3 lr with the token mask), cosine within each half, lr = 1e-3 (1 + R/16)^-1/2 with R the
schedule round count, R = 17 x fit (the schedule from its start). Every arm starts from the same frozen phase-E
checkpoint of its seed (0 or 42) and runs the same number of fits, steps and rows per step (matched compute). In the
dataset regime a fresh batch is drawn every step (`resample`). Only the data drawn differs:

  eq        the original equilibrium-only distribution: every row is a public state of the game in the context of
            the high-accuracy reference equilibrium, with the checkpoint's own perturbation (snapshot_targets) and
            phase-E convention (learned ranges in the strategic layer, belief, value and policy losses);
  search    rows of S7a train-split contexts (search, rare, forced): every public state of the context's subtree in the
            ranges propagated from the boundary with the exact target continuation; policy targets everywhere,
            value targets (on-policy typed conditional values / scale) at the boundary state, no belief loss (the
            ranges are given to the network, as in search);
  mixed     half eq rows, half search rows per fit;
  weighted  as mixed, search rows drawn with weight (1 + 3 [rare or forced]) (1 + [rejected]) (rows_below /
            mean rows_below)^(1/2), fixed in advance;
  mixed-br  (S7f) as mixed, but the boundary value targets of search rows are the typed best-response values (`br`)
            instead of the on-policy values.
Rows are drawn with replacement, numpy default_rng(seed) per arm, a fresh batch every step (`resample`; the
first recipe, archived in s7b/recipe-v1, drew one batch per fit).
"""

from argparse import ArgumentParser
import gzip
import json
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from negamix_nnue import playing_loss
from neural_boundary import BASES, FrozenNetwork
from nnue_loop import snapshot_targets

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT/'results'/'native-search'/'s7'/'s7a'
ARMS = ('eq', 'search', 'mixed', 'weighted', 'mixed-br')
CUTS = {'leduc': ('round', 'd2', 'd4', 'd5'), 'ld6': ('d2', 'd4')}
KINDS = ('equilibrium', 'search', 'rare-tiny', 'rare-zero', 'forced', 'perturbed', 'dirichlet')
SPLITS = ('train', 'heldout', 'test', 'benchmark')
RECIPE = dict(leduc=dict(fits=128, steps=128, batch=512, resample=True, R0=0),
              ld6=dict(fits=32, steps=128, batch=256, resample=True, R0=0))
R0, R_STEP = 0, 17


def duplicates(d):
    """Contexts outside the train split whose input (observation, ranges) equals a train-split input. Trajectories
    are disjoint by seed, but degenerate ranges can coincide (e.g. one type with all mass early on); such contexts are
    excluded from every evaluation."""
    train = d['split'] == SPLITS.index('train')
    seen = {(int(d['observation'][k]), d['range'][k].tobytes()) for k in np.flatnonzero(train)}
    return np.array([not train[k] and (int(d['observation'][k]), d['range'][k].tobytes()) in seen
                     for k in range(len(train))])


def load_contexts(game, cuts=None, data_dir=None):
    out = {}
    for cut in cuts or CUTS[game]:
        with np.load(Path(data_dir or DATA)/f'{game}-{cut}.npz') as d:
            out[cut] = {k: d[k] for k in d.files}
    return out


def context_rows(net, obs, ranges, rows, policy, onpolicy, mass):
    """Training rows of one context: every public state of the boundary state's subtree with ranges propagated from
    the boundary by the target continuation (exactly as `FrozenNetwork.reconstruct` propagates the network's own)."""
    g = net.game
    T, A = net.T, net.A
    dense = {}
    for i, p in zip(rows, policy):
        o = int(g.row_obs[i])
        dense.setdefault(o, np.zeros((T, A)))[int(g.row_rank[i])] = p
    present = {}
    for i in rows:
        present.setdefault(int(g.row_obs[i]), []).append(int(g.row_rank[i]))
    reach = {obs: ranges.copy()}
    out = []
    for level in net.subtree(obs):
        for o in level:
            if o != obs:
                prev, a = g.parent[o]
                r = np.empty((2, T))
                for s in (0, 1):
                    r[s] = reach[prev][s, net.prefix[o, s]] if net.prefix is not None else reach[prev][s]
                actor = g.seat[prev]
                pt = net.prefix[o, actor] if net.prefix is not None else np.arange(T)
                r[actor] = r[actor]*dense[prev][pt, a]
                reach[o] = r
            pw = np.zeros(T)
            pw[present.get(o, [])] = 1.
            row = dict(obs=o, ranges=reach[o]*net.type_mask[o], policy=dense.get(o, np.zeros((T, A))), pweight=pw)
            if o == obs:
                row['values'] = onpolicy/net.scale
                row['vweight'] = ((mass > 0) & net.type_mask[o]).astype(float)
            out.append(row)
    return out


class SearchRows:
    """All training rows of a set of contexts, float32, acting-seat policy only."""

    def __init__(self, net, contexts, select, weight_fn=None, value_key='onpolicy'):
        T, A = net.T, net.A
        obs, ranges, policy, pweight, values, vweight, source = [], [], [], [], [], [], []
        weights = []
        for cut, d in contexts.items():
            idx = np.flatnonzero(select(d))
            off = d['policy_offset']
            for k in idx:
                rows = d['policy_rows'][off[k]:off[k + 1]]
                pol = d['policy'][off[k]:off[k + 1]].astype(float)
                w = 1. if weight_fn is None else weight_fn(d, k)
                for r in context_rows(net, int(d['observation'][k]), d['range'][k], rows, pol, d[value_key][k], d['mass'][k]):
                    obs.append(r['obs'])
                    ranges.append(r['ranges'].astype(np.float32))
                    policy.append(r['policy'].astype(np.float32))
                    pweight.append(r['pweight'].astype(np.float32))
                    values.append(r.get('values', np.zeros((2, T))).astype(np.float32))
                    vweight.append(r.get('vweight', np.zeros((2, T))).astype(np.float32))
                    source.append((cut, int(k)))
                    weights.append(w)
        self.obs = np.asarray(obs)
        self.ranges, self.policy = np.stack(ranges), np.stack(policy)
        self.pweight, self.values, self.vweight = np.stack(pweight), np.stack(values), np.stack(vweight)
        self.weights = np.asarray(weights)
        self.source = source
        self.contexts = int(sum(np.sum(select(d)) for d in contexts.values()))

    def __len__(self):
        return len(self.obs)

    def bytes(self):
        return sum(x.nbytes for x in (self.obs, self.ranges, self.policy, self.pweight, self.values, self.vweight))


def weighting(d, k):
    kind = KINDS[d['kind'][k]]
    rare = kind in ('rare-tiny', 'rare-zero', 'forced')
    return (1. + 3.*rare)*(1. + float(d['rejected'][k] == 1))*np.sqrt(d['rows_below'][k]/d['rows_below'].mean())


def train_select(d):
    kinds = d['kind']
    return (d['split'] == SPLITS.index('train')) & (kinds != KINDS.index('equilibrium'))


class Trainer:
    def __init__(self, game, seed, arm, data=None, recipe=None, data_dir=None):
        self.game, self.seed, self.arm = game, seed, arm
        self.base = BASES[(game, seed)]
        self.frozen = FrozenNetwork(ROOT/self.base)
        self.net = self.frozen.net
        self.net.train()
        self.net.requires_grad_(True)
        self.recipe = dict(RECIPE[game], **(recipe or {}))
        g = self.frozen.game
        ref = np.load(ROOT/'results'/'native-search'/'reference'/f'{game}.npz')['policy']
        setup = self.frozen.run.setup
        self.phase = setup.phase
        self.eq = snapshot_targets(g, ref, setup.tremble, setup).tensors(g)
        self.search = None
        if arm != 'eq':
            contexts = data if data is not None else load_contexts(game, data_dir=data_dir)
            self.search = SearchRows(self.frozen, contexts, train_select, weighting if arm == 'weighted' else None,
                                     'br' if arm == 'mixed-br' else 'onpolicy')
        self.data_dir = str(data_dir or DATA)
        self.rng = np.random.default_rng(seed)
        token_mask = torch.zeros_like(self.net.transform.weight[:, :1])
        token_mask[torch.from_numpy(g.tokens.ravel())] = 1.
        self.token_mask = token_mask
        self.full = self.sparse = None
        self.log = []

    # ---------------------------------------------------------------- batches
    def eq_batch(self, n):
        idx = self.rng.integers(0, len(self.frozen.game.seat), n)
        t = self.eq
        g = self.frozen.game
        sel = lambda x: None if x is None else (tuple(c[idx] for c in x) if isinstance(x, tuple) else x[idx])
        return dict(obs=idx, compatibility=sel(t['compatibility']), type_mask=t['type_mask'][idx], legal=t['legal'][idx],
                    ranges=t['ranges'][idx], joint=sel(t['joint']), belief_factors=sel(t['belief_factors']),
                    belief_weight=t['belief_weight'][idx], values=t['values'][idx], value_weight=t['value_weight'][idx],
                    policy=t['policy'][idx], policy_weight=t['policy_weight'][idx], features=g.features.subset(torch.from_numpy(idx)))

    def search_batch(self, n):
        S = self.search
        p = S.weights/S.weights.sum()
        idx = self.rng.choice(len(S), n, p=p) if self.arm == 'weighted' else self.rng.integers(0, len(S), n)
        g, net = self.frozen.game, self.frozen
        obs = S.obs[idx]
        T, A = net.T, net.A
        policy = np.zeros((n, 2, T, A))
        pweight = np.zeros((n, 2, T))
        seats = g.seat[obs]
        policy[np.arange(n), seats] = S.policy[idx]
        pweight[np.arange(n), seats] = S.pweight[idx]
        if net.factors is not None:
            compat = tuple(torch.from_numpy(c[obs]) for c in net.factors)
            joint, factors = None, torch.zeros((n, 2, T), dtype=torch.float64)
        else:
            compat = torch.from_numpy(g.chance[obs])
            joint, factors = torch.zeros((n, T, T), dtype=torch.float64), None
        return dict(obs=obs, compatibility=compat, type_mask=torch.from_numpy(net.type_mask[obs]),
                    legal=torch.from_numpy(g.legal[obs]), ranges=torch.from_numpy(S.ranges[idx].astype(float)),
                    joint=joint, belief_factors=factors, belief_weight=torch.zeros(n, dtype=torch.float64),
                    values=torch.from_numpy(S.values[idx].astype(float)), value_weight=torch.from_numpy(S.vweight[idx].astype(float)),
                    policy=torch.from_numpy(policy), policy_weight=torch.from_numpy(pweight),
                    features=g.features.subset(torch.from_numpy(obs)))

    # ---------------------------------------------------------------- loss
    def loss(self, b, search):
        net = self.net
        if search or self.phase not in ('D', 'E'):
            out = net(b['features'], b['compatibility'], b['type_mask'], b['legal'], b['ranges'], need_joint=False)
            if not search:   # phase A-C: belief head supervised through its learned joint
                learned = net(b['features'], b['compatibility'], b['type_mask'], b['legal'], need_joint=False)
                out = dict(out, joint=learned['joint'], factors=learned['factors'])
        else:
            out = net(b['features'], b['compatibility'], b['type_mask'], b['legal'], None, need_joint=False)
        total, terms = playing_loss(out, b['joint'], b['values'], b['policy'], b['belief_weight'], b['value_weight'],
                                    b['policy_weight'], target_factors=b['belief_factors'])
        return total, terms

    def batches(self):
        B = self.recipe['batch']
        if self.arm == 'eq':
            return [(self.eq_batch(B), False, 1.)]
        if self.arm == 'search':
            return [(self.search_batch(B), True, 1.)]
        return [(self.eq_batch(B//2), False, .5), (self.search_batch(B - B//2), True, .5)]

    def fit(self, k):
        net = self.net
        steps = self.recipe['steps']
        groups = self.batches()
        lr = 1e-3*(1. + (self.recipe.get('R0', R0) + R_STEP*k)/16.)**-.5
        if self.full is None:
            self.full = torch.optim.Adam(net.parameters(), lr=lr)
            self.sparse = torch.optim.Adam([net.transform.weight], lr=.3*lr)
        joint = steps//2
        adam = self.full
        for j in range(steps):
            if j == joint:
                net.requires_grad_(False)
                net.transform.weight.requires_grad_(True)
                adam = self.sparse
            scale, phase = (lr, j/max(1, joint - 1)) if j < joint else (.3*lr, (j - joint)/max(1, steps - joint - 1))
            adam.param_groups[0]['lr'] = scale*.5*(1 + cos(pi*phase))
            adam.zero_grad(set_to_none=True)
            if self.recipe.get('resample') and j > 0:   # a fresh batch every step (dataset regime)
                groups = self.batches()
            total = 0.
            terms = {}
            for b, search, f in groups:
                t, tm = self.loss(b, search)
                total = total + f*t
                for name, v in tm.items():
                    terms[f"{'search' if search else 'eq'}_{name}"] = float(v.detach())
            total.backward()
            if j >= joint:
                net.transform.weight.grad.mul_(self.token_mask)
            adam.step()
        net.requires_grad_(True)
        self.log.append(dict(fit=k, lr=lr, loss=float(total.detach()), **terms))

    def run(self, output):
        t0 = perf_counter()
        for k in range(self.recipe['fits']):
            self.fit(k)
        seconds = perf_counter() - t0
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(output, 'wb', compresslevel=6) as s:
            torch.save(self.net.state_dict(), s)
        meta = dict(game=self.game, seed=self.seed, arm=self.arm, base=self.base, phase=self.phase, recipe=self.recipe,
                    data=getattr(self, 'data_dir', None),
                    adam_steps=self.recipe['fits']*self.recipe['steps'],
                    rows_seen=self.recipe['fits']*self.recipe['steps']*self.recipe['batch'],
                    search_rows=0 if self.search is None else len(self.search),
                    search_contexts=0 if self.search is None else self.search.contexts,
                    search_row_bytes=0 if self.search is None else self.search.bytes(),
                    schedule=dict(R0=R0, R_step=R_STEP), seconds=seconds, log=self.log,
                    checkpoint_bytes=output.stat().st_size)
        output.with_suffix('').with_suffix('.json').write_text(json.dumps(meta, indent=1) + '\n')
        return meta


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--output', required=True)
    parser.add_argument('--data', default=None, help='S7a dataset directory (default results/native-search/s7/s7a)')
    args = parser.parse_args()
    meta = Trainer(args.game, args.seed, args.arm, data_dir=args.data).run(args.output)
    print(args.game, args.seed, args.arm, f"{meta['seconds']:.0f}s", meta['log'][-1], flush=True)


if __name__ == '__main__':
    main()
