# SPDX-License-Identifier: BSL-1.0
"""PVB RL reboot: the autonomous generalized-policy-iteration loop (docs/pvb-rl-reboot.md).

random model -> frozen copy -> depth-limited PDCFR+ search (pvb_rl_search) at every public step of self-play
-> sampled action from the search strategy -> exact range update -> terminal payoff -> supervised fit of the
detached search targets (+ terminal anchor, + exact-posterior belief) -> repeat.

Categories: `--model nnue` is RL-N (the existing three-headed NegamixNNUE, random init, unchanged dimensions);
`--model table` is RL-T (independent trainable outputs per public state, same loss and optimizer code).
Exact best responses are evaluation-only (`evaluate`), never read by the actor, search or trainer.
"""

from argparse import ArgumentParser
import copy
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from four_quadrant_cfr import exploit
from negamix_nnue import NegamixNNUE, distribution_kl, masked_softmax, weighted_mean
from pvb_rl_search import PublicGame, Search

LAMBDAS = dict(policy=1., search=1., outcome=.25, belief=1.)    # documented, not tuned


# ---------------------------------------------------------------- models (one forward signature)
class NNUEModel(nn.Module):
    """The existing PVB NNUE (accumulator 256, width 64, joint input), random Gaussian init, float64.
    Search always passes exact ranges (override); the belief head is trained but not used by the loop."""
    label = 'RL-N'

    def __init__(self, game, seed):
        super().__init__()
        self.g = game
        b = game.bench
        self.net = NegamixNNUE(len(b.features.vocabulary), game.T, game.A).double().initialize(30_000 + seed)
        self.compat = torch.from_numpy(b.chance)
        self.tmask = torch.from_numpy(game.type_mask)
        self.legal = torch.from_numpy(b.legal)

    def forward(self, obs, ranges=None):
        obs = torch.as_tensor(np.asarray(obs), dtype=torch.long)
        feats = self.g.bench.features.subset(obs)
        r = None if ranges is None else torch.as_tensor(ranges, dtype=torch.float64)
        return self.net(feats, self.compat[obs], self.tmask[obs], self.legal[obs], r)


class TableModel(nn.Module):
    """RL-T: independent outputs per public state (values [N,2,T], policy logits [N,2,T,A], belief logits
    [N,2,T]); ignores the ranges argument for values/policy (a tabular approximation of belief conditioning)."""
    label = 'RL-T'

    def __init__(self, game, seed):
        super().__init__()
        self.g = game
        self.v = nn.Parameter(torch.zeros(game.N, 2, game.T, dtype=torch.float64))
        self.logits = nn.Parameter(torch.zeros(game.N, 2, game.T, game.A, dtype=torch.float64))
        self.blogits = nn.Parameter(torch.zeros(game.N, 2, game.T, dtype=torch.float64))
        with torch.no_grad():               # random init: N(0,1) policy logits (values start at 0)
            gen = torch.Generator().manual_seed(30_000 + seed)
            self.logits.copy_(torch.randn(self.logits.shape, generator=gen, dtype=torch.float64))
        self.compat = torch.from_numpy(game.bench.chance)
        self.tmask = torch.from_numpy(game.type_mask)
        self.legal = torch.from_numpy(game.bench.legal)

    def forward(self, obs, ranges=None):
        obs = torch.as_tensor(np.asarray(obs), dtype=torch.long)
        legal = self.legal[obs][:, None, None, :].expand(-1, 2, self.g.T, -1)
        learned = masked_softmax(self.blogits[obs], self.tmask[obs])
        mass = self.compat[obs] * learned[:, 0, :, None] * learned[:, 1, None, :]
        tot = mass.sum(dim=(1, 2), keepdim=True)
        joint = mass / torch.where(tot > 0, tot, torch.ones_like(tot))
        return dict(values=self.v[obs], policy=masked_softmax(self.logits[obs], legal), joint=joint,
                    learned_ranges=learned)


MODELS = dict(nnue=NNUEModel, table=TableModel)


class FrozenEvaluator:
    """Frozen copy of the model for one generation of searches; counts forward rows."""

    def __init__(self, model):
        self.model = copy.deepcopy(model).eval()
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.forward_calls = self.forward_rows = 0

    @torch.no_grad()
    def __call__(self, obs, ranges):
        out = self.model(obs, ranges)
        self.forward_calls += 1
        self.forward_rows += len(obs)
        return out['values'].numpy(), out['policy'].numpy()


class LaggedValueEvaluator(FrozenEvaluator):
    """Frontier values from a lagging target copy (refreshed every N generations); policy prior from the current
    frozen model. Both frozen during the generation."""

    def __init__(self, model, lagged):
        super().__init__(model)
        self.lagged = lagged

    @torch.no_grad()
    def __call__(self, obs, ranges):
        _, pol = super().__call__(obs, ranges)
        self.forward_rows += len(obs)
        return self.lagged.model(obs, ranges)['values'].numpy(), pol


# ---------------------------------------------------------------- self-play
def scale_of(cfg):
    """Regret-seed scale c_g: constant, or c * g (g = generation of the frozen model being searched, >= 1), a
    documented warm-start schedule: the seed grows like an accumulated regret, so the per-generation strategic step
    shrinks like 1/g. No persistent-CFR guarantee is claimed."""
    if getattr(cfg, 'regret_growth', 'const') == 'linear':
        return cfg.regret_scale * max(1, getattr(cfg, 'generation', 1))
    return cfg.regret_scale


def deployed_label(cfg):
    """Semantics of the profile the actor plays (and propagates beliefs with) out of one search."""
    if getattr(cfg, 'play', 'chosen') == 'sampled':
        return 'sampled-iterate'          # pi^T, Pr(T=t) = t^5 / sum, one T per search
    return 'average' if cfg.target == 'avg' else 'last-iterate'


def play(game, evaluator, cfg, rng, stats, trace=None):
    """One self-play game; the played action is sampled from the deployed row (exploration cfg.eps uniform mixing,
    default 0) and both seats' range factors are multiplied by that same deployed profile.

    cfg.compose 'step' (#156): a fresh search at every new public step; 'round' (ReBeL composition,
    docs/lp3-consistent-gpi.md): ONE search per betting round, at the round's first public state, whose deployed
    profile (average, or the single sampled iterate pi^T) is played on every public state of that round; the next
    round's root beliefs are the ranges propagated through that profile."""
    g = game
    h = 0
    ranges = np.ones((2, g.T))
    compose = getattr(cfg, 'compose', 'step')
    label = deployed_label(cfg)
    last_depth, res, records, trajectory = None, None, [], []
    stats.setdefault('_search_id', 0)
    while g.owners[h] != -1:
        if g.owners[h] == -2:
            kids = [c for c in g.children[h] if c >= 0]
            prob = np.array([g.chance[c] / g.chance[h] for c in kids])
            h = int(kids[rng.choice(len(kids), p=prob / prob.sum())])
            continue
        o = int(g.hobs[h])
        key = int(g.obs_round[o]) if compose == 'round' else int(g.depth[o])
        if last_depth is None or key != last_depth:
            s = Search(g, o, cfg.depth_play)
            res = s.run(evaluator, ranges.copy(), cfg.iterations, warm=cfg.warm, target=cfg.target,
                        regret_scale=scale_of(cfg), clock0=cfg.clock0, store=getattr(cfg, 'store', None),
                        play=getattr(cfg, 'play', 'chosen'), value_target=getattr(cfg, 'value_target', 'backup'),
                        rng=rng)
            for k, v in res.stats.items():
                if isinstance(v, (bool, int, float)) and not isinstance(v, str):
                    stats[k] = stats.get(k, 0) + v
            stats['searches'] = stats.get('searches', 0) + 1
            stats['_search_id'] += 1
            for rec in res.records:
                rec['provenance'].update(composition='per-round' if compose == 'round' else 'per-step',
                                         deployed=label, sampled_T=int(res.stats['sampled_T']),
                                         search_id=stats['_search_id'], value_target=getattr(cfg, 'value_target',
                                                                                             'backup'))
            records.extend(res.records)
            res.search_id = stats['_search_id']
            last_depth = key
        actor = int(g.owners[h])
        t = g.types[h]
        row = res.play[int(g.info[h])]      # KeyError would mean the round search does not cover this state
        n = int(g.counts[g.info[h]])
        pr = (1 - cfg.eps) * row[:n] + cfg.eps / n
        a = int(rng.choice(n, p=pr / pr.sum()))
        trajectory.append((o, actor, int(t[actor]), a))
        if trace is not None:
            trace.append(dict(obs=o, search_id=res.search_id, ranges=ranges.copy(), row=row[:n].copy()))
        for k in range(g.T):
            gi = g.info_of.get((o, k))
            if gi is not None and gi in res.play:      # beliefs propagate with the same played profile
                ranges[actor, k] *= res.play[gi][a]
        h = int(g.children[h, a])
    if trace is not None:
        trace.append(dict(trajectory=trajectory))
    ret = g.payoff[h] / g.scale                    # seat-0 return, 1/scale units
    types = g.types[h]
    stats['terminal_observations'] = stats.get('terminal_observations', 0) + 1
    for rec in records:
        if rec['kind'] == 'root' and rec['provenance']['depth_below_root'] == 0:
            rec['outcome'] = (int(types[0]), int(types[1]), float(ret))
    return records


# ---------------------------------------------------------------- fitting
def batch(records):
    obs = np.array([r['obs'] for r in records])
    return dict(
        obs=obs, ranges=torch.tensor(np.stack([r['ranges'] for r in records])),
        values=torch.tensor(np.stack([r['values'] for r in records])),
        vmask=torch.tensor(np.stack([r['vmask'] for r in records])),
        policy=torch.tensor(np.stack([r['policy'] for r in records])),
        pmask=torch.tensor(np.stack([r['pmask'] for r in records])),
        seat=torch.tensor([r['seat'] for r in records]),
        joint=torch.tensor(np.stack([r['joint'] for r in records])),
        bmask=torch.tensor([r['bmask'] for r in records], dtype=torch.float64),
        out_idx=torch.tensor([j for j, r in enumerate(records) if r['outcome'] is not None], dtype=torch.long),
        out_t=torch.tensor([r['outcome'][:2] for r in records if r['outcome'] is not None],
                           dtype=torch.long).reshape(-1, 2),
        out_r=torch.tensor([r['outcome'][2] for r in records if r['outcome'] is not None],
                           dtype=torch.float64))


def losses(model, b, idx=None):
    if idx is not None:
        sel = {k: (v[idx] if k not in ('out_idx', 'out_t', 'out_r') else v) for k, v in b.items()}
        b = sel
    out = model(b['obs'], b['ranges'])
    n = len(b['obs'])
    ar = torch.arange(n)
    pol = out['policy'][ar, b['seat']]
    lp = weighted_mean(distribution_kl(b['policy'], pol), b['pmask'].double())
    ls = weighted_mean(F.huber_loss(out['values'], b['values'], reduction='none'), b['vmask'].double())
    # B trains the LEARNED belief head: rebuild the joint from learned_ranges (out['joint'] is the exact-override
    # joint whenever ranges are supplied, which would make this term identically zero)
    lr_ = out['learned_ranges']
    mass = model.compat[torch.as_tensor(b['obs'])] * lr_[:, 0, :, None] * lr_[:, 1, None, :]
    tot = mass.sum(dim=(1, 2), keepdim=True)
    learned_joint = mass / torch.where(tot > 0, tot, torch.ones_like(tot))
    lb = weighted_mean(distribution_kl(b['joint'].flatten(1), learned_joint.flatten(1)), b['bmask'])
    lg = torch.zeros((), dtype=torch.float64)
    if idx is None and len(b['out_idx']):
        v = out['values'][b['out_idx']]
        j = torch.arange(len(b['out_idx']))
        lg = .5 * (F.huber_loss(v[j, 0, b['out_t'][:, 0]], b['out_r'])
                   + F.huber_loss(v[j, 1, b['out_t'][:, 1]], -b['out_r']))
    return dict(policy=lp, search=ls, outcome=lg, belief=lb)


def make_optimizer(name, params, lr):
    if name == 'sgd':
        return torch.optim.SGD(params, lr=lr)
    if name == 'momentum':
        return torch.optim.SGD(params, lr=lr, momentum=.9)
    if name == 'adam-b1-0':
        return torch.optim.Adam(params, lr=lr, betas=(0., .999))
    return torch.optim.Adam(params, lr=lr)


def lambdas(cfg):
    """LAMBDAS, with the outcome (terminal-return) weight overridable for the target-contract ablation."""
    lam = dict(LAMBDAS)
    if getattr(cfg, 'lambda_outcome', None) is not None:
        lam['outcome'] = cfg.lambda_outcome
    return lam


def fit(model, records, cfg, opt):
    b = batch(records)
    last = {}
    for _ in range(cfg.fit_steps):
        opt.zero_grad(set_to_none=True)
        terms = losses(model, b)
        total = sum(lambdas(cfg)[k] * v for k, v in terms.items())
        total.backward()
        opt.step()
        last = {k: float(v.detach()) for k, v in terms.items()}
    return last


# ---------------------------------------------------------------- evaluation only (privileged observer)
@torch.no_grad()
def zero_ply_policy(game, model):
    """The policy head alone, exact own-strategy ranges propagated level by level (autonomous 'own')."""
    g, b = game, game.bench
    p = g.uniform()
    rows = (b.row_obs, b.seat[b.row_obs], b.row_rank)
    out = None
    for group in g.levels:
        reach = b.inputs(p) * g.type_mask
        tot = reach.sum(-1, keepdims=True)
        rng = np.divide(reach, tot, out=np.zeros_like(reach), where=tot > 0)
        out = model(np.arange(g.N), rng)
        dense = out['policy'].numpy()[rows]
        sel = np.isin(b.row_obs, group)
        p[sel] = dense[sel]
    return p, out, rng


def search_policy(game, evaluator, cfg):
    """Deployed search policy: re-search at every public step in level order, ranges from the deployed rows."""
    g = game
    p, pa = g.uniform(), g.uniform()
    done = set()
    full = 0
    n = 0
    for group in g.levels:
        for o in group:
            if int(o) in done:
                continue
            reach = g.bench.inputs(p)[o]
            s = Search(g, int(o), cfg.depth_play)
            res = s.run(evaluator, reach, cfg.iterations, warm=cfg.warm, target=cfg.target,
                        regret_scale=scale_of(cfg), clock0=cfg.clock0,
                        store=None if getattr(cfg, 'store', None) is None else copy.deepcopy(cfg.store))
            n += 1
            full += res.stats['full_depth']
            for gi, row in res.sigma.items():
                if int(g.depth[g.groups[gi, 0]]) == int(g.depth[o]):
                    p[gi], pa[gi] = row, res.average[gi]
                    done.add(int(g.groups[gi, 0]))
    return p, pa, dict(searches=n, full_depth_searches=full)


def deploy(game, evaluator, cfg, compose, ptype, rng=None):
    """The complete deployed policy of a composition (evaluation only). Level order; each search's root beliefs
    come from the rows already deployed. compose 'step': keep only the root-depth rows of every search (#156's
    `search_policy`); 'round': one search per betting round, ALL its rows deployed for the round. ptype 'average'
    (realization average), 'chosen' (cfg.target rows) or 'sampled' (one pi^T per search, T ~ t^5)."""
    g = game
    p = g.uniform()
    done = set()
    n = 0
    rows_before = getattr(evaluator, 'forward_rows', 0)
    for group in g.levels:
        for o in group:
            if int(o) in done:
                continue
            s = Search(g, int(o), cfg.depth_play)
            res = s.run(evaluator, g.bench.inputs(p)[o], cfg.iterations, warm=cfg.warm, target=cfg.target,
                        regret_scale=scale_of(cfg), clock0=cfg.clock0,
                        play='sampled' if ptype == 'sampled' else 'chosen', rng=rng)
            n += 1
            rows = dict(average=res.average, chosen=res.sigma, sampled=res.play)[ptype]
            for gi, row in rows.items():
                if compose == 'round' or int(g.depth[g.groups[gi, 0]]) == int(g.depth[o]):
                    p[gi] = row
                    done.add(int(g.groups[gi, 0]))
    return p, dict(searches=n, rows=getattr(evaluator, 'forward_rows', 0) - rows_before)


DEPLOYED_METRIC = {('step', 'sampled-iterate'): 'expl_step_sampled', ('step', 'average'): 'expl_search_average',
                   ('step', 'last-iterate'): 'expl_search_current', ('round', 'average'): 'expl_round_average',
                   ('round', 'sampled-iterate'): 'expl_round_sampled', ('round', 'last-iterate'): 'expl_round_last'}


def evaluate_deployments(game, frozen, cfg, gen):
    """All compositions x deployed-policy semantics, so every arm is scored on the same menu (evaluation only).
    Sampled deployments are random: mean over cfg.eval_draws draws from an rng private to evaluation."""
    rng = np.random.default_rng([cfg.seed, gen, 7_919])
    draws = getattr(cfg, 'eval_draws', 4)
    out = {}
    pa, _ = deploy(game, frozen, cfg, 'round', 'average')
    out['expl_round_average'] = exploit(pa, game.tree)
    out['expl_step_sampled'] = float(np.mean([exploit(deploy(game, frozen, cfg, 'step', 'sampled', rng)[0],
                                                      game.tree) for _ in range(draws)]))
    out['expl_round_sampled'] = float(np.mean([exploit(deploy(game, frozen, cfg, 'round', 'sampled', rng)[0],
                                                       game.tree) for _ in range(draws)]))
    if cfg.target == 'last':
        out['expl_round_last'] = exploit(deploy(game, frozen, cfg, 'round', 'chosen')[0], game.tree)
    return out


def evaluate(game, model, cfg, gen=0):
    frozen = FrozenEvaluator(model)
    p0, out, rng = zero_ply_policy(game, model)
    tg = game.bench.targets(p0)
    vals = out['values'].numpy()
    exact = tg.conditional[..., 0]
    mask = tg.cfv_mask[..., 0] & (tg.opponent_mass > 0)
    verr = float(np.abs(vals - exact)[mask].max()) if mask.any() else 0.
    joint = out['joint'].numpy().reshape(game.N, -1) if out.get('joint') is not None else None
    model_b = model(np.arange(game.N), None)
    learned = model_b['joint'].detach().numpy().reshape(game.N, -1)
    tj = tg.joint
    with np.errstate(divide='ignore', invalid='ignore'):
        kl = np.where(tj > 0, tj * (np.log(tj) - np.log(np.maximum(learned, 1e-300))), 0.).sum(1)
    berr = float(kl[tg.reachable].mean()) if tg.reachable.any() else 0.
    ps, pa, st = search_policy(game, frozen, cfg)
    row = dict(expl_zero_ply=exploit(p0, game.tree), expl_search_current=exploit(ps, game.tree),
               expl_search_average=exploit(pa, game.tree), value_err_zero_ply_max=verr,
               belief_kl_learned_vs_own=berr, eval_searches=st['searches'],
               eval_full_depth_searches=st['full_depth_searches'])
    if getattr(cfg, 'eval_deployments', False):
        row.update(evaluate_deployments(game, frozen, cfg, gen))
        row['expl_deployed'] = row[DEPLOYED_METRIC[(getattr(cfg, 'compose', 'step'), deployed_label(cfg))]]
    return row


# ---------------------------------------------------------------- driver
def run(cfg):
    cfg.store = {} if cfg.persistent else None
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    game = PublicGame(cfg.game)
    model = MODELS[cfg.model](game, cfg.seed)
    if cfg.init_from:
        model.load_state_dict(torch.load(cfg.init_from))
    opt = make_optimizer(cfg.optimizer, model.parameters(), cfg.lr)
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps({k: v for k, v in vars(cfg).items() if k != 'store'}, indent=1))
    log = (out / 'log.jsonl').open('w')
    start = perf_counter()
    totals = dict(games=0, optimizer_steps=0, forward_rows=0)
    buffer = []
    row = dict(gen=0, games=0, category=model.label, **evaluate(game, model, cfg, 0), wall=0., train_wall=0.)
    eval_wall = 0.
    log.write(json.dumps(row) + '\n')
    log.flush()
    print(json.dumps(row), flush=True)
    for gen in range(1, cfg.generations + 1):
        cfg.generation = gen
        if cfg.value_lag > 0:
            if (gen - 1) % cfg.value_lag == 0:
                lagged = FrozenEvaluator(model)
            frozen = LaggedValueEvaluator(model, lagged)
        else:
            frozen = FrozenEvaluator(model)
        before = [prm.detach().clone() for prm in frozen.model.parameters()]
        stats = {}
        recs = []
        for _ in range(cfg.games):
            recs.extend(play(game, frozen, cfg, rng, stats))
        assert all(torch.equal(x, y) for x, y in zip(before, frozen.model.parameters())), 'search must be frozen'
        totals['games'] += cfg.games
        totals['forward_rows'] += frozen.forward_rows
        buffer.append(recs)
        buffer = buffer[-cfg.buffer:]
        train = [r for gen_recs in buffer for r in gen_recs if cfg.train_records == 'root+internal'
                 or r['kind'] == 'root']
        with torch.no_grad():       # value calibration of the searched (pre-fit) model on this generation's fresh data
            pre = losses(model, batch(recs))
        calib = dict(calib_V_vs_search_huber=float(pre['search']), calib_V_vs_return_huber=float(pre['outcome']),
                     calib_policy_kl=float(pre['policy']))
        if not cfg.frozen_model:
            fl = fit(model, train, cfg, opt)
            totals['optimizer_steps'] += cfg.fit_steps
        else:
            fl = {k: float(v) for k, v in losses(model, batch(train)).items()}
        nroot = sum(r['kind'] == 'root' for r in recs)
        nint = len(recs) - nroot
        row = dict(gen=gen, games=totals['games'], category=model.label,
                   root_records=nroot, internal_records=nint,
                   records_neural_dependent=sum(r['neural'] for r in recs),
                   outcome_targets=sum(r['outcome'] is not None for r in recs),
                   frac_value_targets_terminal_return=(sum(r['outcome'] is not None for r in recs)
                                                       / max(1, len(recs) + sum(r['outcome'] is not None
                                                                                for r in recs))),
                   frac_frontier_neural=stats.get('frontier_nodes', 0) / max(1, stats.get('frontier_nodes', 0)
                                                                            + stats.get('terminal_nodes', 0)),
                   **{f'search_{k}': v for k, v in stats.items() if not k.startswith('_')},
                   forward_rows_search=frozen.forward_rows, forward_rows_total=totals['forward_rows'],
                   fit_forward_backward=cfg.fit_steps if not cfg.frozen_model else 0,
                   optimizer_steps=totals['optimizer_steps'],
                   **calib, **{f'loss_{k}': v for k, v in fl.items()})
        t_eval = perf_counter()
        if gen % cfg.eval_every == 0 or gen == cfg.generations:
            row.update(evaluate(game, model, cfg, gen))
        eval_wall += perf_counter() - t_eval
        row['wall'] = perf_counter() - start
        row['train_wall'] = row['wall'] - eval_wall          # self-play + search + fit only (matched-wall axis)
        row['peak_rss_mb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        log.write(json.dumps(row) + '\n')
        log.flush()
        print(json.dumps({k: row[k] for k in row if k.startswith(('gen', 'expl', 'loss', 'wall'))}), flush=True)
    torch.save(model.state_dict(), out / 'model.pt')
    with open(out / 'model.pt', 'rb') as f, gzip.open(out / 'model.pt.gz', 'wb') as z:
        z.write(f.read())
    (out / 'model.pt').unlink()
    log.close()


def parser():
    ap = ArgumentParser()
    ap.add_argument('--game', default='kuhn')
    ap.add_argument('--model', choices=tuple(MODELS), default='table')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--depth-play', type=lambda x: x if x == 'round' else int(x), default=1,
                    help="public plies, or 'round' (game-provided strategically complete horizon)")
    ap.add_argument('--iterations', type=int, default=8)
    ap.add_argument('--target', choices=('last', 'avg'), default='last')
    ap.add_argument('--cold', dest='warm', action='store_false')
    ap.add_argument('--eps', type=float, default=0.)
    ap.add_argument('--regret-scale', type=float, default=0.)
    ap.add_argument('--clock0', type=int, default=0)
    ap.add_argument('--value-lag', type=int, default=0, help='refresh period N of the lagging frontier V copy')
    ap.add_argument('--play', choices=('chosen', 'sampled'), default='chosen')
    ap.add_argument('--value-target', choices=('backup', 'iteravg', 'br0', 'brall'), default='backup')
    ap.add_argument('--compose', choices=('step', 'round'), default='step',
                    help="'step': re-search every public step (#156); 'round': one search per betting round, its "
                         "deployed profile played and propagated for the whole round (ReBeL composition)")
    ap.add_argument('--lambda-outcome', type=float, default=None, help='override LAMBDAS outcome weight')
    ap.add_argument('--eval-deployments', action='store_true',
                    help='also score per-round and sampled deployments (evaluation only)')
    ap.add_argument('--eval-draws', type=int, default=4)
    ap.add_argument('--regret-growth', choices=('const', 'linear'), default='const')
    ap.add_argument('--persistent', action='store_true',
                    help='persistent tabular PDCFR+ state across searches (diagnostic reference only)')
    ap.add_argument('--generations', type=int, default=50)
    ap.add_argument('--games', type=int, default=32)
    ap.add_argument('--buffer', type=int, default=1)
    ap.add_argument('--fit-steps', type=int, default=50)
    ap.add_argument('--optimizer', default='adam')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--train-records', choices=('root', 'root+internal'), default='root')
    ap.add_argument('--frozen-model', action='store_true')
    ap.add_argument('--init-from', default=None)
    ap.add_argument('--eval-every', type=int, default=5)
    ap.add_argument('--out', required=True)
    return ap


if __name__ == '__main__':
    run(parser().parse_args())
