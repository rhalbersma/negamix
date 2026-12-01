"""Belief-value-policy NNUE in the exhaustive four-quadrant closed loop. BSL-1.0.

Architecture (the intended playing network), built on Codex's public policy NNUE (variant 'P'):

* shared trainable representation: the incremental 2 x 256 public-feature accumulators and the first W64
  clipped layer h1 (public tokens only; no ranges, hands or other private information enter any input);
* global, range-independent policy path: h1 -> dense2 -> policy, exactly the policy-only network. It is the
  network that seeds the strategic recurrence (current copy) and is deployed (average copy). Strategic
  optimizer memory stays in the exact tabular scaffolding and is never stored in or read from any head;
* belief head: h1 -> logits over the public state's valid deals (log-softmax, masked);
* belief-conditioned stage: [h1, b] -> W64 -> value, conditional CFV and a local policy head, where b is the
  learned belief or, when supplied, the exact public posterior (override). The local policy head is trained
  on its own and never overwrites the global policy or any strategic quantity.

The new heads live only on the deployed (playing) network. They are created after the policy-only network,
from a separate seeded generator, so with every auxiliary weight at zero the run is bitwise identical to the
policy-only persistent-Adam control (Adam skips parameters without gradients).

Stages (Stage weights): control; + value/CFV with exact beliefs; + belief supervision (exact belief still
consumed); + local policy (joint); + consumption of learned beliefs. Belief supervision uses either the
exact posterior of the deployed target policy ('posterior', KL) or the actual deals of sampled self-play
episodes under the deployed network ('samples', cross-entropy over a replay of (public state, deal)).
"""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
import gzip
import json
from math import cos, pi
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from belief_bootstrap_net import BootstrapNNUE, policy_targets
from closed_loop_cfr import ClosedLoop, Experiment, distance
from generic_neural_tree import policy

CONDITIONAL_FLOOR = 1e-12


@dataclass(frozen=True)
class Stage:
    value: float = 0.
    cfv: float = 0.
    belief: float = 0.
    local: float = 0.
    belief_source: str = 'posterior'     # 'posterior' (exact KL) or 'samples' (actual self-play deals)
    consume: str = 'exact'               # belief read by the conditioned stage: 'exact' or 'learned'
    samples: int = 64                    # self-play episodes per fit (belief_source='samples')
    replay: int = 65536                  # (public state, deal) pairs kept

    @property
    def auxiliary(self):
        return any(w > 0 for w in (self.value, self.cfv, self.belief, self.local))


STAGES = {
    'control': Stage(),
    'value': Stage(value=.5, cfv=1.),
    'belief': Stage(value=.5, cfv=1., belief=.05),
    'joint': Stage(value=.5, cfv=1., belief=.05, local=1.),
    'consume': Stage(value=.5, cfv=1., belief=.05, local=1., consume='learned'),
    'belief-samples': Stage(value=.5, cfv=1., belief=.05, belief_source='samples'),
    'joint-samples': Stage(value=.5, cfv=1., belief=.05, local=1., belief_source='samples'),
    'consume-samples': Stage(value=.5, cfv=1., belief=.05, local=1., belief_source='samples', consume='learned'),
}


def attach_heads(net, game, seed):
    """Add the belief head and belief-conditioned stage to a policy-only BootstrapNNUE (variant 'P')."""
    width, deals, actions, channels = net.dense1.out_features, game.channels**2, game.width, game.channels
    gen = torch.Generator().manual_seed(10_000 + seed)
    net.belief_head = nn.Linear(width, deals, dtype=torch.float64)
    net.dense_b = nn.Linear(width + deals, width, dtype=torch.float64)
    net.value_head = nn.Linear(width, 1, dtype=torch.float64)
    net.cfv_head = nn.Linear(width, 2*channels*(actions + 1), dtype=torch.float64)
    net.local_head = nn.Linear(width, channels*actions, dtype=torch.float64)
    with torch.no_grad():
        for module in (net.belief_head, net.dense_b, net.value_head, net.cfv_head, net.local_head):
            for p in module.parameters():
                p.copy_(torch.empty_like(p).normal_(0., .025, generator=gen))
        net.dense_b.bias.add_(.08)
        net.local_head.bias.add_(.25)
    return net


def playing(net, features, exact=None):
    """All outputs of the playing network; the global policy path repeats variant 'P' operation for operation."""
    bags = net.accumulators(features)
    first = net.dense1(bags.reshape(-1, 512)).clamp(0, 1)
    x = net.dense2(first).clamp(0, 1)
    policy_scores = net.policy(x).reshape(-1, net.channels, net.actions)
    log_b = net.belief_head(first).masked_fill(~features.valid_deals, -torch.inf).log_softmax(1)
    b = exact if exact is not None else log_b.exp()
    y = net.dense_b(torch.cat((first, b), dim=1)).clamp(0, 1)
    return dict(policy=policy_scores, log_belief=log_b, value=net.value_head(y).ravel(),
                cfv=net.cfv_head(y).reshape(-1, 2, net.channels, net.actions + 1),
                local=net.local_head(y).reshape(-1, net.channels, net.actions), first=first, conditioned=y)


class BVPLoop(ClosedLoop):
    def __init__(self, cfg, stage, chart=None, observe=None):
        super().__init__(cfg, chart, observe=observe)
        self.stage = stage
        attach_heads(self.average_net, self.game, cfg.seed)
        self.replay_obs = np.zeros(0, dtype=np.int64)
        self.replay_deal = np.zeros(0, dtype=np.int64)
        self.rng = np.random.default_rng(20_000 + cfg.seed)
        self.aux_steps = 0
        if not hasattr(self.backend.game, 'targets'):
            raise NotImplementedError('exact belief/value targets need the materialized game (Q3) for now')
        g = self.backend.game
        self.history_obs = {int(h): (int(o), int(a)*g.channels + int(b)) for h, o, a, b in g.histories}

    # --------------------------------------------------------------- targets
    def exact_targets(self, target_policy):
        t = self.game.targets(target_policy)
        conditional = t.conditional
        mask = t.cfv_mask & (t.opponent_mass[..., None] > CONDITIONAL_FLOOR)
        return dict(joint=torch.from_numpy(t.joint), value=torch.from_numpy(t.value),
                    cfv=torch.from_numpy(conditional), cfv_mask=torch.from_numpy(mask),
                    reachable=torch.from_numpy(t.reachable), weight=torch.from_numpy(t.weight))

    def sample_deals(self, behaviour):
        """Actual private information: deals of self-play episodes under the deployed network (exhaustive tree)."""
        children, owners, info, chance = self.game.tree[:4]
        obs, deal = [], []
        for _ in range(self.stage.samples):
            h = 0
            while owners[h] != -1:
                kids = children[h][children[h] >= 0]
                if owners[h] == -2:
                    p = np.array([chance[c]/chance[h] for c in kids])
                else:
                    o, d = self.history_obs[int(h)]
                    obs.append(o)
                    deal.append(d)
                    p = np.maximum(behaviour[info[h], :len(kids)], 0.)
                p = p/p.sum()
                h = int(kids[self.rng.choice(len(kids), p=p)])
        self.replay_obs = np.concatenate((self.replay_obs, obs))[-self.stage.replay:]
        self.replay_deal = np.concatenate((self.replay_deal, deal))[-self.stage.replay:]

    def belief_loss(self, log_b, targets):
        valid = self.game.features.valid_deals
        if self.stage.belief_source == 'posterior':
            joint = targets['joint']
            log_joint = joint.clamp_min(1e-300).log()
            return (joint*(log_joint - log_b.masked_fill(~valid, 0.))).sum(1).mean()
        idx = torch.from_numpy(self.replay_obs)
        deal = torch.from_numpy(self.replay_deal)
        return -log_b[idx, deal].mean()

    def losses(self, net, policy_target_scores, targets):
        exact = targets['joint'] if self.stage.consume == 'exact' else None
        out = playing(net, self.game.features, exact)
        terms = {}
        error = (out['policy'][self.rows] - policy_target_scores)[self.legal]
        terms['policy'] = error.square().mean()
        st = self.stage
        reach = targets['reachable']
        if st.value:
            terms['value'] = (out['value'] - targets['value'])[reach].square().mean()
        if st.cfv:
            terms['cfv'] = (out['cfv'] - targets['cfv'])[targets['cfv_mask']].square().mean()
        if st.belief:
            terms['belief'] = self.belief_loss(out['log_belief'], targets)
        if st.local:
            terms['local'] = (out['local'][self.rows] - policy_target_scores)[self.legal].square().mean()
        return terms, out

    def weighted(self, terms):
        st = self.stage
        w = dict(policy=1., value=st.value, cfv=st.cfv, belief=st.belief, local=st.local)
        return sum(w[k]*v for k, v in terms.items())

    # --------------------------------------------------------------- fitting
    def fit(self, net, target, label):
        if label != 'deployed' or not self.stage.auxiliary:
            return super().fit(net, target, label)
        start = perf_counter()
        scores = torch.from_numpy(policy_targets(self.game, target)[self.rows])
        targets = self.exact_targets(target)
        if self.stage.belief and self.stage.belief_source == 'samples':
            self.sample_deals(self.read(net))
        steps = self.cfg.steps
        joint = steps // 2
        lr = 1e-3*(1. + self.rounds/16.)**-.5
        if label not in self.optimizers:
            self.optimizers[label] = dict(full=torch.optim.Adam(net.parameters(), lr=lr),
                                          sparse=torch.optim.Adam([net.transform.weight], lr=.3*lr))
        adam = self.optimizers[label]['full']
        for k in range(steps):
            if k == joint:
                net.requires_grad_(False)
                net.transform.weight.requires_grad_(True)
                adam = self.optimizers[label]['sparse']
            if k < joint:
                scale, phase = lr, k/max(1, joint - 1)
            else:
                scale, phase = .3*lr, (k - joint)/max(1, steps - joint - 1)
            adam.param_groups[0]['lr'] = scale*.5*(1 + cos(pi*phase))
            adam.zero_grad(set_to_none=True)
            terms, _ = self.losses(net, scores, targets)
            self.weighted(terms).backward()
            if k >= joint:
                net.transform.weight.grad.mul_(self.token_mask)
            adam.step()
        net.requires_grad_(True)
        self.fit_seconds += perf_counter() - start
        self.adam_steps += steps
        self.neural_batches += steps

    # ------------------------------------------------------------- measuring
    @torch.no_grad()
    def accuracy(self):
        """Belief, value/CFV and local-policy accuracy of the playing network against exact targets."""
        net, game = self.average_net, self.game
        target = policy(self.state[2], game.game.counts)
        t = self.exact_targets(target)
        reach = t['reachable'].numpy()
        w = t['weight'].numpy()*reach
        w = w/max(w.sum(), 1e-300)
        res = {}
        for mode, exact in (('exact', t['joint']), ('learned', None)):
            out = playing(net, game.features, exact)
            if mode == 'exact':
                b = out['log_belief'].exp().numpy()
                tv = .5*np.abs(b - t['joint'].numpy()).sum(1)
                res['belief_tv_weighted'] = float((w*tv).sum())
                res['belief_tv_max'] = float(tv[reach].max())
            cfv_err = (out['cfv'] - t['cfv']).abs()[t['cfv_mask']]
            res[f'cfv_mae_{mode}'] = float(cfv_err.mean())
            res[f'cfv_max_{mode}'] = float(cfv_err.max())
            v_err = (out['value'] - t['value']).abs()[t['reachable']]
            res[f'value_mae_{mode}'] = float(v_err.mean())
            local = game.rows(BootstrapNNUE.probabilities(out['local'], game.features.legal).numpy())
            res[f'local_exploit_{mode}'] = self.backend.exploit(local)
            res[f'local_tv_max_{mode}'] = distance(local, target)[1]
        return res

    def interference(self):
        """Cosines between weighted per-head gradients on the shared representation, and loss magnitudes."""
        net = self.average_net
        target = policy(self.state[2], self.game.game.counts)
        scores = torch.from_numpy(policy_targets(self.game, target)[self.rows])
        targets = self.exact_targets(target)
        stage = self.stage
        self.stage = Stage(value=1., cfv=1., belief=1., local=1., belief_source=stage.belief_source,
                           consume=stage.consume, samples=stage.samples, replay=stage.replay)
        try:
            if stage.belief_source == 'samples' and not len(self.replay_obs):
                self.stage = Stage(value=1., cfv=1., local=1., consume=stage.consume)
            terms, _ = self.losses(net, scores, targets)
        finally:
            self.stage = stage
        shared = [net.transform.weight, net.transform_bias, net.dense1.weight, net.dense1.bias]
        grads = {}
        for name, loss in terms.items():
            g = torch.autograd.grad(loss, shared, retain_graph=True, allow_unused=True)
            grads[name] = torch.cat([(x if x is not None else torch.zeros_like(p)).reshape(-1)
                                     for x, p in zip(g, shared)])
        names = sorted(grads)
        cos_ = {}
        for i, a in enumerate(names):
            for b in names[i+1:]:
                na, nb = grads[a].norm(), grads[b].norm()
                cos_[f'{a}|{b}'] = float(grads[a] @ grads[b]/(na*nb)) if na > 0 and nb > 0 else 0.
        return dict(cosine=cos_, loss={k: float(v.detach()) for k, v in terms.items()},
                    grad_norm={k: float(v.norm()) for k, v in grads.items()})

    def metrics(self):
        row = super().metrics()
        row.update(self.accuracy())
        return row

    def save(self, path, row):
        super().save(path, row)
        extra = path.with_name(path.name.replace('.pt.gz', '.bvp.pt.gz'))
        with gzip.open(extra.with_suffix('.tmp'), 'wb', compresslevel=3) as s:
            torch.save(dict(stage=asdict(self.stage), replay_obs=self.replay_obs, replay_deal=self.replay_deal,
                            rng=self.rng.bit_generator.state), s)
        extra.with_suffix('.tmp').replace(extra)

    def restore(self, path, **kw):
        super().restore(path, **kw)
        extra = path.with_name(path.name.replace('.pt.gz', '.bvp.pt.gz'))
        if extra.exists():
            with gzip.open(extra, 'rb') as s:
                data = torch.load(s, weights_only=False)
            if Stage(**data['stage']) != self.stage:
                raise ValueError('resume stage differs')
            self.replay_obs, self.replay_deal = data['replay_obs'], data['replay_deal']
            self.rng.bit_generator.state = data['rng']


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--game', required=True)
    parser.add_argument('--seed', type=int, choices=(0, 42), required=True)
    parser.add_argument('--stage', choices=tuple(STAGES), required=True)
    parser.add_argument('--fits', type=int, default=128)
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--interference-every', type=int, default=16)
    parser.add_argument('--snapshot-every', type=int, default=16)
    parser.add_argument('--topology', default='materialized')
    parser.add_argument('--chart', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = Experiment(args.game, args.seed, 'sparse', args.steps, topology=args.topology, adam='persistent')
    run = BVPLoop(cfg, STAGES[args.stage], args.chart)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint, log = args.output/'checkpoint.pt.gz', args.output/'trace.jsonl'
    if checkpoint.exists():
        run.restore(checkpoint)
        rows = [l for l in log.read_text().splitlines() if l.strip() and json.loads(l)['rounds'] <= run.rounds]
        log.write_text(''.join(r + '\n' for r in rows))
    with log.open('a', buffering=1) as stream:
        if run.rounds == 0:
            row = run.metrics()
            row['interference'] = run.interference()
            print(json.dumps(row), file=stream)
        for fit in range(run.rounds//cfg.batch + 1, args.fits + 1):
            run.update()
            row = run.metrics()
            if fit % args.interference_every == 0 or fit == args.fits:
                row['interference'] = run.interference()
            print(json.dumps(row), file=stream)
            if fit % args.snapshot_every == 0 or fit == args.fits:
                run.save(checkpoint, row)


if __name__ == '__main__':
    main()
