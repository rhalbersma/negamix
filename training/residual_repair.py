"""Search proposals and charged exact Leduc deployment. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from cfr_optimizer import SCHEDULES, advance, state_from
from generic_neural_tree import best_responses, evaluate, forward, policy
from pinned_root_oracle import PinnedOracle


BUDGETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048,
           4096, 8192, 16384, 32768)
SCALE = 1e-6


@dataclass
class Work:
    discover: float = 0.
    propose: float = 0.
    verify: float = 0.
    sweeps: int = 0
    critic: int = 0
    lp: int = 0
    br: int = 0
    updates: int = 0
    numeric_bytes: int = 0

    def snapshot(self):
        return dict(**asdict(self), seconds=self.discover + self.propose + self.verify,
                    tree_passes=self.sweeps)


class Deployment:
    def __init__(self, tree, incumbent, work, tolerance=0.):
        self.tree, self.work, self.tolerance = tree, work, tolerance
        self.p = incumbent.copy()
        self.bounds = self.check(incumbent)
        self.anchor = self.bounds.copy()

    def check(self, p):
        start = perf_counter()
        b = best_responses(p, self.tree)
        self.work.sweeps += 3
        self.work.br += 2
        self.work.verify += perf_counter() - start
        return b

    def offer(self, p):
        # A seat's bound depends only on the other seat's policy. Combining
        # accepted seats therefore realizes exactly the checked bound vector.
        b = self.check(p)
        permitted = np.maximum(self.bounds, self.anchor + self.tolerance)
        if self.tolerance == 0.:
            permitted = self.bounds
        for s in (0,1):
            if b[1-s] < permitted[1-s] - 2e-15:
                self.p[self.tree[-2]==s] = p[self.tree[-2]==s]
                self.bounds[1-s] = b[1-s]
        return b


def candidate_critic(benchmark, p, work):
    start = perf_counter()
    reach = forward(p, benchmark.tree)
    q0, _ = evaluate(p, reach, benchmark.tree, 0)
    q1, _ = evaluate(p, reach, benchmark.tree, 1)
    out = q0+q1
    work.sweeps += 3
    work.critic += 2
    work.discover += perf_counter() - start
    return out


def pressure(benchmark, p, q):
    mask = benchmark.legal[benchmark.row_obs]
    best = np.max(np.where(mask,q,-np.inf), axis=1)
    return (p * np.maximum(0.,best[:,None]-q)*mask).sum(1)


def candidate_step(game, incumbent, q, rows, fraction=.99):
    raw = incumbent.copy()
    for i in rows:
        n = game.game.counts[i]
        before = incumbent[i,:n]
        vector = q[i,:n]
        gap = vector.max() - vector
        # Keep relative probabilities on the nearly tied face. The threshold
        # is a fixed payoff-relative heuristic, shared by every run.
        drop = gap > max(.08*float(gap.max()),1e-7)
        kept = before * ~drop
        if kept.sum() <= 0.:
            kept = ~drop
        raw[i,:n] = (1.-fraction)*before + fraction*kept/kept.sum()
    return raw


def uniform(benchmark, p, method, budgets=BUDGETS, prior=0):
    work = Work()
    started = perf_counter()
    state = state_from(p)
    schedule = SCHEDULES[method]
    if prior:
        from generic_neural_tree import realization
        state[1][:] = .1*np.sqrt(prior)*p
        mass = np.sum((np.arange(1,prior+1)/prior)**schedule.gamma)
        state[2][:] = mass*realization(p,forward(p,benchmark.tree),benchmark.tree)
        work.sweeps += 1
    work.propose += perf_counter() - started
    deployment = Deployment(benchmark.tree,p,work)
    work.numeric_bytes = sum(x.nbytes for x in state) + deployment.p.nbytes
    yield 0,p,p,work.snapshot(),{}
    last = 0
    for effort in budgets:
        start = perf_counter()
        advance(state,benchmark.tree,schedule,last,effort,prior,prior)
        raw = policy(state[2],benchmark.game.counts)
        work.propose += perf_counter() - start
        work.sweeps += 4*(effort-last)
        work.critic += 2*(effort-last)
        work.updates = effort
        last = effort
        deployment.offer(raw)
        yield effort,raw,deployment.p.copy(),work.snapshot(),{}


def greedy(benchmark,p,mode,critic=None,tolerance=0.,seed=0):
    work = Work()
    deployment = Deployment(benchmark.tree,p,work,tolerance)
    rng = np.random.default_rng(seed)
    game = benchmark.game
    observation = benchmark.row_obs
    starts = {int(observation[np.flatnonzero(game.seats==s)[0]]) for s in (0,1)}
    work.numeric_bytes = p.nbytes*4 + benchmark.legal.nbytes
    yield 0,p,p,work.snapshot(),{}
    tested = set()
    for t in range(1,33):
        begin = perf_counter()
        q = candidate_critic(benchmark,deployment.p,work) if critic is None else critic
        compute = perf_counter()
        risk = pressure(benchmark,deployment.p,q)
        allowed = np.flatnonzero(np.isin(observation,list(starts))) if mode=='root' else np.arange(len(p))
        if mode=='recursive':
            # Prioritize the public region with the largest aggregate force.
            # Only split its public observation into type rows when warranted.
            scores = np.bincount(observation,weights=risk)
            o = observation[allowed[np.argmax(risk[allowed])]]
            if t % 3 == 0:
                o = int(np.argmax(scores))
            allowed = np.flatnonzero(observation==o)
        if t % 8 == 0 and mode!='root':
            available = rng.permutation(allowed)
            operation = 'seeded exploration'
        else:
            available = allowed[np.argsort(-risk[allowed],kind='stable')]
            operation = 'rank'
        key = next((int(i) for i in available if i not in tested),None)
        if key is None:
            tested.clear()
            key = int(available[0])
        tested.add(key)
        rows = np.flatnonzero(observation==observation[key]) if mode=='observation' else [key]
        work.discover += perf_counter() - compute
        start = perf_counter()
        frac = (1.,.5,.1)[(t-1)//8 % 3]
        raw = candidate_step(benchmark,deployment.p,q,rows,frac)
        old = deployment.bounds.copy()
        work.propose += perf_counter() - start
        b = deployment.offer(raw)
        work.updates += 1
        yield t,raw,deployment.p.copy(),work.snapshot(),dict(
            rows=list(map(int,rows)), operation=operation, decision_risk=float(risk[key]),
            prediction_gap=q[key].tolist(), fraction=frac, predicted_gain=float(risk[rows].sum()*frac),
            exact_seat_changes=(old-b).tolist(), tolerance=tolerance, searched_seconds=perf_counter()-begin)


def restricted(benchmark,p,mode,selected=None):
    """Charged sequence LP ceiling. Only diagnostic modes receive labels."""
    work = Work()
    deployment = Deployment(benchmark.tree,p,work)
    game = benchmark.game
    start = perf_counter()
    oracles = [PinnedOracle(game,seat=s,observation=int(game.groups[
        np.flatnonzero(game.seats==s)[0],0])) for s in (0,1)]
    work.propose += perf_counter()-start
    work.lp += 2
    work.numeric_bytes = p.nbytes*4+sum(o.payoff.data.nbytes+o.payoff.indices.nbytes+
                                        o.payoff.indptr.nbytes for o in oracles)
    start = perf_counter()
    q = candidate_critic(benchmark,p,work)
    risk = pressure(benchmark,p,q)
    ranks = []
    for s in (0,1):
        ids = np.flatnonzero(game.seats==s)
        order = ids[np.argsort(-risk[ids],kind='stable')]
        if mode=='root':
            root_obs = benchmark.row_obs[ids[0]]
            order = order[benchmark.row_obs[order]==root_obs]
        if selected is not None:
            order = np.array([i for i in order if i in selected],dtype=int)
        ranks.append(order)
    work.discover += max(0.,perf_counter()-start-work.discover)
    yield 0,p,p,work.snapshot(),{}
    max_rows=max(map(len,ranks))
    for k in sorted({min(x,max_rows) for x in (1,2,4,8,16,32) if max_rows}):
        raw = p.copy()
        chosen = []
        start = perf_counter()
        security = []
        for s,o in enumerate(oracles):
            keep = ranks[s][:k]
            chosen.extend(keep.tolist())
            o.rows = np.setdiff1d(o.rows_by_seat[s],keep)
            if len(keep):
                r = o.solve(p)
                behavior = o.behavior(r.realization,p)
                raw[keep] = behavior[keep]
                security.append(r.value)
                work.lp += 1
        work.propose += perf_counter()-start
        deployment.offer(raw)
        work.updates += 1
        yield k,raw,deployment.p.copy(),work.snapshot(),dict(rows=chosen,lower=security)


def witness(benchmark,p):
    from decision_operators import WitnessContext, shortlist, strict_replacement

    game = benchmark.game
    work = Work()
    deployment = Deployment(benchmark.tree,p,work)
    start = perf_counter()
    contexts = [WitnessContext(game,s) for s in (0,1)]
    planes = [[c.upper(p)] for c in contexts]
    rivals = [p.copy(),p.copy()]
    work.propose += perf_counter()-start
    yield 0,p,p,work.snapshot(),{}
    counted=0
    for t in (1,2,4,8):
        for _ in range(t-counted):
            t0=perf_counter()
            raw=deployment.p.copy()
            for s,c in enumerate(contexts):
                planes[s]=[*planes[s],c.upper(rivals[s])][-3:]
                _,candidate=shortlist(c,deployment.p,[x.coefficients for x in planes[s]],planes[s])
                raw[c.rows]=candidate[c.rows]
                lower,rivals[s]=c.loss_reply(candidate)
                planes[s]=[*planes[s],c.upper(rivals[s])][-3:]
                cap=min(x.value(deployment.p[c.rows]) for x in planes[s])
                if not strict_replacement(lower,cap):
                    candidate[c.rows]=deployment.p[c.rows]
                else:
                    deployment.offer(candidate)
            work.propose += perf_counter()-t0
            work.updates+=1
        new=sum(c.br_passes for c in contexts)
        old=0 if not counted else previous
        work.sweeps+=2*(new-old)
        work.br+=new-old
        previous=new
        counted=t
        yield t,raw,deployment.p.copy(),work.snapshot(),{}
