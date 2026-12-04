# SPDX-License-Identifier: BSL-1.0
"""Replay pinned proposals with a lazy, information-set-closed frontier."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark_incremental_verification import (
    Anchor, archived_policy, fixture_offers, full_work, measured_peak, sparse,
)
from directional_strategic_certificate import CertificateRequest, Endpoint, FrontierInterval
from incremental_strategic_dp import DirtyHistories, Graph, initialise
from verify_strategic_proposals import SLACK, TOL, SequenceBR, best_responses, equilibrium, forward, materialized


class FrontierSearch:
    def __init__(self, engine, graph, base, candidate, anchor, utility_bound,
                 absolute, allocation, oracle, intersection=True, last_tie=False):
        self.engine = engine
        self.graph = graph
        self.base = base
        self.candidate = candidate
        self.absolute = absolute
        self.allocation = allocation
        self.oracle = oracle
        self.utility_bound = utility_bound
        self.anchor_best = anchor.cache.best
        self.owners, self.info, self.chance, self.payoffs = engine.tree[1:5]
        self.frontier = {}
        self.histories = {}
        self.costs = {}
        gaps = np.zeros(engine.size) if absolute else anchor.gaps
        self.work = engine.size if absolute else 0
        self.visits = self.evaluations = 0
        self.lower = Endpoint(graph,gaps,False,intersection,last_tie)
        self.upper = Endpoint(graph,gaps,True,intersection,last_tie)
        self.explore([(0,1.,1.)],None)

    @property
    def total(self):
        return self.work + self.lower.work + self.upper.work

    def explore(self, stack, expanded):
        # Descend only until the next opposing information sets; each has one
        # parent action sequence, so expanding the complete parent pools it.
        terminals = defaultdict(float)
        groups = defaultdict(list)
        opponent = self.engine.seat
        children = self.engine.children
        while stack:
            h,ra,rc = stack.pop()
            self.visits += 1
            self.work += 1
            owner = self.owners[h]
            if owner == -1:
                reach = rc if self.absolute else rc-ra
                terminals[self.engine.seq[h]] += (1-2*opponent)*self.chance[h]*self.payoffs[h]*reach
                self.work += 1
            elif owner == opponent:
                i = self.graph.owner[self.engine.ids[self.info[h],0]]
                groups[i].append((h,ra,rc))
                self.work += 1
            else:
                for a,c in reversed(children[h]):
                    if owner == 1-opponent:
                        next_a = ra if self.absolute else ra*self.base[self.info[h],a]
                        stack.append((c,next_a,rc*self.candidate[self.info[h],a]))
                        self.work += 1 if self.absolute else 2
                    else:
                        stack.append((c,ra,rc))
        updates = {}
        for i,histories in groups.items():
            assert i not in self.histories
            self.histories[i] = histories
            mass = sum(self.chance[h]*rc for h,_,rc in histories)
            self.costs[i] = 1 + sum(len(children[h]) for h,_,_ in histories)
            self.work += 2*len(histories)+1
            radius = self.utility_bound*mass
            bound = FrontierInterval(-radius,radius,'mass')
            if self.oracle is not None:
                exact,error_scales,eta = self.oracle
                # One charged table lookup, with construction logged offline.
                self.evaluations += 1
                self.work += 1
                error = eta*(radius if error_scales is None else error_scales[i]) + TOL
                bound = bound.intersect(FrontierInterval(exact[i]-error,exact[i]+error,'offline'))
            shift = 0. if self.absolute else self.anchor_best[i]
            translated = FrontierInterval(bound.lower-shift,bound.upper-shift,bound.source)
            updates[i] = translated
        self.frontier.update(updates)
        for endpoint in (self.lower,self.upper):
            endpoint.update(terminals,updates,expanded)

    def advance(self):
        scores = []
        for i,b in self.frontier.items():
            width = b.upper-b.lower
            # Rounding in translated widths must not alter width-only ties.
            width = round(width,14)
            influence = self.upper.influence(i) if 'influence' in self.allocation else 1
            score = -i if self.allocation == 'breadth' else influence*width
            if 'cost' in self.allocation:
                score /= self.costs[i]
            scores.append((score,width,-i))
        self.work += len(scores)
        _,_,neg_i = max(scores)
        i = -neg_i
        self.expand_row(i)

    def expand_row(self,i):
        del self.frontier[i]
        histories = self.histories.pop(i)
        stack = [(c,ra,rc) for h,ra,rc in reversed(histories)
                 for _,c in reversed(self.engine.children[h])]
        self.explore(stack,i)

    def interval(self, anchor):
        shift = anchor if self.absolute else 0.
        return (float(self.lower.values[0]-shift),float(self.upper.values[0]-shift))


def run_frontier(engine, graph, base, candidate, anchor, limit, exact, mode,
                 oracle, request, cap, intersection=True, last_tie=False,
                 force=False):
    started = perf_counter()
    absolute = mode == 'absolute'
    allocation = {'absolute':'breadth','signed':'breadth'}.get(mode,mode)
    solver = FrontierSearch(engine,graph,base,candidate,anchor,limit,absolute,
                            allocation,oracle,intersection,last_tie)
    trace = []
    previous = (-np.inf,np.inf)
    while True:
        lo,hi = solver.interval(anchor.cache.values[0])
        assert lo-TOL<=exact<=hi+TOL,(mode,lo,exact,hi)
        if intersection:
            assert previous[0]-TOL<=lo<=hi+TOL<=previous[1]+2*TOL
        previous = lo,hi
        decision = request.decide(lo,hi,TOL)
        trace.append((solver.total,solver.visits,lo,hi,decision,len(solver.frontier)))
        if not solver.frontier:
            assert abs(lo-exact)<=TOL and abs(hi-exact)<=TOL
            break
        if solver.total > cap or (not force and decision != 'unresolved'):
            break
        solver.advance()
    return dict(trace=trace,seconds=perf_counter()-started,oracle_lookups=solver.evaluations,
                switches=solver.upper.switches,identity=request.candidate_id,expansions=len(trace)-1)


def hash_policy(p):
    return hashlib.sha256(p.tobytes()).hexdigest()


def archived_directional(archive,game,folder,expected):
    # #150 contains its own independent EFG adapter. Map policies by its
    # published observation, die and action ordering rather than refitting.
    spec = importlib.util.spec_from_file_location('ld4_certificates',folder/'ld4_certificates.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    independent = module.efg.build('ld4')
    public = module.public_states()
    rows = module.load(independent,archive)
    for seat in (0,1):
        ids = {}
        for i,(obs,die) in enumerate(game.groups):
            if game.seats[i] == seat:
                bids = tuple(b-1 for b in public[obs])
                ids[i] = independent.seats[seat].keys[bids,int(die)]
        for label,base,candidate in module.candidates(independent,seat,rows[seat]):
            a,b = archived_policy(archive.parent,'ld4',game),archived_policy(archive.parent,'ld4',game)
            for i,j in ids.items():
                a[i,:game.counts[i]],b[i,:game.counts[i]] = base[j],candidate[j]
            yield (seat,'150/'+label,a,b,expected['seats'][str(seat)][label]['exact'])


def benchmark(name, args, previous, directional, modes=None, run_solver=run_frontier):
    game = materialized(name)
    archived = archived_policy(args.artifacts,name,game)
    t = perf_counter()
    offers = [(*offer[:4],None) for offer in fixture_offers(game,name,archived,equilibrium(game))]
    assert len(offers) == len(previous)
    if name == 'ld4':
        offers.extend(archived_directional(args.artifacts/'ld4.npz',game,args.reference150,directional))
    generation = perf_counter()-t
    t = perf_counter()
    engines = [SequenceBR(game,seat) for seat in (0,1)]
    graphs = [Graph.from_engine(engine) for engine in engines]
    index = DirtyHistories(game.data)
    index_seconds = perf_counter()-t
    # SequenceBR builds history adjacency, depth and payoff ranges up front.
    shared = sum(graph.rows.size+len(graph.owner) for graph in graphs)
    shared += 6*len(game.data[1])+4*(len(game.data[1])-1)
    index_work = 2*len(game.data[1])-1+int((game.data[1]>=0).sum())
    limit = float(np.max(np.abs(game.data[4])))
    # Compile sparse update kernels before timed offers.
    p,_,a,b,_ = offers[0]
    warm_anchor = Anchor(engines[1-p],graphs[1-p],a)
    sparse(engines[1-p],graphs[1-p],index,warm_anchor,b,True)
    del warm_anchor
    caches = {}
    rows = []
    peaks = {}
    modes = modes or ('absolute','signed','width','influence-width','influence-width-cost')
    for n,(seat,label,base,profile,published) in enumerate(offers):
        assert np.array_equal(base[game.seats!=seat],profile[game.seats!=seat])
        engine,graph = engines[1-seat],graphs[1-seat]
        anchor_id = hash_policy(base)
        key = seat,anchor_id
        if key not in caches:
            entry = Anchor(engine,graph,base)
            t = perf_counter()
            entry.gaps = np.zeros(engine.size)
            for i,(_,lo,hi) in enumerate(graph.rows):
                entry.gaps[lo:hi] = entry.cache.best[i] - entry.cache.values[lo:hi]
            entry.gap_work = engine.size+len(graph.rows)
            entry.gap_seconds = perf_counter()-t
            caches[key] = entry
        anchor = caches[key]
        start = perf_counter()
        q = engine.coefficients(profile)
        exact = engine.reduce(q)
        seconds = perf_counter()-start
        exact_work = sum(full_work(engine,graph).values())
        delta = exact-anchor.cache.values[0]
        independent = best_responses(profile,game.data)
        assert abs(independent[1-seat]-exact)<=TOL
        assert abs(best_responses(base,game.data)[1-seat]-anchor.cache.values[0])<=TOL
        if n < len(previous):
            old = previous[n]
            assert old['player_replaced']==seat and old['scenario']==label
            assert abs(independent.sum()/2-old['candidate_half_nashconv'])<=TOL
        else:
            assert abs(delta-published)<=TOL
        sparse_run = sparse(engine,graph,index,anchor,profile,True)
        assert abs(sparse_run['value']-exact)<=TOL
        t = perf_counter()
        candidate_best = initialise(q,graph.rows)[2]
        offline_seconds = perf_counter()-t+seconds
        t = perf_counter()
        terminal = engine.terminal
        cand_reach = forward(profile,engine.tree)[:,seat]
        mass = np.bincount(engine.seq[terminal], weights=engine.tree[3][terminal]*
                           abs(engine.tree[4][terminal])*
                           abs(cand_reach[terminal]-anchor.reach[terminal]), minlength=engine.size)
        movement = np.zeros(len(graph.rows))
        for i in range(len(graph.rows)-1,-1,-1):
            parent,lo,hi = graph.rows[i]
            movement[i] = sum(mass[lo:hi])
            mass[parent] += movement[i]
        movement_seconds = perf_counter()-t
        movement_work = len(engine.tree[1])+int(terminal.sum())+engine.size+len(graph.rows)
        request = CertificateRequest(name,seat,anchor_id,hash_policy(profile),2*SLACK)
        correct = request.decide(delta,delta,TOL)
        absolute = CertificateRequest(name,seat,anchor_id,hash_policy(profile),
                                      exact-delta+2*SLACK,(exact-delta,exact-delta))
        assert absolute.decide(delta,delta,TOL)==correct
        runs = {}
        for evaluator,oracle in [('mass',None),('offline-0.1',(candidate_best,None,.1)),
                                 ('offline-0.5',(candidate_best,None,.5)),
                                 ('movement-scan',(anchor.cache.best,movement,1.))]:
            for mode in modes:
                tag = evaluator+'/'+mode
                def run():
                    return run_solver(engine,graph,base,profile,anchor,limit,delta,
                                        mode,oracle,request,8*exact_work)
                r = run()
                assert all(step[4] in (correct,'unresolved') for step in r['trace'])
                runs[tag] = r
                if n in (0,len(offers)-1):
                    peaks[tag] = max(peaks.get(tag,0),measured_peak(run))
        if n == 0:
            for last_tie in (False,True):
                for intersection in (False,True):
                    run_frontier(engine,graph,base,profile,anchor,limit,delta,'influence-width',
                                 None,request,np.inf,intersection,last_tie,force=True)
        rows.append(dict(label=label,seat=seat,anchor_id=anchor_id,
                         candidate_id=request.candidate_id,delta=delta,decision=correct,
                         full_work=exact_work,full_seconds=seconds,sparse=sparse_run,
                         anchor_work=anchor.charge,oracle_generation_seconds=offline_seconds,
                         movement_work=movement_work,movement_seconds=movement_seconds,
                         oracle_generation_work=exact_work+graph.comparisons+len(graph.rows),
                         frontiers=runs))
    return dict(rows=rows,setup=dict(graph_entries=shared,index_entries=index_work,
                structural_seconds=index_seconds,proposal_generation_seconds=generation,
                utility_bound=limit,anchors=[dict(work=a.charge,seconds=a.seconds,bytes=a.bytes,
                gap_work=a.gap_work,gap_seconds=a.gap_seconds,gap_bytes=a.gaps.nbytes)
                for a in caches.values()]),
                sampled_transient_peaks=peaks)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('artifacts',type=Path)
    p.add_argument('baseline149',type=Path)
    p.add_argument('reference150',type=Path)
    p.add_argument('baseline150',type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    prior = json.loads(args.baseline149.read_bytes())
    published = json.loads(args.baseline150.read_bytes())
    assert hashlib.sha256((args.artifacts/'ld4.npz').read_bytes()).hexdigest()==published['teacher_sha256']
    result = {name:benchmark(name,args,prior[name]['cases'],published)
              for name in ('kuhn','lp3','ld4')}
    print(json.dumps(result,allow_nan=False,default=lambda x:x.item()))
