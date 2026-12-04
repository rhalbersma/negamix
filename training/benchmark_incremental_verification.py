# SPDX-License-Identifier: BSL-1.0
"""Replay PR #149's 37 fixed offers with cached sequence propagation."""
import argparse
from fractions import Fraction
import gzip
import heapq
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import torch

from incremental_strategic_dp import Cache, DirtyHistories, Graph, deltas
from verify_strategic_proposals import (BATCH, SLACK, TOL, SequenceBR, candidate_cases,
    equilibrium, materialized, policy, best_responses, forward, toy)

FIELDS=('history_visits','coefficient_updates','sequence_updates','infoset_updates',
        'comparisons','maintenance_entries','bookkeeping_entries')


def full_work(engine, graph):
    return dict(history_visits=len(engine.tree[1]),coefficient_updates=int(engine.terminal.sum()),
                sequence_updates=len(graph.rows),infoset_updates=len(graph.rows),
                comparisons=graph.comparisons,maintenance_entries=engine.size,bookkeeping_entries=0)


def floats(x):
    return Fraction.from_float(float(x))


def exact_reduce(graph,coef):
    v=list(coef)
    for j,a,b in reversed(graph.rows):
        v[j]+=max(v[a:b])
    return v[0]


def residual_radius(graph, computed, exact_coefficients):
    # The computed vector is the exact DP of coefficients perturbed by its
    # Bellman residuals. Every feasible opponent realization entry is <=1.
    v=[floats(x) for x in computed]
    residual=[a-b for a,b in zip(v,exact_coefficients)]
    for j,a,b in graph.rows:
        residual[j]-=max(v[a:b])
    return sum(map(abs,residual))


def frontier(engine,graph,sigma,order,target,incremental,audit=None,rational=False):
    started=perf_counter()
    _,owners,info,chance,*_=engine.tree
    # In the incremental arm a COEF delta remains sparse from the frontier to
    # the cache. An optional full-sweep shadow is used only in the audit run.
    store=np.zeros((2,engine.size)) if not incremental or audit is not None else None
    caches=[Cache(graph),Cache(graph)] if incremental else None
    changes=[{},{}]
    raw_counts=np.zeros(2,dtype=int)
    pq=[]
    nodes=sweeps=0
    trace=[]
    old=(-np.inf,np.inf)
    audit_error=0.
    rigorous_radius=0.
    exact_store=[[Fraction(0)]*engine.size for _ in range(2)] if rational else None

    def change(h,own,direction):
        mass=chance[h]*own
        seq=engine.seq[h]
        for k,bound in enumerate((engine.lo[h],engine.hi[h])):
            x=direction*mass*bound
            if store is not None:
                store[k,seq]+=x
            if incremental and x:
                changes[k][seq]=changes[k].get(seq,0.)+x
            if x:
                raw_counts[k]+=1
            if rational:
                exact_store[k][seq]+=direction*floats(chance[h])*ownq[h]*floats(bound)

    def add(h,own):
        nonlocal nodes
        nodes+=1
        change(h,own,1)
        if engine.children[h] and chance[h]*own and engine.hi[h]>engine.lo[h]:
            rank=engine.depth[h] if order=='uniform' else -chance[h]*own*(engine.hi[h]-engine.lo[h])
            heapq.heappush(pq,(rank,h,own))

    ownq={0:Fraction(1)}
    add(0,1.)
    decision='unresolved'
    while True:
        sweeps+=1
        if caches is not None:
            vals=[cache.update(list(d),list(d.values())) for cache,d in zip(caches,changes)]
            for d in changes:
                d.clear()
        else:
            vals=[engine.reduce(x) for x in store]
        lo,hi=vals
        if audit is not None:
            shadow=[engine.reduce(x) for x in store]
            discrepancy=max(abs(x-y) for x,y in zip(vals,shadow))
            audit_error=max(audit_error,discrepancy)
            assert discrepancy<=TOL
            assert lo-TOL<=audit<=hi+TOL
            assert lo>=old[0]-TOL and hi<=old[1]+TOL
        if rational:
            precise=[exact_reduce(graph,v) for v in exact_store]
            # Convert exact rational endpoints to outward binary64 endpoints.
            a,b=[float(x) for x in precise]
            if floats(a)>precise[0]:
                a=np.nextafter(a,-np.inf)
            if floats(b)<precise[1]:
                b=np.nextafter(b,np.inf)
            assert floats(a)<=precise[0] and floats(b)>=precise[1]
            assert abs(lo-a)<=TOL and abs(hi-b)<=TOL
            if caches is not None:
                for cache,coeff,exact in zip(caches,exact_store,precise):
                    radius=residual_radius(graph,cache.values,coeff)
                    assert abs(floats(cache.values[0])-exact)<=radius
                    rigorous_radius=max(rigorous_radius,float(radius))
        old=lo,hi
        if caches is None:
            n=2*sweeps
            stats=dict(sequence_updates=n*len(graph.rows),infoset_updates=n*len(graph.rows),
                       comparisons=n*graph.comparisons,switches=None,maintenance_entries=(2+n)*engine.size,
                       cached_coefficient_updates=None)
        else:
            counters=[c.counters() for c in caches]
            stats={k:sum(c[k] for c in counters) for k in counters[0]}
            stats['cached_coefficient_updates']=stats.pop('coefficient_updates')
            stats['maintenance_entries']=2*(3*engine.size+3*len(graph.rows))
        stats.update(history_visits=nodes,coefficient_updates=int(raw_counts.sum()),
                     bookkeeping_entries=nodes)
        work=sum(stats[k] for k in FIELDS)
        trace.append(dict(nodes=nodes,lower=lo,upper=hi,work=work,seconds=perf_counter()-started))
        if target is not None and hi+TOL<=target:
            decision='admit'
            break
        if target is not None and lo-TOL>target:
            decision='reject'
            break
        if not pq:
            break
        stop=nodes+BATCH
        while pq and nodes<stop:
            _,h,own=heapq.heappop(pq)
            change(h,own,-1)
            for a,c in engine.children[h]:
                fixed=owners[h]==1-engine.seat
                if rational:
                    ownq[c]=ownq[h]*(floats(sigma[info[h],a]) if fixed else 1)
                add(c,own*sigma[info[h],a] if fixed else own)
    return dict(decision=decision,lower=lo,upper=hi,work=work,seconds=perf_counter()-started,
                trace=trace,audit_max_difference=audit_error,rigorous_radius=rigorous_radius,**stats)


class Anchor:
    def __init__(self,engine,graph,p):
        t=perf_counter()
        self.reach=forward(p,engine.tree)[:,1-engine.seat].copy()
        self.coef=engine.coefficients(p)
        self.cache=Cache(graph,self.coef)
        self.p=p
        self.seconds=perf_counter()-t
        self.charge=2*len(engine.tree[1])+int(engine.terminal.sum())+graph.comparisons+2*len(graph.rows)+engine.size

    @property
    def bytes(self):
        return self.reach.nbytes+self.coef.nbytes+self.cache.bytes+self.p.nbytes


def sparse(engine,graph,index,anchor,candidate,incremental):
    start=perf_counter()
    children,owners,info,chance,utility,*_=engine.tree
    changed=np.flatnonzero(np.any(candidate!=anchor.p,axis=1))
    assert np.all(engine.tree[-2][changed]==1-engine.seat)
    roots,lookups=index.roots(changed)
    delta,visits,writes=deltas(roots,index.end,children,owners,info,chance,utility,
                              engine.seq,engine.seat,anchor.reach,candidate,engine.size)
    nz=np.flatnonzero(delta)
    stats=dict(history_visits=visits,coefficient_updates=writes,bookkeeping_entries=lookups+
               len(engine.tree[-3])+engine.size)
    if incremental:
        cache=anchor.cache.copy()
        value=cache.update(nz,delta[nz])
        stats.update(cache.counters())
        stats['coefficient_updates']+=writes
        stats['maintenance_entries']=3*engine.size+3*len(graph.rows)
    else:
        value=engine.reduce(anchor.coef+delta)
        stats.update(sequence_updates=len(graph.rows),infoset_updates=len(graph.rows),
                     comparisons=graph.comparisons,switches=None,
                     maintenance_entries=2*engine.size)
    return dict(value=value,changed_rows=len(changed),dirty_roots=len(roots),**stats,
                work=sum(stats[k] for k in FIELDS),seconds=perf_counter()-start)


def warm_and_test():
    from incremental_strategic_dp import Graph
    # Ties choose first action. A switch within a tied maximum does not
    # propagate a zero aggregate; signed deltas can restore the tie.
    graph=Graph(np.array([[0,1,3],[2,3,5]],dtype=np.int64),
                np.array([-1,0,0,1,1],dtype=np.int64))
    coeff=np.zeros(5)
    cache=Cache(graph,coeff)
    rng=np.random.default_rng(55149)
    for _ in range(100):
        changes=rng.integers(-2,3,7)*.125
        indices=rng.integers(0,5,7)
        np.add.at(coeff,indices,changes)
        got=cache.update(indices,changes)
        expected=exact_reduce(graph,[floats(x) for x in coeff])
        assert floats(got)==expected
    tie=Cache(graph)
    assert tie.update([3,4],[.5,.5])==.5 and tie.actions[1]==3
    assert tie.update([3],[-.25])==.5 and tie.actions[1]==4
    assert tie.update([3],[.25])==.5 and tie.actions[1]==3
    assert tie.switches>=2
    # FP inputs with an exact answer of one can cancel in a different order.
    # This fixture is outside the payoff scale and intentionally adversarial.
    huge=Cache(graph)
    huge.update([0,0,0],[1e16,1.,-1e16])
    exact_coef=[Fraction(1),Fraction(0),Fraction(0),Fraction(0),Fraction(0)]
    assert huge.values[0]==0. and residual_radius(graph,huge.values,exact_coef)==1.
    # Two independent ready subtrees reach the same partial frontier.
    batches=[([2,3],[-.125,.375]),([1,4],[.25,-.25])]
    a,b=Cache(graph),Cache(graph)
    for i in [0,1]:
        a.update(*batches[i])
    for i in [1,0]:
        b.update(*batches[i])
    assert np.array_equal(a.values,b.values) and np.array_equal(a.actions,b.actions)
    checks={}
    for name in ('chance','exclusive','nested','hidden'):
        game=toy(name)
        engine=SequenceBR(game,1)
        graph=Graph.from_engine(engine)
        p=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
        value=engine.reduce(engine.coefficients(p))
        outputs=[frontier(engine,graph,p,order,None,True,audit=value,rational=True)
                 for order in ('uniform','selective')]
        for v in outputs:
            assert abs(v['lower']-value)<=TOL and abs(v['upper']-value)<=TOL
        assert outputs[0]['history_visits']==outputs[1]['history_visits']
        assert np.allclose([outputs[0]['lower'],outputs[0]['upper']],
                           [outputs[1]['lower'],outputs[1]['upper']],rtol=0.,atol=TOL)
        p2=p.copy()
        p2[game.seats==0]=[0.,1.]
        anchored=Anchor(engine,graph,p)
        index=DirtyHistories(engine.tree)
        for inc in (False,True):
            assert abs(sparse(engine,graph,index,anchored,p2,inc)['value']-
                       engine.reduce(engine.coefficients(p2)))<=TOL
        checks[name]=dict(exact=value,visits=outputs[0]['history_visits'],
                          all_batches_checked=sum(len(v['trace']) for v in outputs),
                          max_rational_residual_radius=max(v['rigorous_radius'] for v in outputs))
    return dict(signed_tie_trials=100,fixtures=checks)


def measured_peak(call):
    tracemalloc.start()
    try:
        call()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def archived_policy(root,name,game):
    path=root/(name+'.npz' if name=='ld4' else name+'.pt.gz')
    if name=='ld4':
        with np.load(path,allow_pickle=False) as data:
            return data['deployed']
    with gzip.open(path,'rb') as stream:
        return policy(torch.load(stream,weights_only=False)['state'][2],game.counts)


def fixture_offers(game,name,archived,ref):
    offers=list(candidate_cases(game,archived,ref))
    if name=='ld4':
        from itertools import product
        rows=np.flatnonzero((game.groups[:,0]==1)&(game.seats==1))
        candidate=archived.copy()
        best=-np.inf
        for slots in product(*(range(game.counts[i]) for i in rows)):
            candidate[rows]=0.
            candidate[rows,slots]=1.
            v=best_responses(candidate,game.data)[0]
            if v>best:
                best,selected=v,candidate.copy()
        offers.append((1,'adversarial-private-types-observation-1',archived,selected,archived))
    return offers


def benchmark(root,name,prior):
    started=perf_counter()
    game=materialized(name)
    archived=archived_policy(root,name,game)
    ref=equilibrium(game)
    engines=tuple(SequenceBR(game,s) for s in (0,1))
    inputs_seconds=perf_counter()-started
    t=perf_counter()
    offers=fixture_offers(game,name,archived,ref)
    proposals_seconds=perf_counter()-t
    assert len(offers)==len(prior)
    t=perf_counter()
    graphs=tuple(Graph.from_engine(e) for e in engines)
    graph_seconds=perf_counter()-t
    t=perf_counter()
    index=DirtyHistories(game.data)
    index_seconds=perf_counter()-t
    graph_entries=sum(g.rows.size+g.owner.size for g in graphs)
    index_entries=2*len(game.data[1])-1+int((game.data[1]>=0).sum())
    caches={}
    cases=[]
    peaks={}
    for n,((seat,label,base,proposal,_),earlier) in enumerate(zip(offers,prior,strict=True)):
        assert label==earlier['scenario'] and seat==earlier['player_replaced']
        opponent=1-seat
        engine,graph=engines[opponent],graphs[opponent]
        anchor_br=best_responses(base,game.data)
        target=float(anchor_br[opponent]+2*SLACK)
        start=perf_counter()
        exact=engine.reduce(engine.coefficients(proposal))
        full_seconds=perf_counter()-start
        check=best_responses(proposal,game.data)
        assert abs(check[opponent]-exact)<=TOL
        assert abs(check.sum()/2-earlier['candidate_half_nashconv'])<=TOL
        assert abs(anchor_br.sum()/2-earlier['anchor_half_nashconv'])<=TOL
        assert abs(check[seat]-anchor_br[seat])<=TOL
        truth='admit' if exact+TOL<=target else 'reject' if exact-TOL>target else 'unresolved'
        full=full_work(engine,graph)
        work=sum(full.values())
        row=dict(scenario=label,seat=seat,truth=truth,
                 improvement=float((anchor_br[opponent]-exact)/2),
                 modes={'full':dict(value=exact,decision=truth,seconds=full_seconds,work=work,**full)})
        anchor_id=(opponent,base.tobytes())
        if anchor_id not in caches:
            caches[anchor_id]=Anchor(engine,graph,base)
        anchor=caches[anchor_id]
        row.update(anchor_setup_work=anchor.charge,anchor_setup_seconds=anchor.seconds,
                   changed_rows=int(np.any(base!=proposal,axis=1).sum()),
                   dense_control=label in ('repair-toward-archive','uniform-contamination'))
        calls={'full':lambda:engine.reduce(engine.coefficients(proposal))}
        for inc in (False,True):
            key='anchor-cached-dp' if inc else 'anchor-cached-sweep'
            v=sparse(engine,graph,index,anchor,proposal,inc)
            assert abs(v['value']-exact)<=TOL
            row['modes'][key]=dict(v,decision=truth)
            calls[key]=lambda inc=inc:sparse(engine,graph,index,anchor,proposal,inc)
        for order in ('uniform','selective'):
            for inc in (False,True):
                key=order+('-incremental' if inc else '-global')
                v=frontier(engine,graph,proposal,order,target,inc)
                audited=frontier(engine,graph,proposal,order,target,inc,audit=exact)
                assert v['decision']==audited['decision']
                v['audited_batches']=len(audited['trace'])
                v['audit_max_difference']=audited['audit_max_difference']
                assert len(v['trace'])==len(audited['trace'])
                for a,b in zip(v['trace'],audited['trace']):
                    assert a['nodes']==b['nodes'] and a['lower']==b['lower'] and a['upper']==b['upper']
                assert v['decision']==earlier['results'][order]['decision']
                assert v['history_visits']==earlier['results'][order]['node_visits']
                row['modes'][key]=v
                calls[key]=lambda order=order,inc=inc:frontier(engine,graph,proposal,order,target,inc)
                affordable=[x for x in v['trace'] if x['work']<=work]
                tail=affordable[-1] if affordable else None
                v['matched_work']=dict(decision=v['decision'] if tail is v['trace'][-1] else 'unresolved',
                                       work=tail['work'] if tail else 0,node_visits=tail['nodes'] if tail else 0)
        for k,call in calls.items():
            peaks[k]=max(peaks.get(k,0),measured_peak(call))
        cases.append(row)
    result=dict(cases=cases,python_visible_transient_peak_bytes=peaks,
                setup=dict(inputs_seconds=inputs_seconds,proposal_construction_seconds=proposals_seconds,
                           frontier_graph_entries=graph_entries,frontier_graph_seconds=graph_seconds,
                           frontier_graph_bytes=sum(g.bytes for g in graphs),
                           history_index_entries=index_entries,history_index_seconds=index_seconds,
                           anchor_count=len(caches),anchor_entries=sum(a.charge for a in caches.values()),
                           anchor_seconds=sum(a.seconds for a in caches.values()),
                           anchor_arrays_bytes=sum(a.bytes for a in caches.values())))
    result['summary']=summarize(result)
    return result


def summarize(result):
    cases=result['cases']
    prep=result['setup']
    out={}
    full=sum(c['modes']['full']['work'] for c in cases)
    for label in cases[0]['modes']:
        rows=[c['modes'][label] for c in cases]
        totals={k:sum(r.get(k,0) or 0 for r in rows) for k in FIELDS}
        total=sum(r['work'] for r in rows)
        base_setup=0.
        cold_setup=0.
        if label!='full':
            base_setup=prep['frontier_graph_entries']
            cold_setup=base_setup*len(rows)
        if label.startswith('anchor'):
            base_setup+=prep['history_index_entries']+prep['anchor_entries']
            cold_setup+=prep['history_index_entries']*len(rows)+sum(c['anchor_setup_work'] for c in cases)
        benefit=sum(max(c['improvement'],0.) for c,r in zip(cases,rows) if r['decision']=='admit')
        saved=(full-total)/len(rows)
        setup_seconds=0. if label=='full' else prep['frontier_graph_seconds']
        cold_seconds=setup_seconds*len(rows)
        if label.startswith('anchor'):
            setup_seconds+=prep['history_index_seconds']+prep['anchor_seconds']
            cold_seconds+=prep['history_index_seconds']*len(rows)+sum(c['anchor_setup_seconds'] for c in cases)
        timed=sum(r['seconds'] for r in rows)
        time_saved=(sum(c['modes']['full']['seconds'] for c in cases)-timed)/len(rows)
        out[label]=dict(**totals,total_candidate_work=total,cold_work=total+cold_setup,
                        amortized_work=total+base_setup,work_relative_full=(total+base_setup)/full,
                        seconds=timed,cold_seconds=timed+cold_seconds,amortized_seconds=timed+setup_seconds,useful=benefit,
                        useful_per_amortized_work=benefit/(total+base_setup),
                        mean_amortized_break_even_proposals=(
                            int(np.ceil(base_setup/saved)) if saved>0 else None),
                        mean_amortized_time_break_even_proposals=(
                            int(np.ceil(setup_seconds/time_saved)) if time_saved>0 else None),
                        false_admissions=sum(r['decision']=='admit' and c['truth']=='reject' for c,r in zip(cases,rows)),
                        certified_rejections=sum(r['decision']=='reject' for r in rows),
                        unresolved=sum(r['decision']=='unresolved' for r in rows),
                        maximizing_switches=sum(r.get('switches') or 0 for r in rows),
                        matched_work_useful=sum(max(c['improvement'],0.) for c,r in zip(cases,rows)
                            if r.get('matched_work',{}).get('decision')=='admit') if 'matched_work' in rows[0] else None)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('artifacts',type=Path)
    p.add_argument('prior_results',type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    prior=json.loads(args.prior_results.read_bytes())
    result=dict(audit=warm_and_test())
    for game in ('kuhn','lp3','ld4'):
        result[game]=benchmark(args.artifacts,game,prior[game]['cases'])
    print(json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.item()))
