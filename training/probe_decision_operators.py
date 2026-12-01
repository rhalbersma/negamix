"""Charge root proposal and verification separately. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np

from decision_cases import cases, BLUNDER, TARGET
from decision_operators import WitnessContext, shortlist, strict_replacement
from generic_leduc_games import GAMES_ORDER
from generic_neural_tree import best_responses, policy
from generic_negamix import cached_profile, prefix, proposal
from negamix_throughput import LocalGame
from pinned_root_controller import RootSearch, Controller
from pinned_root_oracle import PinnedOracle
from probe_root_sensitive import Bundle
from root_equilibrium_replay import orbit
from run_negamix_implicit import write
from strategic_acceleration import GameChart, KUHN_TUNED
from spectral_control import single_mode


GRID=(1,2,4,8,16)
CHEAP=('cfv','witness','witness-bundle','finite','local')


class RawSearch(RootSearch):
    def generator(self,*args,**kwargs):
        self.raw_candidate,stats=super().generator(*args,**kwargs)
        return self.raw_candidate,stats


class RawBundle(Bundle):
    def try_policy(self,p):
        self.raw_candidate=p.copy()
        return super().try_policy(p)


class Proposer:
    def __init__(self,game,profile,method):
        self.context=WitnessContext(game)
        self.method=method
        self.inc=profile.copy()
        self.rival=profile.copy()
        self.steps=0
        self.accepted=0
        self.planes=[]
        self.edges=0
        self.layout=None
        if method=='local':
            self.layout=prefix(game,2,fast=True)
        self.inc_upper=self.context.upper(profile).value(profile[self.context.rows])

    def step(self):
        c=self.context
        self.steps+=1
        if self.method=='local':
            full=prefix(c.game,None,fast=True)
            fixed=cached_profile(c.game,self.inc,full)
            _,candidate,_=proposal(c.game,self.layout,self.inc,fixed,2,'cfr+',True)
            candidate[c.game.seats==1]=self.inc[c.game.seats==1]
            self.edges+=len(full.nodes)+4*len(self.layout.nodes)
            forecast=None
        else:
            if self.method in ('witness','witness-bundle'):
                self.planes.append(c.upper(self.rival))
                self.planes=self.planes[-(3 if self.method=='witness-bundle' else 1):]
                directions=[q.coefficients for q in self.planes]
            elif self.method=='finite':
                directions=[c.finite_difference(self.inc)]
            else:
                directions=[c.cfv(self.inc)]
            self.inc_upper=min([self.inc_upper,*[p.value(self.inc[c.rows]) for p in self.planes]])
            forecast,candidate=shortlist(c,self.inc,directions,self.planes,
                                         scales=(.01,.04,.16,.64,1.) if self.planes else (.04,))
        lower,self.rival=c.loss_reply(candidate)
        # Tighten the incumbent upper bound with a newly constructed legal reply.
        if self.method=='witness-bundle':
            new=c.upper(self.rival)
            self.planes.append(new)
            self.planes=self.planes[-3:]
            self.inc_upper=min(self.inc_upper,new.value(self.inc[c.rows]))
        prior=self.inc_upper
        accept=strict_replacement(lower,prior)
        if accept:
            self.inc=candidate.copy()
            self.inc_upper=c.upper(self.rival).value(self.inc[c.rows])
            self.accepted+=1
        return candidate,forecast,lower,prior,accept

    def bytes(self):
        return self.inc.nbytes+self.rival.nbytes+sum(s.coefficients.nbytes for s in self.planes)


def measure(name, seed, kind, game, initial, stream, methods):
    o=PinnedOracle(game,observation=0,seat=0)
    cache={}
    start=o.loss(initial)[0]

    def quality(p):
        key=p[o.rows].tobytes()
        if key not in cache:
            cache[key]=o.solve(p).value
        v=cache[key]
        br=best_responses(p,game.data)
        return dict(root_loss=max(0.,o.equilibrium.value-v),root_value=v,
                    continuation=max(0.,v+br[1]),game_value=max(0.,br[0]-o.equilibrium.value),
                    certificate_gap=float(br.sum()),exploit=float(.5*br.sum()))

    def record(method, idx, raw, deployed, seconds, **metrics):
        a,b=quality(raw),quality(deployed)
        assert not metrics.get('strict') or b['root_loss']<=start+2e-9
        out=dict(game=name,seed=seed,kind=kind,method=method,effort=idx,
                 seconds=seconds,initial_loss=start,raw=a,deployed=b,
                 raw_blunder=a['root_loss']>=BLUNDER,deployed_blunder=b['root_loss']>=BLUNDER,
                 target=b['root_loss']<=TARGET,**metrics)
        if name.startswith('rare-'):
            out.update(conditional_rare_raw=float(raw[o.rows[-1],1]),
                       conditional_rare_deployed=float(deployed[o.rows[-1],1]))
        write(stream,out)

    record('direct',0,initial,initial,0.)
    for method in methods:
        if method in CHEAP:
            now=perf_counter()
            search=Proposer(game,initial,method)
            elapsed=perf_counter()-now
            for i in range(1,GRID[-1]+1):
                now=perf_counter()
                raw,forecast,lower,upper,accepted=search.step()
                elapsed+=perf_counter()-now
                if i in GRID:
                    record(method,i,raw,search.inc,elapsed,forecast=forecast,lower=lower,
                           previous_upper=upper,accepted=accepted,total_accepted=search.accepted,
                           strict=True,br_passes=search.context.br_passes,
                           critic_passes=search.context.critic_passes,edges=search.edges,
                           retained=search.bytes(),online_lp=0)
        elif method in ('cfr+','dcfr','mmd','accelerated-mmd'):
            params=(.1,1.,.05)
            if method=='accelerated-mmd':
                params=(KUHN_TUNED if name=='kuhn' else
                        GameChart(name).params if name in ('rps','perturbed') else
                        single_mode(1.) if name=='pennies' else
                        (.226665,1.030024,.103895))
            for s in orbit(game,initial,method,GRID,params):
                if s.step:
                    p=s.current if 'mmd' in method else s.average
                    record(method,s.step,p,p,s.elapsed,critic_passes=2*s.step,
                           retained=initial.nbytes*4,online_lp=0,deployment='raw-follow')
        elif method=='pr41' and name in GAMES_ORDER:
            now=perf_counter()
            s=RawSearch(LocalGame(name),initial,capacity=262144,trace_limit=32)
            c=Controller(s)
            elapsed=perf_counter()-now
            old=0
            passes=0
            for i in GRID:
                now=perf_counter()
                d=c.step(i-old)
                elapsed+=perf_counter()-now
                passes+=d['prefix_passes']
                raw=s.raw_candidate
                record(method,i,raw,c.witness,elapsed,critic_passes=passes,
                       retained=s.working_bytes,edges=s.game.generated_edges,
                       online_lp=0)
                old=i
        elif method=='lp-bundle':
            now=perf_counter()
            b=RawBundle(o,initial)
            full=orbit(game,initial,'cfr+',range(1,GRID[-1]+1))
            next(full)
            sweeps=0
            elapsed=perf_counter()-now
            for i in range(1,GRID[-1]+1):
                now=perf_counter()
                if i%4==0:
                    offer=next(full).average
                    b.try_policy(offer)
                    b.offer_rival(offer)
                    sweeps+=2
                else:
                    b.step()
                elapsed+=perf_counter()-now
                if i in GRID:
                    record(method,i,b.raw_candidate,b.strategy,elapsed,online_lp=b.pins+b.masters,
                           br_passes=b.verify_seat,retained=b.strategy.nbytes+
                           sum(x.nbytes for x,_ in b.planes),critic_passes=sweeps)
    if name=='leduc' and seed==0 and kind=='current':
        for method in CHEAP:
            tracemalloc.start()
            try:
                search=Proposer(game,initial,method)
                search.step()
                retained, peak=tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            write(stream,dict(game=name,seed=seed,kind=kind,method=method,section='memory',
                              traced_retained=retained,traced_peak=peak))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    methods=(*CHEAP,'cfr+','dcfr','mmd','accelerated-mmd','pr41','lp-bundle')
    warm=next(cases())
    _,_,_,g,p=warm
    for m in CHEAP:
        Proposer(g,p,m).step()
    for method in ('cfr+','dcfr','mmd'):
        list(orbit(g,p,method,(2,)))
    Controller(RootSearch(LocalGame('pennies'),p,capacity=262144)).step(2)
    with gzip.open(args.output,'wt') as stream:
        for name,seed,kind,game,profile in cases():
            if seed==43:
                continue
            if name in GAMES_ORDER:
                selected=methods
            else:
                selected=tuple(m for m in methods if m!='pr41')
            measure(name,seed,kind,game,profile,stream,selected)
            print(name,seed,kind,flush=True)


if __name__=='__main__':
    main()
