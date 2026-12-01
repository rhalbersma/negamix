"""Small controlled root-sensitive solver comparison. SPDX-License-Identifier: BSL-1.0."""

import argparse
from collections import deque
import gzip
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.optimize import linprog

from generic_leduc_games import load_game
from generic_neural_cfr import features, readout
from generic_neural_tree import best_responses, policy
from negamix_throughput import LocalGame
from pinned_root_controller import Controller, RootSearch
from pinned_root_oracle import PinnedOracle
from root_equilibrium_replay import decomposition, orbit
from root_security_geometry import RootGeometry
from run_negamix_implicit import write
from strategic_acceleration import GameChart


GRID=(1,2,4,8,16,32,64,128,256)


class Bundle:
    """A bounded cutting-plane model of v(p), with paid LP checks."""

    def __init__(self, oracle, strategy):
        self.chart=RootGeometry(oracle)
        self.oracle=oracle
        self.strategy=strategy.copy()
        self.coordinates=self.chart.rows,self.chart.actions
        self.planes=deque(maxlen=8)
        self.pins=0
        self.masters=0
        self.master_failures=0
        self.verify_seat=0
        self.radius=.25
        self.value=-np.inf
        self.try_policy(strategy)

    def try_policy(self,p):
        plane=self.chart.at(p)
        self.pins+=1
        g=plane.gradient[self.coordinates]
        self.planes.append((g,plane.value-g@p[self.coordinates]))
        if plane.value < self.value+1e-12:
            return False
        end=self.oracle.flow[self.oracle.seat].shape[1]
        completion=self.oracle.behavior(plane.security.x[:end],self.strategy)
        # Exact witness security against all replies. The opponent remains
        # frozen on these root-only offers.
        trial=best_responses(completion,self.oracle.game.data)
        old=best_responses(self.strategy,self.oracle.game.data)
        self.verify_seat+=4
        if trial[1]>old[1]+2e-13:
            return False
        self.strategy=completion
        self.value=plane.value
        return True

    def offer_rival(self,p):
        rival=self.oracle.game.seats!=self.oracle.seat
        candidate=self.strategy.copy()
        candidate[rival]=p[rival]
        next_br=best_responses(candidate,self.oracle.game.data)
        old_br=best_responses(self.strategy,self.oracle.game.data)
        self.verify_seat+=4
        if next_br[self.oracle.seat] <= old_br[self.oracle.seat]+2e-13:
            self.strategy=candidate

    def step(self):
        p=self.strategy[self.coordinates]
        n=len(p)
        eq=np.zeros((len(self.oracle.rows),n+1))
        for j,i in enumerate(self.oracle.rows):
            eq[j,:n]=np.asarray(self.chart.rows)==i
        bounds=[(max(0.,x-self.radius),min(1.,x+self.radius)) for x in p]+[(None,None)]
        result=linprog(np.r_[np.zeros(n),-1.],
                       A_ub=[np.r_[-g,1.] for g,_ in self.planes],
                       b_ub=[a for _,a in self.planes],
                       A_eq=eq,b_eq=np.ones(len(eq)),bounds=bounds,method='highs',
                       options=dict(presolve=False, primal_feasibility_tolerance=1e-10,
                                    dual_feasibility_tolerance=1e-10))
        self.masters+=1
        if not result.success:
            self.master_failures+=1
            self.radius=min(.4,2*self.radius)
            return
        candidate=self.strategy.copy()
        candidate[self.coordinates]=np.maximum(result.x[:-1],0.)
        candidate[self.oracle.rows] /= candidate[self.oracle.rows].sum(axis=1,keepdims=True)
        accepted=self.try_policy(candidate)
        self.radius=np.clip(self.radius*(1.15 if accepted else .5),1e-8,.4)


def frozen(game,name):
    tag=f'{name}-cfr+-neural-s0.npz'
    with ZipFile(f'results/generic-neural-ladder/{name}-checkpoints.zip') as archive:
        with np.load(BytesIO(archive.read(tag)),allow_pickle=False) as cp:
            w,b,f,_,_=features(game.observations,0)
            np.testing.assert_array_equal(cp['w'],w)
            np.testing.assert_array_equal(cp['b'],b)
            return readout(game,cp['regret'],f,True,2e-13)


def trial(name, start, game, oracle, stream, label):
    def record(method, step, profile, seconds, work, memory, **more):
        write(stream,dict(game=name,start=label,method=method,effort=step,seconds=seconds,
                          memory_arrays=memory,**work,**decomposition(oracle,profile),**more))
    record('direct',0,start,0.,dict(critic_sweeps=0),start.nbytes)
    tuned=GameChart(name).params
    for method, params in (('cfr+',None),('dcfr',None),('mmd',(.1,1.,.05)),
                           ('accelerated-mmd',tuned)):
        it=orbit(game,start,method,GRID,params or (.1,1.,.05))
        for s in it:
            if s.step:
                # The raw strategic controls are measured before any safety graft.
                profile=s.current if 'mmd' in method else s.average
                record(method,s.step,profile,s.elapsed,dict(critic_sweeps=2*s.step),
                       start.nbytes*(4 if 'mmd' in method else 3),deployed=False)
    for method in ('pr41','root-only-plus-full','root-dual-bundle'):
        began=perf_counter()
        if method=='root-dual-bundle':
            bundle=Bundle(oracle,start)
            full=orbit(game,start,'cfr+',range(1,max(GRID)+1))
            next(full)
            sweeps=0
        else:
            local=LocalGame(name)
            session=RootSearch(local,start,capacity=262144,trace_limit=0)
            c=Controller(session,scouts=method=='pr41')
        elapsed=perf_counter()-began
        next_grid=0
        passes=0
        for t in range(1,max(GRID)+1):
            began=perf_counter()
            if method=='root-dual-bundle':
                if t%4==0:
                    full_candidate=next(full).average
                    bundle.try_policy(full_candidate)
                    bundle.offer_rival(full_candidate)
                    sweeps+=2
                else:
                    bundle.step()
                p=bundle.strategy
                memory=p.nbytes*4+sum(g.nbytes for g,_ in bundle.planes)
                work=dict(critic_sweeps=sweeps,pinned_lps=bundle.pins,master_lps=bundle.masters,
                          exact_br_seat=bundle.verify_seat,master_failures=bundle.master_failures)
            elif t==GRID[next_grid]:
                increment=t-(GRID[next_grid-1] if next_grid else 0)
                mode='adaptive' if method=='pr41' else (
                    'uniform-full' if (next_grid+1)%3==0 else 'strategic-only')
                detail=c.step(increment,mode)
                p=c.witness
                passes+=detail['prefix_passes']
                memory=session.working_bytes+p.nbytes
                work=dict(critic_sweeps=passes,successor_edges=local.generated_edges,
                          leaf_edges=session.work.leaf_edges,map_edges=session.work.map_edges)
            elapsed+=perf_counter()-began
            if t==GRID[next_grid]:
                record(method,t,p,elapsed,work,memory,deployed=True)
                next_grid+=1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    arg=parser.parse_args()
    with gzip.open(arg.output,'wt') as stream:
        for name in ('perturbed','kuhn','leduc'):
            g=load_game(name)
            oracle=PinnedOracle(g)
            neutral=policy(np.ones((len(g.counts),g.data[-1])),g.counts)
            # JIT warmup stays outside measured costs.
            list(orbit(g,neutral,'cfr+',(1,)))
            list(orbit(g,neutral,'mmd',(1,)))
            Controller(RootSearch(LocalGame(name),neutral,capacity=262144)).step(2)
            start=policy(np.random.default_rng(42).uniform(.2,1.,neutral.shape),g.counts)
            trial(name,start,g,oracle,stream,'seed42')
            if name=='leduc':
                trial(name,frozen(g,name),g,oracle,stream,'frozen-cfr-current')
            print(name,flush=True)


if __name__=='__main__':
    main()
