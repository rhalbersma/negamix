"""Measure reach-only contraction versus rebuilding a branch map. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import policy
from negamix_boundary import local_map, realization, response
from negamix_nested import NestedSearch


def probe(game,depth):
    neutral=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
    s=NestedSearch(game,neutral)
    for obs in range(len(game.observations)):
        f=s.public.forest(obs)
        for hero in (0,1):
            s.incumbent=neutral.copy()
            old,m,*_=s.inherit(f,depth,hero)
            selected=s.layout(f,depth)[3]
            if not len(m.hero_infos) or not np.any(m.hero_keys[:,0]>=0):
                continue
            rng=np.random.default_rng(obs+55*hero)
            k,a=m.hero_keys[m.hero_keys[:,0]>=0][0]
            count=game.counts[k]
            if count<2:
                continue
            moved=s.incumbent.copy()
            moved[k,:count]=rng.dirichlet(np.ones(count))
            s.incumbent=moved
            hits,rebuilds=[],[]
            for _ in range(5):
                t=perf_counter()
                new,stored,hit,invalid,_=s.inherit(f,depth,hero)
                hits.append(perf_counter()-t)
                assert hit and not invalid and m is stored
                assert not np.array_equal(old.reach,new.reach)
                t=perf_counter()
                rebuilt=local_map(s.public,f,selected,moved,hero)
                truth=response(s.public,rebuilt,realization(s.public,rebuilt,moved,new.reach))[0]
                rebuilds.append(perf_counter()-t)
                np.testing.assert_array_equal(new.caps,truth)
            yield dict(observation=obs,hero=hero,depth=depth,entry=len(new.caps),
                       reach_coordinates=len(new.reach),fixed_rows=len(m.fixed_infos),
                       coef_nnz=m.payoff.nnz,scoped_histories=len(f.nodes),
                       reuse_and_contract_seconds=median(hits),rebuild_and_contract_seconds=median(rebuilds))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    with gzip.open(args.output,'wt') as stream:
        for name in ('kuhn','leduc'):
            game=load_game(name)
            for depth in (1,2):
                for row in probe(game,depth):
                    stream.write(json.dumps(dict(game=name,**row),separators=(',',':'))+'\n')
