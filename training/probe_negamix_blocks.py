"""Measure incremental map assembly with identical fixed topology. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from generic_leduc_games import load_game
from generic_neural_tree import policy
from negamix_boundary import PublicForests,local_map,realization,response
from negamix_block_cache import ResponseBooks


def measure(job,repeats=3):
    samples=[]
    for _ in range(repeats):
        start=perf_counter()
        result=job()
        samples.append(perf_counter()-start)
    return result,median(samples)


def probe(game,depth,storage):
    p=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
    public=PublicForests(game)
    rng=np.random.default_rng(42+depth)
    start=public.forest(-1)
    warm=ResponseBooks(public,storage=storage)
    warm.acquire(start,public.prefix(start,depth),depth,p,0)
    for obs in [-1,*range(len(game.observations))]:
        forest=public.forest(obs)
        layout=public.prefix(forest,depth)
        for hero in (0,1):
            fresh=lambda x:local_map(public,forest,layout[3],x,hero)
            initial,base_seconds=measure(lambda:fresh(p))
            if not len(initial.fixed_infos):
                continue

            def cold():
                book=ResponseBooks(public,storage=storage)
                m,_,_=book.acquire(forest,layout,depth,p,hero)
                return book,m

            (book,m),cold_seconds=measure(cold)
            np.testing.assert_allclose((m.payoff-initial.payoff).data,0.,atol=2e-15,rtol=0.)
            for changes in (1,3):
                new=p.copy()
                for i in rng.choice(initial.fixed_infos,size=min(changes,len(initial.fixed_infos)),
                                    replace=False):
                    n=game.counts[i]
                    new[i,:n]=rng.dirichlet(np.ones(n))
                trials=[]
                for _ in range(3):
                    book.acquire(forest,layout,depth,p,hero)
                    t=perf_counter()
                    found,hit,invalid=book.acquire(forest,layout,depth,new,hero)
                    trials.append(perf_counter()-t)
                    assert invalid and not hit
                stats=dict(next(iter(book.cached.values()))[1].last)
                same,rebuild=measure(lambda:fresh(new))
                error=(found.payoff-same.payoff).data
                np.testing.assert_allclose(error,0.,atol=2e-15,rtol=0.)
                entry=public.ancestor_reach(new,found.hero_keys)
                x=realization(public,found,new,entry)
                np.testing.assert_allclose(response(public,found,x)[0],response(public,same,x)[0],
                                           atol=2e-15,rtol=0.)

                def reweight():
                    warmed,hit,invalid=book.acquire(forest,layout,depth,new,hero)
                    assert hit and not invalid and warmed is found
                    return response(public,warmed,realization(public,warmed,new,entry*.625))[0]

                _,reweight_seconds=measure(reweight)
                yield dict(observation=obs,hero=hero,depth=depth,storage=storage,
                           changes=min(changes,len(m.fixed_infos)),baseline_cold_seconds=base_seconds,
                           blocked_cold_seconds=cold_seconds,direct_rebuild_seconds=rebuild,
                           blocked_update_seconds=median(trials),reweight_seconds=reweight_seconds,
                           coefficient_max_error=float(np.max(np.abs(error),initial=0.)),
                           full_history_visits=len(forest.nodes),
                           original_matrix_bytes=(same.payoff.data.nbytes+same.payoff.indices.nbytes
                                                  +same.payoff.indptr.nbytes),
                           cache_array_bytes=book.nbytes,**stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    with gzip.open(a.output,'wt') as stream:
        for name in ('kuhn','leduc'):
            game=load_game(name)
            for storage in ('csr','compact'):
                for depth in (1,2):
                    for row in probe(game,depth,storage):
                        stream.write(json.dumps(dict(game=name,**row),separators=(',',':'))+'\n')
