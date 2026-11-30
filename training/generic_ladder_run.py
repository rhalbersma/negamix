"""Convergence and perturbation experiments. SPDX-License-Identifier: BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np

from generic_leduc_games import GAMES_ORDER, load_game
from generic_neural_cfr import Schedule, advance, export_limits, features, initial, metric

GUARD = 2e-13
WINDOW = 100
CADENCE = dict(pennies=1000, rps=1000, perturbed=1000, kuhn=200, leduc=100)
LIMIT = dict(pennies=12_000_000, rps=12_000_000, perturbed=12_000_000,
             kuhn=1_000_000, leduc=200_000)
SEEDS = (0,42,43)


def options(schedule):
    return schedule.discounted, schedule.alpha, schedule.beta, schedule.averaging_exponent


def trial(game, name, algo, neural, seed, budget, directory, mode=0, sigma=0., resume=None):
    begun = perf_counter()
    if neural:
        w,b,design,inverse,condition = features(game.observations,seed)
    else:
        w,b,design,inverse,condition = (np.zeros((1,1)), np.zeros(1),
                                        np.zeros((1,1)), np.zeros((1,1)), None)
    memory, average = initial(game,neural,design,inverse,seed,name in GAMES_ORDER[:3])
    schedule = Schedule(algo=='dcfr', averaging_exponent=2 if algo=='dcfr' else 1)
    records, start, streak, first = [],0,0,None
    max_error, ss, count = 0.,0.,0
    train, check = 0.,0.
    if resume is not None:
        with np.load(resume,allow_pickle=False) as cp:
            assert (str(cp['game']),int(cp['seed']),str(cp['optimizer']),bool(cp['neural']),
                    int(cp['mode']),float(cp['sigma'])) == (name,seed,algo,neural,mode,sigma)
            config_matches = np.array_equal(cp['w'],w) and np.array_equal(cp['b'],b)
            if not config_matches:
                raise ValueError('feature weights mismatch')
            memory,average,start = cp['regret'],cp['average'],int(cp['step'])
            streak,first = int(cp['streak']),int(cp['first'])
            first = None if first<0 else first
            max_error,ss,count = float(cp['max_error']),float(cp['ss']),int(cp['count'])
            train,check = float(cp['train_seconds']),float(cp['evaluation_seconds'])
            records = json.loads(str(cp['records']))
            if not start < budget or streak >= WINDOW:
                raise ValueError('resume requires a later budget and an unfinished run')
    setup = perf_counter()-begun
    tag = f'{name}-{algo}-{"neural" if neural else "tabular"}-s{seed}'
    if mode:
        tag += f'-noise{mode}'
    def snapshot():
        checkpoint = dict(game=name,optimizer=algo,neural=neural,seed=seed,step=start,regret=memory,
                          average=average,w=w,b=b,mode=mode,sigma=sigma,streak=streak,
                          first=-1 if first is None else first,max_error=max_error,ss=ss,count=count,
                          records=json.dumps(records,separators=(',',':')),train_seconds=train,
                          evaluation_seconds=check)
        if neural:
            checkpoint['readout_cutoff'] = export_limits(game, design, memory, average, guard=GUARD)
        draft = directory/f'{tag}.next.npz'
        np.savez_compressed(draft,**checkpoint)
        draft.replace(directory/f'{tag}.npz')

    while True:
        t = perf_counter()
        if not records or records[-1]['step'] != start:
            cur = metric(game,memory,design,neural,GUARD)
            avg = metric(game,average,design,neural,GUARD)
            if start % CADENCE[name] == 0:
                streak = streak+1 if avg<1. and start>0 else 0
                if streak and first is None:
                    first = start
            check += perf_counter()-t
            records.append(dict(step=start,current_micro=cur,average_micro=avg,streak=streak,
                                critic_seat_traversals=2*start,br_seat_traversals=4*(len(records)+1),
                                projections=3*start if neural else 0,
                                max_projection_error=max_error,rms_projection_error=(ss/max(1,count))**.5,
                                train_seconds=train,evaluation_seconds=check))
        if start and start % (100*CADENCE[name]) == 0:
            snapshot()
        if start==budget or streak>=WINDOW:
            break
        end = min((start//CADENCE[name]+1)*CADENCE[name],budget)
        t = perf_counter()
        memory, average, peak, error, entries = advance(
            memory,average,game.data,game.groups,design,inverse,neural,start,end,
            *options(schedule),seed,mode,sigma,GUARD)
        train += perf_counter()-t
        max_error,ss,count = max(max_error,peak),ss+error,count+entries
        start = end
    snapshot()
    result = dict(tag=tag, game=name, optimizer=algo, seed=seed, neural=neural,
                  gamma=schedule.averaging_exponent,alpha=schedule.alpha if schedule.discounted else None,
                  beta=schedule.beta if schedule.discounted else None,
                  payoff_native_per_unit=game.payoff_units, info_sets=len(game.counts),
                  explicit_histories=len(game.data[1]),
                  feature_width=w.shape[1] if neural else None,
                  feature_rank=len(design) if neural else None, feature_condition=condition,
                  persistent_trainable_scalars=2*memory.size,
                  fixed_neural_scalars=w.size+b.size if neural else 0,
                  cadence=CADENCE[name],budget=budget,first=first,passed=start if streak>=WINDOW else None,
                  censored=streak<WINDOW,mode=mode,sigma=sigma,setup_seconds=setup,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  records=records)
    with gzip.open(directory/f'{tag}.json.gz','wt') as stream:
        json.dump(result,stream,separators=(',',':'),allow_nan=False)
    print(tag,start,cur,avg,streak,train,flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game',choices=GAMES_ORDER,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    parser.add_argument('--optimizer',choices=('cfr+','dcfr'),nargs='+',default=('cfr+','dcfr'))
    parser.add_argument('--arm',choices=('tabular','neural'),nargs='+',default=('tabular','neural'))
    parser.add_argument('--noise',type=int,choices=range(8),default=0)
    parser.add_argument('--sigma',type=float,default=0.)
    parser.add_argument('--resume',type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    if args.resume and len(args.seeds)*len(args.optimizer)*len(args.arm)!=1:
        parser.error('resume one run')
    if args.noise and args.arm != ['neural']:
        parser.error('approximation stress is only used on explicitly selected neural runs')
    game = load_game(args.game)
    for seed in args.seeds:
        for algo in args.optimizer:
            for arm in args.arm:
                trial(game,args.game,algo,arm=='neural',seed,args.limit or LIMIT[args.game],
                      args.output,args.noise,args.sigma,args.resume)


if __name__ == '__main__':
    main()
