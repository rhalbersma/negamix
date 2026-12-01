"""Independent test-time refinement of archived training arms. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_net import rollout
from belief_bootstrap_train import load, model
from generic_neural_tree import policy
from nnue_search_learning import Work, strategic, certify
from run_residual_repair import Evaluator


EVAL_BUDGETS=(0,1,2,4,8,16,32,64,128,256,512,1024)


def emit(f,row):
    f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')


def search_curve(game,p,inference=0.,budgets=EVAL_BUDGETS):
    work=Work(inference=inference,public_forwards=len(game.levels))
    current=p
    r=.1*p
    a=np.zeros_like(p)
    mass=0.
    clock=0
    chosen=p.copy()
    for b in budgets:
        if b:
            current,r,a,mass,clock=strategic(current,r,a,mass,clock,b-clock,game.tree,work,True)
            start=perf_counter()
            avg=policy(a,game.game.counts)
            work.search+=perf_counter()-start
            chosen=certify(game,chosen,(avg,),work)
        else:
            avg=p
        yield b,avg,chosen.copy(),dict(seconds=work.seconds(),search_seconds=work.search,
            verification_seconds=work.guard,inference_seconds=work.inference,
            tree_passes=work.full_passes,critics=work.critics,br=work.calls_br,
            lp=0,public_forwards=work.public_forwards)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--tag',default='t2')
    parser.add_argument('--games',nargs='+',default=['leduc'])
    parser.add_argument('--regime',default='residual')
    parser.add_argument('--max-eval',type=int,default=1024)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    tiny=Benchmark('kuhn')
    p=np.full((len(tiny.row_obs),tiny.width),.5)
    list(search_curve(tiny,p,budgets=(0,1)))
    for name in args.games:
        game=Benchmark(name)
        referee=Evaluator(game)
        deployed={}
        files=(p for p in sorted(args.runs.glob(f'{args.regime}-{name}-*.pt.gz'))
               if p.name.endswith(f'-{args.tag}.pt.gz'))
        with gzip.open(args.output/f'eval-{args.regime}-{name}-{args.tag}.jsonl.gz','wt') as out:
            for path in files:
                state=load(path)
                cfg=state['cfg']
                net=model(game,cfg,True)
                net.load_state_dict(state['net'])
                tick=perf_counter()
                p=rollout(game,net,True)[0]
                elapsed=perf_counter()-tick
                base=dict(game=name,training=path.name,**cfg,train_generation=state['stats']['generation'],
                          train_seconds=Work(**state['stats']['work']).seconds())
                baseline=game.exploit(p)
                for b,raw,used,work in search_curve(game,p,elapsed,
                        tuple(k for k in EVAL_BUDGETS if k<=args.max_eval)):
                    score=referee.evaluate(used,True)
                    raw_e=referee.evaluate(raw,True)
                    emit(out,dict(**base,B_eval=b,initial=baseline,raw=raw_e,deployed=score,work=work,
                                  raw_deterioration=max(0.,raw_e['exploit']-baseline)))
                    deployed[f'{path.stem}/{b}']=used
                print(path.name,flush=True)
        np.savez_compressed(args.output/f'eval-{args.regime}-{name}-{args.tag}-policies.npz',**deployed)


if __name__=='__main__':
    main()
