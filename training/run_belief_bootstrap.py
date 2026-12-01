"""Reproduce the search-free NNUE bootstrap ladder. BSL-1.0."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from belief_bootstrap_train import supervised, selfplay
from generic_neural_cfr import advance, initial
from generic_neural_tree import policy


def tabular(game,cfg,emit,steps):
    g=game.game
    r,a=initial(g,False,None,None,cfg['seed'],True)
    # JIT setup is charged separately from algorithmic traversal time.
    empty=np.empty((0,0))
    discounted=cfg['method']=='dcfr'
    start=perf_counter()
    advance(r,a,g.data,g.groups,empty,empty,False,0,1,discounted,
            1.5,.5,2 if discounted else 1,0,0,0.,0.)
    setup=perf_counter()-start
    elapsed=0.
    step=0
    for target in sorted(set(k for k in (0,1,2,4,8,16,32,64,128,256,512,1024,
                                         2048,4096,8192,16384,steps) if k<=steps)):
        before=perf_counter()
        r,a,*_=advance(r,a,g.data,g.groups,empty,empty,False,step,target,discounted,
                       1.5,.5,2 if discounted else 1,0,0,0.,0.)
        elapsed+=perf_counter()-before
        step=target
        e=game.exploit(policy(r,g.counts)); avg=game.exploit(policy(a,g.counts))
        emit(dict(**cfg,stage='tabular',iteration=step,optimizer_steps=0,
                  traversals=5*step,elapsed=elapsed,exploit=e,average_exploit=avg,
                  setup_seconds=setup))
        if min(e,avg)<=1e-6 and step>=16:
            break


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',required=True,choices=('supervised','selfplay','tabular'))
    parser.add_argument('--game',default='all',choices=(*GAMES_ORDER,'all'))
    parser.add_argument('--variants',default='ABCD')
    parser.add_argument('--width',type=int,default=64,choices=(32,64,128,256))
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    parser.add_argument('--methods',nargs='+',choices=('cfr+','dcfr','mmd'),default=['cfr+','dcfr','mmd'])
    parser.add_argument('--max-iterations',type=int,default=256)
    parser.add_argument('--inner',type=int,default=4)
    parser.add_argument('--adam',type=int,default=192)
    parser.add_argument('--lbfgs',type=int,default=128)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--static-context',action='store_true')
    parser.add_argument('--tied-regret',action='store_true')
    parser.add_argument('--init-bias',type=float,default=0.)
    parser.add_argument('--projection',choices=('adam','head-lstsq'),default='adam')
    parser.add_argument('--mmd-params',type=float,nargs=3)
    parser.add_argument('--weighted',action='store_true')
    parser.add_argument('--policy-only',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    arg=parser.parse_args()
    if arg.resume and arg.phase!='selfplay':
        parser.error('resume applies to an existing self-play checkpoint')
    if arg.phase=='tabular' and 'mmd' in arg.methods:
        parser.error('select CFR+ or DCFR for this tabular reference')
    if arg.tied_regret and (arg.phase!='selfplay' or 'mmd' in arg.methods
                            or arg.projection!='adam'):
        parser.error('tied regret requires gradient-projected self-play CFR+ or DCFR')
    if arg.inner<1 or arg.max_iterations<1:
        parser.error('training budgets must be positive')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in GAMES_ORDER if arg.game=='all' else (arg.game,):
        g=Benchmark(name)
        for seed in arg.seeds:
            for variant in (arg.variants if arg.phase!='tabular' else ('tabular',)):
                for method in (('lp',) if arg.phase=='supervised' else arg.methods):
                    cfg=dict(phase=arg.phase,game=name,variant=variant,width=arg.width,
                             method=method,seed=seed,auxiliary=not arg.policy_only,
                             weighted=arg.weighted,inner=arg.inner,
                             optimizer='adamw-fp64',feature_count=len(g.features.vocabulary))
                    if arg.tied_regret:
                        cfg['tied_regret']=True
                    if arg.static_context:
                        cfg['static_context']=True
                    if arg.init_bias:
                        cfg['init_bias']=arg.init_bias
                    if arg.projection!='adam':
                        cfg['projection']=arg.projection
                    if arg.mmd_params is not None:
                        cfg['mmd_params']=tuple(arg.mmd_params)
                    if arg.phase=='supervised':
                        cfg.update(adam_budget=arg.adam,lbfgs_budget=arg.lbfgs)
                    tag=f'{arg.phase}-{name}-{variant}-{arg.width}-{method}-{seed}'
                    tag+='-weighted' if arg.weighted else ''
                    tag+='-policy' if arg.policy_only else ''
                    tag+='-static' if arg.static_context else ''
                    tag+='-tied' if arg.tied_regret else ''
                    tag+='-biased' if arg.init_bias else ''
                    tag+='-lstsq' if arg.projection!='adam' else ''
                    tag+='-tuned' if arg.mmd_params else ''
                    arg.output.mkdir(parents=True,exist_ok=True)
                    path=arg.output/f'{tag}.pt.gz'
                    with (arg.output/f'{tag}.jsonl').open('a' if arg.resume else 'w') as stream:
                        def emit(record):
                            stream.write(json.dumps(record,allow_nan=False)+'\n')
                            stream.flush()
                        if arg.phase=='supervised':
                            supervised(g,cfg,emit,path,arg.adam,arg.lbfgs)
                        elif arg.phase=='selfplay':
                            selfplay(g,cfg,emit,path,arg.max_iterations,arg.inner,arg.resume)
                        else:
                            tabular(g,cfg,emit,arg.max_iterations)
                    print(tag,flush=True)


if __name__=='__main__':
    main()
