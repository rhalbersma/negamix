"""Independent neural exploiter training and two-budget adversarial replay. BSL-1.0."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from belief_bootstrap_train import load, model, save
from generic_neural_tree import best_responses, evaluate, forward
from nnue_recovery_ivey import deployed, response_policy, train, value
from run_residual_repair import cases


BUDGETS = (0,1,2,4,8,16,32)


def fit(game,p,seed,tag,output,budget):
    filepath=output/(tag+'.pt.gz')
    if not filepath.exists():
        tmp=output/(tag+'.working.pt.gz')
        for seat in (int(tag.rsplit('-',1)[1]),):
            stats=train(game,p,seat,seed,budget,tmp)
        snapshot=load(tmp)
        net=model(game,snapshot['cfg'],False)
        net.load_state_dict(snapshot['net'])
        save(filepath,net,None,snapshot['cfg'],stats)
        tmp.unlink()
    old=load(filepath)
    net=model(game,old['cfg'],False)
    net.load_state_dict(old['net'])
    net.requires_grad_(False)
    return net,old['stats']


def response_curve(game,p,seat):
    own=game.game.seats==seat
    ids=np.flatnonzero(own)
    mask=game.legal[game.row_obs]
    running=p.copy()
    seconds=0.
    yield 0,running.copy(),seconds
    for t in range(1,BUDGETS[-1]+1):
        clock=perf_counter()
        reach=forward(running,game.tree)
        q,_=evaluate(running,reach,game.tree,seat)
        best=np.argmax(np.where(mask,q,-np.inf),axis=1)
        improvement=(q[np.arange(len(q)),best]-(running*q).sum(1))*reach[game.tree[6],seat]
        row=ids[np.argmax(improvement[ids])]
        if improvement[row]>2e-15:
            running[row]=0.
            running[row,best[row]]=1.
        seconds+=perf_counter()-clock
        if t in BUDGETS:
            yield t,running.copy(),seconds


def observe(game,original,challenger,seat,p):
    own=game.game.seats==seat
    joint=challenger.copy()
    joint[own]=p[own]
    ach=value(game,joint,seat)
    cert=float(best_responses(challenger,game.tree)[seat])
    base=value(game,challenger,seat)
    return dict(ivey_value=ach,nnue_value=-ach,exact_response=cert,
                gap=max(0.,cert-ach),gain_over_selfplay=ach-base)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--policies',type=Path)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    parser.add_argument('--steps',type=int,default=128)
    parser.add_argument('--locations',type=int,default=2)
    parser.add_argument('--selected',nargs='*')
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    g=Benchmark('leduc')
    for seed in args.seeds:
        with gzip.open(args.output/f'ivey-{seed}.jsonl.gz','wt') as stream:
            def write(data):
                stream.write(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
            original_models={}
            archive=np.load(args.policies/f'leduc-{seed}-policies.npz') if args.policies else None
            for _,original,p,labels,_,_ in cases(g,seed,args.checkpoints,args.locations):
                if labels['status'].startswith('unreachable'):
                    continue
                case=f'{labels["family"]}-{labels["location"]}'
                if args.selected and case not in args.selected:
                    continue
                defenses=[('none',0,p)]
                if archive is not None:
                    prefix=f'{case}/ivey-defense/'
                    keys=[k for k in archive.files if k.startswith(prefix)]
                    for key in keys:
                        method,n=key.removeprefix(prefix).split('/')
                        if int(n):
                            defenses.append((method,int(n),archive[key]))
                for seat in (0,1):
                    prefix=f'ivey-{seed}-{case}'
                    if seat not in original_models:
                        original_models[seat]=fit(g,original,13,f'ivey-{seed}-original-{seat}',args.output,args.steps)
                    i_star,old=original_models[seat]
                    i_damaged,info=fit(g,p,17,f'{prefix}-damaged-{seat}',args.output,args.steps)
                    write(dict(kind='training',case=case,seed=seed,seat=seat,original=old,damaged=info))
                    clock=perf_counter()
                    baseline=deployed(g,i_damaged,p,seat)
                    fixed_time=perf_counter()-clock
                    fixed=list(response_curve(g,baseline,seat))
                    for method,k,champion in defenses:
                        meta=dict(kind='adversarial',seed=seed,case=case,seat=seat,
                                  defense=method,nash_budget=k)
                        reference=deployed(g,i_star,champion,seat)
                        write(dict(**meta,offense='original-ivey',ivey_budget=0,
                                   **observe(g,p,champion,seat,reference)))
                        clock=perf_counter()
                        start=deployed(g,i_damaged,champion,seat)
                        adapted_time=perf_counter()-clock
                        exact=response_policy(champion,g.tree,seat)
                        oracle=observe(g,p,champion,seat,exact)
                        if oracle['gap']>2e-12:
                            raise RuntimeError('exact response policy fails independent check')
                        write(dict(**meta,offense='exact-ceiling',ivey_budget=0,**oracle))
                        for mode,timing,series in [('fixed-target',fixed_time,fixed),
                            ('adapted',adapted_time,response_curve(g,start,seat))]:
                            for budget,candidate,time in series:
                                data=observe(g,p,champion,seat,candidate)
                                if data['ivey_value'] > data['exact_response']+2e-12:
                                    raise RuntimeError('candidate exceeds independent exact response')
                                if method=='none' and budget and baseline is not None:
                                    # If the learned target is exact, the value
                                    # is invariant under further best-response search.
                                    gap=observe(g,p,p,seat,baseline)['gap']
                                    if gap<2e-12 and data['gap']>2e-12:
                                        raise RuntimeError('verified optimal fixed-target Ivey moved')
                                write(dict(**meta,offense=mode,ivey_budget=budget,**data,
                                           search_seconds=time+timing,search_tree_passes=2*budget))
                        if method=='blind-coordinate' and k==32 and case in ('local-0','natural-0','distributed-0'):
                            net,stats=fit(g,champion,19,f'{prefix}-adapted-{seat}',args.output,args.steps)
                            learned=deployed(g,net,champion,seat)
                            write(dict(**meta,offense='independent-retrained',ivey_budget=0,training=stats,
                                       **observe(g,p,champion,seat,learned)))
                print(seed,case,flush=True)
            if archive is not None:
                archive.close()


if __name__=='__main__':
    main()
