"""Frozen checkouts, selective residual repair and independent metrics. BSL-1.0."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import torch

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from belief_bootstrap_net import rollout
from belief_bootstrap_train import forecast, load, model
from generic_neural_tree import best_responses, forward
from nnue_recovery_ivey import response_policy
from pinned_root_oracle import PinnedOracle
from residual_fixtures import FAMILIES, make_damage
from residual_repair import BUDGETS, greedy, restricted, uniform, witness


class Evaluator:
    def __init__(self,game):
        g=game.game
        self.game=game
        self.oracles=[PinnedOracle(g,seat=s,observation=int(g.groups[np.flatnonzero(g.seats==s)[0],0]))
                      for s in (0,1)]
        self.cache={}

    def evaluate(self,p,pins=False):
        key=p.tobytes()
        if key in self.cache and (not pins or 'seats' in self.cache[key]):
            return self.cache[key]
        br=best_responses(p,self.game.tree)
        eq=self.oracles[0].equilibrium.value
        result=dict(exploit=max(0.,float(br.sum()/2)), br=br.tolist(),
                    complete=[max(0.,eq+br[1]),max(0.,-eq+br[0])])
        if pins:
            parts=[]
            for s,o in enumerate(self.oracles):
                low=-br[1-s]
                security=o.solve(p)
                parts.append(dict(pinned=max(0.,o.equilibrium.value-security.value),
                                  continuation=max(0.,security.value-low),
                                  game_uncertainty=max(0.,br[s]-o.equilibrium.value),
                                  witness_width=max(0.,br[s]-low),lp_residual=security.residual))
            result['seats']=parts
        self.cache[key]=result
        return result


def frozen(game,path):
    snapshot=load(path)
    net=model(game,snapshot['cfg'],True)
    net.load_state_dict(snapshot['net'])
    net.requires_grad_(False)
    tick=perf_counter()
    p=rollout(game,net,True)[0]
    return net,p,perf_counter()-tick


def offline_attribution(game,p,restore,seat):
    actual=best_responses(p,game.tree)
    rows=range(len(p))
    deltas=[]
    for i in rows:
        trial=p.copy()
        trial[i]=restore[i]
        deltas.append(float((actual-best_responses(trial,game.tree)).sum()/2))
    responder=response_policy(p,game.tree,1-seat)
    base=response_policy(restore,game.tree,1-seat)
    return dict(row_restore_deltas=deltas, own_reach=forward(p,game.tree)[game.tree[6],game.game.seats].tolist(),
                private_rank=game.row_rank.tolist(), public_depth=game.depth[game.row_obs].tolist(),
                switched_br_rows=int(np.count_nonzero(np.any(np.abs(responder-base)>1e-12,axis=1))))


def learned_critic(game,net,p):
    reach=game.inputs(p)
    tick=perf_counter()
    out=forecast(game,net,game.feature_ranges(reach),None)
    q=out.cfv.detach().numpy()[game.row_obs,game.game.seats,game.row_rank,1:]*game.scale
    log=out.log_belief.detach().numpy()
    return q,log,perf_counter()-tick


def write(stream,row):
    stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')


def cases(game,seed,folder,locations):
    prefix=f'factor-{game.name}-cfr+-{seed}'
    final=folder/f'{prefix}.pt.gz'
    n,base,seconds=frozen(game,final)
    for family in FAMILIES if game.name=='leduc' else ('local','distributed'):
        for loc in range(locations if game.name=='leduc' else 1):
            seat=(loc+seed//42)%2
            d=make_damage(game,base,family,seed,seat,loc)
            yield n,base,d.policy,d.labels,final,seconds
    natural=folder/f'{prefix}-gate-0.001.pt.gz'
    if natural.exists():
        n,p,seconds=frozen(game,natural)
        yield n,base,p,dict(family='natural',location=0,seat=0,status='natural'),natural,seconds


def run(game,seed,args):
    evaluator=Evaluator(game)
    all_arrays={}
    with gzip.open(args.output/f'{game.name}-{seed}.jsonl.gz','wt') as stream:
        for net,original,p,labels,path,inference in cases(game,seed,args.checkpoints,args.locations):
            label=f'{labels["family"]}-{labels["location"]}'
            base=dict(game=game.name,seed=seed,case=label,family=labels['family'],
                      checkpoint=path.name,checkpoint_sha256=sha256(path.read_bytes()).hexdigest())
            all_arrays[f'{label}/original']=original
            all_arrays[f'{label}/damaged']=p
            start=evaluator.evaluate(p,True)
            attribution=offline_attribution(game,p,original,labels['seat'])
            write(stream,dict(**base,kind='fixture',labels=labels,quality=start,**attribution))
            if labels['status'].startswith('unreachable'):
                continue
            q,bel,extra_inference=learned_critic(game,net,p)
            all_arrays[f'{label}/learned_cfv']=q
            all_arrays[f'{label}/learned_log_belief']=bel
            sampled={}
            def record(method,items,net_time=0.,aux_calls=0):
                for effort,raw,deploy,work,trace in items:
                    point=effort in (0,1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192,16384,32768)
                    quality=evaluator.evaluate(deploy,point)
                    raw_eval=evaluator.evaluate(raw,False)
                    if method in ('uniform-pdcfr+','blind-coordinate','blind-lp') and point:
                        all_arrays[f'{label}/{method}/{effort}/deployed']=deploy
                        all_arrays[f'{label}/{method}/{effort}/candidate']=raw
                    if point:
                        sampled[method,effort]=deploy
                    width=sum(quality['br'])
                    write(stream,dict(**base,kind='search',method=method,budget=effort,plot=point,
                          deployed=quality,raw=raw_eval,trace=trace,certificate_width=width,
                          work=dict(work,seconds=work['seconds']+inference+net_time,
                                    network_seconds=inference+net_time,
                                    network_calls=len(game.levels)+aux_calls,
                                    public_network_rows=len(game.seat)*(1+aux_calls),
                                    peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
            for method in ('cfr+','pdcfr+'):
                record(f'uniform-{method}',uniform(game,p,method))
            if args.full or labels['family']=='natural':
                record('prior-16-pdcfr+',uniform(game,p,'pdcfr+',prior=16))
            record('blind-coordinate',greedy(game,p,'row',seed=seed))
            record('root-only',greedy(game,p,'root',seed=seed))
            record('public-allocator',greedy(game,p,'recursive',seed=seed))
            record('continuation',greedy(game,p,'observation',seed=seed))
            record('learned-cfv',greedy(game,p,'row',critic=q,seed=seed),extra_inference,1)
            record('anchored-tolerance',greedy(game,p,'row',tolerance=1e-6,seed=seed))
            record('blind-lp',restricted(game,p,'rank'))
            if labels['status']=='calibrated':
                record('location-oracle',restricted(game,p,'rank',selected=labels['selected']))
            if len(evaluator.oracles[0].rows) and args.full:
                record('witness-bundle',witness(game,p))
            for (method,k),deployed in sampled.items():
                if method in ('blind-coordinate','blind-lp','uniform-pdcfr+') and k in (0,1,4,16,32,128,1024,8192):
                    all_arrays[f'{label}/ivey-defense/{method}/{k}']=deployed
            print(game.name,seed,label,start['exploit'],flush=True)
    np.savez_compressed(args.output/f'{game.name}-{seed}-policies.npz',**all_arrays)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--games',nargs='+',choices=GAMES_ORDER,default=['leduc'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    parser.add_argument('--locations',type=int,default=2)
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    tiny=Benchmark('kuhn')
    p=np.asarray(np.ones((len(tiny.row_obs),tiny.width))/tiny.width)
    list(uniform(tiny,p,'pdcfr+',budgets=(1,)))
    list(greedy(tiny,p,'row'))
    for name in args.games:
        game=Benchmark(name)
        for seed in args.seeds:
            run(game,seed,args)


if __name__=='__main__':
    main()
