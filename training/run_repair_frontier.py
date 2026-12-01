"""Measure intrinsic repairability independently of online discovery. BSL-1.0."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack
import torch

from belief_bootstrap_game import Benchmark, GAMES_ORDER
from cfr_optimizer import SCHEDULES, advance, state_from
from generic_neural_tree import best_responses, evaluate, forward, policy
from repair_frontier import RepairOracle, Result, MICRO
from run_residual_repair import frozen


GRID=(0,1,2,4,8,16,32,64,128)
DIMS=(1,2,4,8,16,32,64)
TRAIN_STEPS=(1,2,3,4,5,6,8,10,12,16,20,24,32,40,48,56,64,80,96,112,128,160,192,224,256)


def emit(f,row):
    f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')


def weight_deviations(oracle,target=5e-7):
    """Iterative L1 relaxation of realization deviation, for selection only."""
    o=oracle.o
    n=len(o.objective)
    nx=len(oracle.base)
    rr,cc,vv,labels=[],[],[],[]
    for i in oracle.own:
        parent=o.index[o.seat][tuple(oracle.game.tree[7][i])]
        for a in range(oracle.game.game.counts[i]):
            j=len(labels)
            labels.append(i)
            rr.extend((j,j))
            cc.extend((o.index[o.seat][i,a],parent))
            vv.extend((1.,-oracle.profile[i,a]))
    m=len(labels)
    labels=np.array(labels)
    z=coo_matrix((vv,(rr,cc)),shape=(m,n)).tocsr()
    ids=csr_matrix((np.ones(m),(np.arange(m),np.arange(m))),shape=(m,m))
    constraint=vstack([hstack((o.constraints,csr_matrix((o.constraints.shape[0],m)))),
                       csr_matrix(np.r_[o.objective,np.zeros(m)][None,:]),
                       hstack((z,-ids)),hstack((-z,-ids))],format='csr')
    rhs=np.r_[np.zeros(o.constraints.shape[0]),-oracle.eq+target,np.zeros(2*m)]
    eq=hstack((o.equations,csr_matrix((o.equations.shape[0],m))),format='csr')
    weights=np.ones(len(oracle.profile))
    score=None
    for _ in range(5):
        result=linprog(np.r_[np.zeros(n),weights[labels]],A_ub=constraint,b_ub=rhs,
                       A_eq=eq,b_eq=o.rhs[o.seat],bounds=[(0,1)]*nx+[(None,None)]*(n-nx)+[(0,None)]*m,
                       method='highs',options=o.options)
        if not result.success:
            raise RuntimeError(result.message)
        delta=np.abs(z@result.x[:n])
        score=np.bincount(labels,weights=delta,minlength=len(oracle.profile))
        weights=1./np.maximum(score,2e-8)
        weights/=weights.max()
    return score,5


def base_scores(o,reference):
    p=o.profile
    g=o.game
    t=perf_counter()
    reach=forward(p,g.tree)
    q,_=evaluate(p,reach,g.tree,o.seat)
    legal=g.legal[g.row_obs]
    centered=q-(p*q).sum(1,keepdims=True)
    pressure=(np.maximum(np.max(np.where(legal,q,-np.inf),axis=1)[:,None]-q,0.)*p*legal).sum(1)
    regret=np.max(np.abs(centered)*legal,axis=1)
    ownreach=reach[g.tree[6],g.game.seats]
    heuristic_time=perf_counter()-t
    t=perf_counter()
    restore=np.zeros(len(p))
    for i in o.own:
        trial=p.copy()
        trial[i]=reference[i]
        restore[i]=o.initial-o.loss(trial)
    restore_time=perf_counter()-t
    t=perf_counter()
    solo=np.zeros(len(p))
    for i in o.own:
        solo[i]=o.initial-o.fixed([i]).loss
    optimal_time=perf_counter()-t
    return dict(cfv_pressure=(pressure,heuristic_time,0),instant_regret=(regret,heuristic_time,0),
                reach_weighted=(pressure*ownreach,heuristic_time,0),
                restoration=(restore,restore_time,0),single_optimal=(solo,optimal_time,len(o.own))), ownreach


def ranked(o,score):
    return o.own[np.argsort(-score[o.own],kind='stable')]


def rows_frontier(o,reference,grid,benchmark,beam=True):
    rng=np.random.default_rng(411+o.seat)
    signals,reach=base_scores(o,reference)
    t=perf_counter()
    signals['reweighted_l1']=(lambda pair:(pair[0],perf_counter()-t,pair[1]))(weight_deviations(o))
    yield 'row_signals',None,dict(rows=o.own.tolist(),reach=reach[o.own].tolist(),
             signals={k:v[0][o.own].tolist() for k,v in signals.items()})
    for name,(score,seconds,calls) in signals.items():
        order=ranked(o,score)
        for k in grid:
            yield name,o.fixed(order[:k]),dict(k=k,selection_seconds=seconds,selection_lp=calls)
    for i in range(4):
        order=rng.permutation(o.own)
        for k in grid:
            yield 'random',o.fixed(order[:k]),dict(k=k,replicate=i,selection_seconds=0.,selection_lp=0)
    # Exact greedy addition through four rows, then a predefined candidate
    # union of the rankings. The four-row prefix is greedy, never global.
    prefix=[]
    t=perf_counter()
    calls=o.calls
    rankings=[ranked(o,s) for s,_,_ in signals.values()]
    shortlist=set(int(i) for x in rankings for i in x[:16])
    for k in range(1,min(32,len(o.own))+1):
        pool=set(map(int,o.own)) if k<=4 else shortlist
        pool=sorted(pool-set(prefix))
        if not pool:
            break
        best=min((o.fixed(prefix+[x]) for x in pool),key=lambda r:r.loss)
        prefix=list(best.rows)
        if k in grid:
            yield 'greedy_add',best,dict(k=k,selection_seconds=perf_counter()-t,selection_lp=o.calls-calls,
                exhaustive_next_row=k<=4)
    if not beam:
        return
    t=perf_counter()
    calls=o.calls
    obs=o.game.row_obs
    parents=o.game.tree[7][:,0]
    pair_groups=set()
    public=defaultdict(set)
    for i in o.own:
        public[obs[i]].add(int(i))
        if parents[i]>=0:
            pair_groups.add(tuple(sorted((int(i),int(parents[i])))))
    pairs=[]
    for group in public.values():
        for pair in combinations(sorted(group),2):
            pair_groups.add(pair)
    for pair in sorted(pair_groups):
        a,b=pair
        combined=o.fixed(pair)
        ga=o.initial-o.fixed([a]).loss
        gb=o.initial-o.fixed([b]).loss
        gain=o.initial-combined.loss
        same_obs=bool(obs[a]==obs[b])
        affected=np.any(abs(combined.behavior-o.profile)>1e-8,axis=1)
        old=best_reply_signature(o,o.profile)
        changed=best_reply_signature(o,combined.behavior)
        pairs.append((gain,pair))
        yield 'interaction',None,dict(a=a,b=b,public=same_obs,
            ancestor=bool(parents[a]==b or parents[b]==a),same_rank=bool(o.game.row_rank[a]==o.game.row_rank[b]),
            joint=gain,isolated=[ga,gb],interaction=gain-ga-gb,
            changed_rows=np.flatnonzero(affected).tolist(),
            best_reply_changes=int(np.count_nonzero(old!=changed)))
    blocks={tuple(sorted(group)) for group in public.values()}
    for root in public:
        descendants={root}
        for j in np.argsort(o.game.depth):
            if o.game.parent[j,0] in descendants:
                descendants.add(int(j))
        block=tuple(map(int,o.own[np.isin(obs[o.own],list(descendants))]))
        if len(block)<=32 and block:
            blocks.add(block)
    for block in sorted(blocks):
        v=o.fixed(block)
        yield 'public_block',v,dict(k=len(block),selection_seconds=perf_counter()-t,selection_lp=o.calls-calls)
    blocks|={pair for _,pair in sorted(pairs,reverse=True)[:12]}
    candidates=set()
    for block in blocks:
        if len(block)<=32:
            candidates.add(block)
    top=sorted(candidates,key=lambda x:o.fixed(x).loss)[:18]
    beam_state=[()]
    for k in [x for x in grid if 0<x<=32]:
        offered=set(beam_state)
        for current in beam_state:
            for block in top:
                rows=tuple(sorted(set(current).union(block)))
                if len(rows)<=k:
                    offered.add(rows)
            for x in sorted(shortlist)[:24]:
                if len(current)<k:
                    offered.add(tuple(sorted(set(current).union([x]))))
        beam_state=sorted(offered,key=lambda x:o.fixed(x).loss)[:4]
        yield 'block_beam',o.fixed(beam_state[0]),dict(k=k,selection_seconds=perf_counter()-t,
                                                    selection_lp=o.calls-calls)


def best_reply_signature(o,p):
    from nnue_recovery_ivey import response_policy
    result=response_policy(p,o.game.tree,1-o.seat)
    return np.argmax(result[o.game.game.seats!=o.seat],axis=1)


def trajectory(o,origin,method):
    state=state_from(origin)
    previous=0
    directions=[]
    x=o.plan(origin)
    for k in TRAIN_STEPS:
        advance(state,o.game.tree,SCHEDULES[method],previous,k)
        previous=k
        for p in (state[0],policy(state[2],o.game.game.counts)):
            directions.append(o.plan(p)-x)
    return np.asarray(directions)


def subspaces(o,external):
    g=o.game
    g_idx=o.o.index[o.seat]
    portfolio={}
    rng=np.random.default_rng(291+o.seat)
    for name,groups in (
        ('types',[o.own[g.row_rank[o.own]==r] for r in np.unique(g.row_rank[o.own])]),
        ('observations',[o.own[g.row_obs[o.own]==r] for r in np.unique(g.row_obs[o.own])]),
        ('public_subtrees',[]),
    ):
        vectors=[]
        if name=='public_subtrees':
            for root in np.unique(g.row_obs[o.own]):
                desc={root}
                for j in np.argsort(g.depth):
                    if g.parent[j,0] in desc:
                        desc.add(int(j))
                groups.append(o.own[np.isin(g.row_obs[o.own],list(desc))])
        for rows in groups:
            p=o.profile.copy()
            p[rows]=(g.legal[g.row_obs[rows]]/g.game.counts[rows,None])
            vectors.append(o.plan(p)-o.base)
        portfolio[name]=np.asarray(vectors)
    for method in ('cfr+','pdcfr+'):
        portfolio['local_'+method]=trajectory(o,o.profile,method)
        portfolio['cross_seed_'+method]=trajectory(o,external,method)
    mask=g.legal[g.row_obs]
    portfolio['random_affine']=np.asarray([o.plan(policy(rng.random(o.profile.shape)*mask,
                                    g.game.counts))-o.base for _ in range(64)])
    for name,a in portfolio.items():
        _,singular,vt=np.linalg.svd(a,full_matrices=False)
        rank=int(np.count_nonzero(singular>1e-9))
        # Orthogonal numerical basis. Larger suffix contains smaller one.
        for d in sorted({min(x,rank) for x in DIMS if rank}):
            try:
                result=o.affine(vt[:d])
            except RuntimeError as err:
                yield name,None,dict(dimension=d,rank=rank,error=str(err))
                continue
            yield name,result,dict(dimension=d,rank=rank,basis_steps=256 if
                                   ('cfr+' in name) else 0)


def emit_result(out,oracle,meta,method,result,extra):
    if result is None:
        emit(out,dict(**meta,method=method,**extra))
        return
    quality=oracle.metrics(result)
    emit(out,dict(**meta,method=method,**extra,**quality))


def run(game,profile,reference,external,case,seed,path,outpath,args):
    meta=dict(game=game.name,case=case,seed=seed,
              anchor=path.name if path else 'PR#51 overlay',
              anchor_sha256=sha256(path.read_bytes()).hexdigest() if path else None)
    all_p={}
    with gzip.open(outpath/f'{case}-{seed}.jsonl.gz','wt') as out:
        for seat in (0,1):
            o=RepairOracle(game,profile,seat)
            grid=sorted({*filter(lambda k:k<=len(o.own),GRID),len(o.own)})
            info=dict(**meta,seat=seat,initial=o.initial,eligible=len(o.own))
            emit_result(out,o,info,'anchor',o.fixed([]),dict(k=0))
            emit_result(out,o,info,'unrestricted',o.fixed(o.own),dict(k=len(o.own)))
            for method,result,extra in rows_frontier(o,reference,grid,game,
                                                        beam=case=='natural'):
                emit_result(out,o,info,method,result,extra)
                if result is not None and method in ('block_beam','greedy_add','reweighted_l1',
                         'cfv_pressure','restoration','single_optimal','random'):
                    all_p[f'{seat}/{method}/{extra["k"]}/{extra.get("replicate",0)}']=result.behavior
            if (case=='natural' or game.name!='leduc') and not args.skip_mip:
                for k in grid[1:-1]:
                    # k=1 already has a global exact exhaustive reference.
                    if k==1:
                        truth=min((o.fixed([i]) for i in o.own),key=lambda x:x.loss)
                        emit_result(out,o,info,'exact_single',truth,dict(k=1,lower=truth.loss))
                        continue
                    truth,bound=o.mixed_integer(k,args.mip_seconds)
                    emit_result(out,o,info,'mip',truth,dict(k=k,solver=bound))
                    if truth is not None:
                        all_p[f'{seat}/mip/{k}/0']=truth.behavior
                for target in (o.initial*.5,o.initial*.1,o.initial*.01,1e-5,1e-6):
                    truth,bound=o.mixed_integer(len(o.own),args.mip_seconds,target=target)
                    emit_result(out,o,info,'min_edits',truth,dict(target=target,solver=bound))
                    if truth is not None:
                        all_p[f'{seat}/min_edits/{target}/0']=truth.behavior
            if case=='natural':
                for method,result,extra in subspaces(o,external):
                    emit_result(out,o,info,method,result,extra)
                    if result is not None:
                        all_p[f'{seat}/{method}/d{extra["dimension"]}/0']=result.behavior
            print(case,seed,seat,round(o.initial*MICRO,4),o.calls,flush=True)
    all_p['anchor']=profile
    np.savez_compressed(outpath/f'{case}-{seed}-profiles.npz',**all_p)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--overlays',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--game',choices=GAMES_ORDER,default='leduc')
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42])
    parser.add_argument('--mip-seconds',type=float,default=3.)
    parser.add_argument('--extras',action='store_true')
    parser.add_argument('--skip-mip',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    game=Benchmark(args.game)
    patterns=dict(natural='-gate-0.001',weaker='-gate-0.01',stronger='-gate-0.0001')
    def file(seed,suffix):
        return args.checkpoints/f'factor-{args.game}-cfr+-{seed}{suffix}.pt.gz'
    for seed in args.seeds:
        _,reference,_=frozen(game,file(seed,''))
        _,external,_=frozen(game,file(42 if seed==0 else 0,'-gate-0.001'))
        for label,suffix in patterns.items():
            path=file(seed,suffix)
            if path.exists() and (args.extras or label=='natural'):
                _,p,_=frozen(game,path)
                run(game,p,reference,external,label,seed,path,args.output,args)
        if args.overlays:
            with np.load(args.overlays/f'leduc-{seed}-policies.npz') as data:
                for case in ('local-0','distributed-0','descendant-0','coupled-0'):
                    if f'{case}/damaged' in data:
                        run(game,data[f'{case}/damaged'],reference,external,case,seed,
                            None,args.output,args)


if __name__=='__main__':
    main()
