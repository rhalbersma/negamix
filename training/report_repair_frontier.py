"""Publish feasible envelopes and numerical lower bounds separately. BSL-1.0."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from belief_bootstrap_game import Benchmark
from generic_neural_tree import best_responses, forward
from repair_frontier import RepairOracle, MICRO


MARKS=(0,1,2,4,8,16,32,64,128,256)
TOLERANCE=5e-8


def gather(root):
    for sub in ('raw','mip','bounds'):
        for p in sorted((root/sub).glob('*.jsonl.gz')):
            with gzip.open(p,'rt') as f:
                for line in f:
                    yield json.loads(line)


def csv_write(file,sequence):
    rows=list(sequence)
    if not rows:
        return
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def ensure_frontier(rows):
    anchor=next(r for r in rows if r.get('method')=='anchor')
    n=anchor['eligible']
    start=anchor['initial']
    upper=np.full(n+1,start)
    lower=np.zeros(n+1)
    lower[0]=start
    best=[anchor]*(n+1)
    supports=[]
    for r in rows:
        if 'loss' in r and 'dimension' not in r and 'rows' in r:
            k=len(r['rows'])
            p=r['loss']
            for budget in range(k,n+1):
                if p<upper[budget]:
                    upper[budget]=p
                    best[budget]=r
        if r.get('method')=='exact_single':
            lower[1]=max(lower[1],r['lower']-TOLERANCE)
        if r.get('method')=='mip' and r['solver']['status'] in (0,1):
            bound=r['solver']['bound']
            if bound is not None:
                lower[r['k']]=max(lower[r['k']],bound/MICRO-TOLERANCE)
        if r.get('method')=='min_edits' and r['solver']['status'] in (0,1):
            bound=r['solver']['bound']
            if bound is not None:
                edits=int(np.ceil(bound-1e-6))
                supports.append((edits,r['target']))
        if 'groups' in r:
            supports.append((r['lower_edits'],r['target']))
            if r['groups']:
                k=r['lower_edits']-1
                lower[k]=max(lower[k],min(g['loss_lower'] for g in r['groups'])-TOLERANCE)
    for edits,target in supports:
        if edits>0:
            lower[edits-1]=max(lower[edits-1],target)
    lower=np.maximum.accumulate(lower[::-1])[::-1]
    if np.any(lower>upper+1e-8):
        raise RuntimeError('lower bound exceeds an independently verified feasible point')
    return lower,upper,best,supports


def subtree_count(game,rows):
    observations=set(game.row_obs[rows])
    count=0
    for o in observations:
        parent=game.parent[o,0]
        while parent>=0 and parent not in observations:
            parent=game.parent[parent,0]
        count+=parent<0
    return count


def components(game,profile,anchor,oracles):
    b=best_responses(profile,game.tree)
    result=[]
    dif=.5*np.abs(profile-anchor).sum(1)
    ix=np.flatnonzero(dif>1e-8)
    for s,o in enumerate(oracles):
        alt=o.solve(profile)
        result.append((max(0.,o.equilibrium.value-alt.value),max(0.,alt.value+b[1-s])))
    mass=forward(anchor,game.tree)[game.tree[6],game.game.seats]
    return dict(pinned0=result[0][0],pinned1=result[1][0],cont0=result[0][1],cont1=result[1][1],
                changed=len(ix),subtrees=int(subtree_count(game,ix)),
                private_types=len(np.unique(game.row_rank[ix])),row_tv=float(dif.sum()),
                max_tv=float(dif.max()),reach_weighted_row_tv=float(mass@dif))


def profile_certificate(l0,l1,K):
    u0,u1=len(l0)-1,len(l1)-1
    return min((l0[k]+l1[K-k])/2 for k in range(max(0,K-u1),min(u0,K)+1))


def thresholds(meta,lower,upper,extra=()):
    for name,target in (('50%',upper[0]*.5),('90%',upper[0]*.1),('99%',upper[0]*.01),
                        ('10 µBB',1e-5),('1 µBB',1e-6)):
        known=np.flatnonzero(upper<=target+1e-13)
        proven=np.flatnonzero(lower>target+1e-12)
        explicit=max([k for k,t in extra if t>=target-1e-14],default=0)
        yield dict(**meta,target=target,threshold=name,
                   lower_edits=max(explicit,int(proven[-1]+1) if len(proven) else 0),
                   feasible_edits=int(known[0]) if len(known) else None)


def generate(root,out):
    groups=defaultdict(list)
    for r in gather(root):
        groups[r['game'],r['case'],r['seed'],r['seat']].append(r)
    outcurves=[]
    blocks=[]
    profiles=[]
    sizes=[]
    dimension=[]
    interactions=[]
    stored={}
    for game,case,seed,seat in sorted(groups):
        info=dict(game=game,case=case,seed=seed,seat=seat)
        rows=groups[game,case,seed,seat]
        lower,upper,best,supports=ensure_frontier(rows)
        stored[game,case,seed,seat]=(lower,upper,best)
        sizes.extend(thresholds(info,lower,upper,supports))
        for k,r in enumerate(best):
            if k in MARKS or k==len(best)-1:
                outcurves.append(dict(**info,k=k,lower=lower[k],upper=upper[k],
                    method=r['method'],rows=len(r['rows']),changed=r['changed'],
                    observations=r['observations'],private_types=r['types'],row_tv=r['total_row_tv'],
                    max_tv=r['max_row_tv'],realization_l1=r['realization_l1'],
                    removed_fraction=1-upper[k]/upper[0] if upper[0]>0 else 0.))
        for r in rows:
            if 'dimension' in r and 'loss' in r:
                dimension.append(dict(**info,method=r['method'],dimension=r['dimension'],loss=r['loss'],
                                      changed=r['changed'],row_tv=r['total_row_tv'],basis_steps=r['basis_steps']))
            if 'interaction' in r:
                interactions.append(dict(**info,a=r['a'],b=r['b'],ancestor=r['ancestor'],
                                         public=r['public'],same_rank=r['same_rank'],
                                         gain_a=r['isolated'][0],gain_b=r['isolated'][1],
                                         joint=r['joint'],interaction=r['interaction'],
                                         best_reply_changes=r['best_reply_changes']))
            if r.get('method') in ('public_block','block_beam') and 'loss' in r:
                blocks.append(dict(**info,method=r['method'],k=r['k'],loss=r['loss'],
                                   selection_seconds=r['selection_seconds'],selection_lp=r['selection_lp']))
    for name,case,seed in sorted({i[:3] for i in stored}):
        g=Benchmark(name)
        lr,ur,x=stored[name,case,seed,0]
        ls,us,y=stored[name,case,seed,1]
        budgets=len(ur)+len(us)-1
        anchfile=root/'raw'/f'{case}-{seed}-profiles.npz'
        with np.load(anchfile) as archive:
            anchor=archive['anchor']
        seat_oracles=[RepairOracle(g,anchor,s) for s in (0,1)]
        pin=[x.o for x in seat_oracles]
        pinned_rows=[o.rows.copy() for o in pin]
        lows=np.array([profile_certificate(lr,ls,k) for k in range(budgets)])
        highs=np.array([profile_certificate(ur,us,k) for k in range(budgets)])
        info=dict(game=name,case=case,seed=seed,seat='profile')
        sizes.extend(thresholds(info,lows,highs))
        for k in [i for i in MARKS if i<budgets]+[budgets-1]:
            end0,end1=len(ur)-1,len(us)-1
            q=min(range(max(0,k-end1),min(end0,k)+1),key=lambda j:ur[j]+us[k-j])
            r=g.game.seats==1
            t=perf_counter()
            verify_before=sum(o.verify_seconds for o in seat_oracles)
            n_before=sum(o.calls for o in seat_oracles)
            first=seat_oracles[0].fixed(x[q]['rows']).behavior
            second=seat_oracles[1].fixed(y[k-q]['rows']).behavior
            verify=sum(o.verify_seconds for o in seat_oracles)-verify_before
            reconstruction=perf_counter()-t-verify
            replay_lp=sum(o.calls for o in seat_oracles)-n_before
            t=perf_counter()
            p=first.copy()
            p[r]=second[r]
            overlay=perf_counter()-t
            for i,o in enumerate(pin):
                o.rows=pinned_rows[i]
            metrics=components(g,p,anchor,pin)
            if abs(g.exploit(p)-highs[k])>5e-8:
                raise RuntimeError('independent composed profile mismatch')
            profiles.append(dict(**info,k=k,seat0_budget=q,seat1_budget=k-q,lower=lows[k],
                                 upper=highs[k],removed_fraction=1-highs[k]/highs[0],
                                 observed_selection_seconds=sum(rr.get('selection_seconds',0.) for rr in (x[q],y[k-q])),
                                 reconstruction_seconds=reconstruction,verification_seconds=verify,
                                 overlay_seconds=overlay,replay_lp=replay_lp,**metrics))
    csv_write(out/'cardinality-frontier.csv',outcurves)
    csv_write(out/'profile-frontier.csv',profiles)
    csv_write(out/'repair-size-bounds.csv',sizes)
    csv_write(out/'subspace-frontier.csv',dimension)
    csv_write(out/'pair-interactions.csv',interactions)
    csv_write(out/'public-blocks.csv',blocks)
    return outcurves,profiles,dimension


def plot(out,curves,profiles,dims):
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,(seed,seat) in zip(axes.flat,[(s,t) for s in (0,42) for t in (0,1)]):
        a=[r for r in curves if r['case']=='natural' and r['seed']==seed and r['seat']==seat]
        ax.plot([r['k'] for r in a],[max(r['upper'],1e-10)*MICRO for r in a],'.-',label='Best feasible')
        ax.plot([r['k'] for r in a],[max(r['lower'],1e-10)*MICRO for r in a],':',label='Certified lower')
        for q,color in [('local-0','#ad6c29'),('distributed-0','#7e3194')]:
            b=[r for r in curves if r['case']==q and r['seed']==seed and r['seat']==seat]
            if b and b[0]['upper']>1e-5:
                ax.plot([r['k'] for r in b],[max(r['upper'],1e-10)*MICRO for r in b],
                        alpha=.65,label=q,color=color)
        ax.axhline(1,color='black',linestyle='--',linewidth=.6)
        ax.set(xscale='symlog',yscale='log',title=f'Seed {seed} · seat {seat}',
               xlabel='Editable rows',ylabel='One-sided loss (µBB/hand)')
        ax.grid(alpha=.22)
    axes[0,0].legend(fontsize=8,loc='lower left')
    fig.savefig(out/'cardinality-frontier.png',dpi=145)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,(seed,seat) in zip(axes.flat,[(s,t) for s in (0,42) for t in (0,1)]):
        a=[r for r in dims if r['seed']==seed and r['seat']==seat and r['case']=='natural']
        for k in sorted({r['method'] for r in a}):
            b=[r for r in a if r['method']==k]
            ax.plot([r['dimension'] for r in b],[max(r['loss'],1e-10)*MICRO for r in b],'.-',label=k)
        ax.axhline(1,color='black',linestyle='--',linewidth=.6)
        ax.set(xscale='log',yscale='log',title=f'Seed {seed} · seat {seat}',
               xlabel='Affine dimension',ylabel='One-sided loss (µBB/hand)')
        ax.grid(alpha=.22)
    axes[0,0].legend(fontsize=7)
    fig.savefig(out/'subspace-frontier.png',dpi=145)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained',sharey=True)
    for ax,seed in zip(axes,(0,42)):
        for case,color in [('natural','#343b76'),('local-0','#ad6c29'),('distributed-0','#7e3194')]:
            data=[r for r in profiles if r['case']==case and r['seed']==seed]
            ax.plot([r['k'] for r in data],[max(r['upper'],1e-10)*MICRO for r in data],
                    '.-',label=case,color=color)
            if case=='natural':
                ax.plot([r['k'] for r in data],[max(r['lower'],1e-10)*MICRO for r in data],
                        ':',label='Natural lower bound',color=color)
        ax.axhline(1,color='black',linestyle='--',linewidth=.6)
        ax.set(xscale='symlog',yscale='log',title=f'Seed {seed}',xlabel='Total rows across both seats',
               ylabel='Complete-profile exploitability (µBB/hand)')
        ax.grid(alpha=.22)
    axes[0].legend(fontsize=8,loc='lower left')
    fig.savefig(out/'profile-frontier.png',dpi=145)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    plot(args.output,*generate(args.input,args.output))


if __name__=='__main__':
    main()
