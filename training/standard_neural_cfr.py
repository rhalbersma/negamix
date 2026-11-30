"""Exact shared-feature projection of standard-Leduc CFR+. SPDX-License-Identifier: BSL-1.0."""
import argparse
import gzip
import json
from pathlib import Path
import resource
from time import perf_counter

from numba import njit
import numpy as np
from scipy.linalg import lstsq
import torch

from standard_neural_capacity import Features, SharedFeatureNet, predictor
from strategic_acceleration import GameChart
from tabular_leduc import best_response, cfr_step, realization


@njit
def decode(weights, features, legal):
    output = np.maximum(features@weights,0.).reshape(legal.shape)
    for h in range(len(output)):
        for r in range(3):
            mass, count = 0., 0
            for a in range(3):
                if legal[h,r,a]:
                    mass += output[h,r,a]
                    count += 1
                else:
                    output[h,r,a] = 0.
            for a in range(3):
                if legal[h,r,a]:
                    output[h,r,a] = output[h,r,a]/mass if mass>0. else 1./count
    return output


@njit
def flatten(p, index, owners, size0, size1):
    x,y = np.zeros(size0),np.zeros(size1)
    for h in range(len(index)):
        for r in range(3):
            for a in range(3):
                i = index[h,r,a]
                if i>=0:
                    if owners[h]==0:
                        x[i] = p[h,r,a]
                    else:
                        y[i] = p[h,r,a]
    return x,y


@njit
def replace(p,values,index,owners,seat):
    for h in range(len(index)):
        if owners[h]==seat:
            for r in range(3):
                for a in range(3):
                    i = index[h,r,a]
                    if i>=0:
                        p[h,r,a] = values[i]


@njit
def pass_epoch(regret_w,average_w,f,projector,legal,index,owners,E0,E1,A,AT,updates,start,noise,mode,seed):
    # The dynamic state crossing calls consists solely of the two sets of
    # readout weights. Reconstructed strategic arrays are local to the update.
    np.random.seed(seed)
    peak_residual = 0.
    size0,size1 = A.shape
    for step in range(start,start+updates):
        p = decode(regret_w,f,legal)
        p0,p1 = flatten(p,index,owners,size0,size1)
        x,y = realization(E0,p0,size0),realization(E1,p1,size1)
        total = (f@average_w).reshape(legal.shape)
        weight = 2./(step+2)
        total *= 1-weight
        for h in range(len(index)):
            for r in range(3):
                for a in range(3):
                    i = index[h,r,a]
                    if i>=0:
                        total[h,r,a] += weight*(x[i] if owners[h]==0 else y[i])
                    else:
                        total[h,r,a] = 0.
        average_w = projector@total.reshape((-1,9))

        for seat in (0,1):
            # Re-evaluate the whole network before the other seat's target.
            raw = (f@regret_w).reshape(legal.shape)
            targets = np.maximum(raw,0.)
            p = decode(regret_w,f,legal)
            p0,p1 = flatten(p,index,owners,size0,size1)
            r0,r1 = flatten(targets,index,owners,size0,size1)
            if seat==0:
                y = realization(E1,p1,size1)
                cfr_step(E0,p0,r0,A@y/2.)
                replace(targets,r0,index,owners,0)
            else:
                x = realization(E0,p0,size0)
                cfr_step(E1,p1,r1,-(AT@x)/2.)
                replace(targets,r1,index,owners,1)
            for h in range(len(index)):
                for r in range(3):
                    multiplier = 1.
                    for a in range(3):
                        if not legal[h,r,a]:
                            targets[h,r,a] = 0.
                        elif noise>0. and owners[h]==seat:
                            val = targets[h,r,a]
                            if mode==1:
                                # Independent absolute zero-mean perturbations.
                                targets[h,r,a] = max(0.,val+noise*np.random.normal())
                            elif mode==2:
                                # Correlated norm errors preserve direction within a row.
                                if a==0:
                                    multiplier = max(0.,1.+noise*np.random.normal())
                                targets[h,r,a] = val*multiplier
                            elif mode==3 and val==0.:
                                targets[h,r,a] = noise
            t = targets.reshape((-1,9))
            regret_w = projector@t
            peak_residual = max(peak_residual,np.max(np.abs(f@regret_w-t)))
    return regret_w,average_w,peak_residual


def measure(chart,p):
    full = np.zeros_like(chart.neutral)
    full[:,:3] = p.reshape(-1,3)
    return 1e6*chart.exploit(chart.realization(full))


def trial(chart,net,design,pinv,legal,index,owners,steps,cadence,seed,noise,mode,output,initial=None):
    w = np.zeros((design.shape[1],9))
    avg = w.copy()
    rows = []
    current_streak = average_streak = 0
    start = 0
    if initial is not None:
        w = initial['current'].numpy().copy()
        avg = initial['average'].numpy().copy()
        start = initial['step']
    training = evaluation = 0.
    A = chart.matrix.toarray()
    AT = np.ascontiguousarray(A.T)
    e0,e1 = chart.rows
    while True:
        t = perf_counter()
        current = measure(chart,decode(w,design,legal))
        average = measure(chart,decode(avg,design,legal))
        current_streak = current_streak+1 if current<1. else 0
        average_streak = average_streak+1 if average<1. else 0
        evaluation += perf_counter()-t
        rows.append(dict(step=start,current_micro_bb=current,average_micro_bb=average,
                         current_streak=current_streak,average_streak=average_streak,
                         critic_seat_passes=2*start,br_seat_passes=4*(len(rows)+1),
                         projection_solves=3*start,training_seconds=training,evaluation_seconds=evaluation))
        if start==steps or average_streak==100:
            break
        t = perf_counter()
        count = min(cadence,steps-start)
        w,avg,residual = pass_epoch(w,avg,design,pinv,legal,index,owners,e0,e1,A,AT,count,start,noise,mode,seed+start)
        rows[-1]['next_batch_max_fit_residual'] = residual
        training += perf_counter()-t
        start += count
    # Reconstitute the average head in the actual deployment network.
    with torch.no_grad():
        net.head.weight.copy_(torch.from_numpy(avg[:-1].T.copy()))
        net.head.bias.copy_(torch.from_numpy(avg[-1].copy()))
    feat = Features(chart)
    p,_,_ = feat.rollout(predictor(net,'positive'),False)
    deploy = measure(chart,p[chart.game.ids,:,:3])
    np.testing.assert_allclose(deploy,average,atol=1e-5,rtol=0.)
    if output is not None:
        torch.save(dict(model=net.state_dict(),current=torch.from_numpy(w),
                        average=torch.from_numpy(avg),seed=seed,step=start,
                        width=design.shape[1]-1,feature_dim=feat.static.shape[1]),output)
    return dict(seed=seed,mode=mode,noise=noise,design_condition=float(np.linalg.cond(design)),
                final_deployment_average_micro_bb=deploy,records=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=120000)
    parser.add_argument('--cadence',type=int,default=100)
    parser.add_argument('--seeds',type=int,nargs='+',default=[0,42,43])
    parser.add_argument('--noise-probes',action='store_true')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--evaluate',type=Path)
    args = parser.parse_args()
    if args.resume and (len(args.seeds)!=1 or args.noise_probes):
        parser.error('resume one unperturbed seed at a time')
    args.output.mkdir()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    start_all = perf_counter()
    chart = GameChart('leduc', include_face=False)
    feat = Features(chart)
    game = chart.game
    node = {h:i for i,h in enumerate(game.ids)}
    owners = np.asarray(game.owner)[game.ids]
    index = np.full((len(node),3,3),-1)
    for groups in game.groups:
        for _,starts,h in groups:
            index[node[h],:,:len(starts)] = np.asarray(starts)[None,:]+np.arange(3)[:,None]
    legal = index>=0
    initial = torch.load(args.resume,map_location='cpu',weights_only=True) if args.resume else None
    if args.evaluate:
        state = torch.load(args.evaluate,map_location='cpu',weights_only=True)
        width = state.get('width',state.get('config',{}).get('width'))
        net = SharedFeatureNet(feat.static.shape[1],width,0)
        net.load_state_dict(state['model'])
        p,_,_ = feat.rollout(predictor(net,'positive'),False)
        print(json.dumps(dict(deployment_micro_bb=measure(chart,p[game.ids,:,:3]),width=width)))
        return
    if initial and (initial['seed']!=args.seeds[0] or initial['step']>=args.steps):
        parser.error('checkpoint seed must match and --steps must exceed the checkpoint step')
    runs = []
    for seed in args.seeds:
        t = perf_counter()
        x = feat.static[game.ids]
        net = SharedFeatureNet(x.shape[1],128,seed)
        if initial is not None:
            net.load_state_dict(initial['model'])
        design = np.column_stack((net.features(torch.from_numpy(x)).numpy(),np.ones(len(x))))
        pinv,_,rank,_ = lstsq(design,np.eye(len(x)),lapack_driver='gelsd')
        if rank!=len(x):
            raise RuntimeError(f'seed {seed} fixed features have rank {rank}')
        pinv = np.ascontiguousarray(pinv)
        setup_seconds = perf_counter()-t
        settings = [(0.,0)]
        if args.noise_probes:
            settings.extend(((1e-7,1),(1e-3,2),(1e-7,3)))
        for noise,mode in settings:
            path = None if noise else args.output/f'seed-{seed}.pt'
            result = trial(chart,net,design,pinv,legal,index,owners,args.steps,args.cadence,seed,noise,mode,path,initial)
            result.update(setup_seconds=setup_seconds,metadata=dict(width=128,rank=int(rank)))
            runs.append(result)
            print(seed,mode,len(result['records']),result['records'][-1],flush=True)
    with gzip.open(args.output/'summary.json.gz','wt') as stream:
        json.dump(dict(runs=runs,cadence=args.cadence,max_updates=args.steps,
                       wall_seconds=perf_counter()-start_all,
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                  stream,separators=(',',':'))


if __name__=='__main__':
    main()
