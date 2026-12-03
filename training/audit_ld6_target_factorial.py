# SPDX-License-Identifier: BSL-1.0
"""Fixed-schedule LD6 target-head factorial with crossed explicit range inputs."""
import argparse
from itertools import product
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch

from audit_ld6_transition import digest,metrics,optimizers,restored
from audit_ld6_target_sensitivity import teacher_target
from calibration_state import load,verified
from negamix_nnue import distribution_kl
from torch.nn.functional import huber_loss

HEADS=('policy','belief','value')
FIELDS=(('policy','policy_log','policy_weight'),('joint','belief_factors','belief_weight'),
        ('values','cf_mass','value_weight'))


def hybrid(b,c,bits,input_label):
    result=dict(b)
    for bit, fields in zip(bits,FIELDS,strict=True):
        if bit:
            result.update({k:c[k] for k in fields})
    result['ranges']=(c if input_label else b)['ranges']
    return result


def summarize(vector,weight,feature,params):
    active=weight>0
    values=feature[active].detach().numpy()
    if not len(values):
        return []
    lo,hi=np.quantile(values,[.25,.75])
    masks=(feature<=lo,(feature>lo)&(feature<=hi),feature>hi)
    total=weight.sum().clamp_min(1.)
    result=[]
    for mask in masks:
        w=weight*mask
        contribution=(vector*w).sum()/total
        grads=torch.autograd.grad(contribution,params,retain_graph=True,allow_unused=True)
        flat=torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for p,g in zip(params,grads)])
        result.append(dict(rows=int((w>0).sum()),loss=float(contribution.detach()),gradient_norm=float(flat.norm())))
    return result


def label_strata(run, base, other):
    """Unweighted label displacements on common support, in fixed B strata."""
    game = run.game
    row_keys = (game.row_obs, game.seat[game.row_obs], game.row_rank)
    public = game.posterior(game.inputs(base.sigma))[1]
    reach = np.exp(base.log_reach)
    mass = base.cf_mass
    importance = np.abs(base.cfv).copy()
    if base.action_values is not None:
        q, defined = base.action_values
        legal = game.legal[game.row_obs]
        low = np.min(np.where(legal, q, np.inf), axis=1)
        high = np.max(np.where(legal, q, -np.inf), axis=1)
        finite = defined & np.isfinite(low) & np.isfinite(high)
        importance[row_keys] = mass[row_keys] * np.subtract(high, low, out=np.zeros(len(q)), where=finite)
    measurements = {
        'policy': (.5 * np.abs(base.policy_target-other.policy_target).sum(-1),
                   np.ones(len(game.row_obs), dtype=bool),
                   (reach[row_keys], mass[row_keys], importance[row_keys])),
        'belief': (.5 * np.abs(base.joint-other.joint).sum((1,2)), public>0,
                   (public, mass.max(axis=(1,2)), importance.max(axis=(1,2)))),
        'value': (np.abs(base.values-other.values), base.value_mask & other.value_mask,
                  (reach, mass, importance)),
    }
    result = {}
    for head, (change, valid, axes) in measurements.items():
        result[head] = {}
        for label, axis in zip(('reach','counterfactual_mass','strategic_importance'), axes, strict=True):
            low, high = np.quantile(axis[valid], [.25,.75])
            masks = axis <= low, (axis > low) & (axis <= high), axis > high
            values = [change[valid & mask] for mask in masks]
            result[head][label] = [
                dict(count=len(v), mean=float(v.mean()) if len(v) else None,
                     max=float(v.max()) if len(v) else None)
                for v in values
            ]
    return result


def strata(run,tensors,snapshot,base_snapshot):
    if run.fitter.objective.value_target!='conditional' or run.fitter.objective.policy_reduction!='row-mean':
        raise ValueError('stratum contributions implemented for the baseline objective only')
    _,_,out=run.fitter.losses(tensors)
    params=(run.playing.transform.weight,run.playing.transform_bias,run.playing.shared.weight,run.playing.shared.bias)
    if out['factors'] is None:
        belief=distribution_kl(tensors['joint'].flatten(1),out['joint'].flatten(1))
    else:
        f=tensors['belief_factors']
        if f is None:
            j=tensors['joint']
            f=torch.stack((j.sum(dim=2),j.sum(dim=1)),dim=1)
        belief=sum(distribution_kl(b,p) for b,p in zip(f.unbind(1),out['factors']))
    raw=dict(policy=distribution_kl(tensors['policy'],out['policy']),
             belief=belief,value=huber_loss(out['values'],tensors['values'],reduction='none',
                                           delta=run.fitter.objective.huber_delta))
    game=run.game
    reach=torch.from_numpy(np.exp(base_snapshot.log_reach))
    mass=torch.from_numpy(base_snapshot.cf_mass)
    strategic=np.abs(base_snapshot.cfv).copy()
    if base_snapshot.action_values is not None:
        q,defined=base_snapshot.action_values
        legal=game.legal[game.row_obs]
        low=np.min(np.where(legal,q,np.inf),axis=1)
        high=np.max(np.where(legal,q,-np.inf),axis=1)
        r=(game.row_obs,game.seat[game.row_obs],game.row_rank)
        spread=np.zeros(len(q))
        finite=defined & np.isfinite(low) & np.isfinite(high)
        spread[finite]=high[finite]-low[finite]
        strategic[r]=base_snapshot.cf_mass[r]*spread
    importance=torch.from_numpy(strategic)
    public_mass=torch.from_numpy(game.posterior(game.inputs(base_snapshot.sigma))[1])
    axes={'reach':reach,'counterfactual_mass':mass,'strategic_importance':importance}
    result={}
    for head in HEADS:
        weight=tensors[f'{head}_weight']
        result[head]={}
        for label,metric in axes.items():
            if head=='belief':
                metric=public_mass if label=='reach' else metric.amax(dim=(1,2))
            result[head][label]=summarize(raw[head]*run.fitter.weights[head],weight,metric,params)
    return result


def factor_effects(rows):
    result={}
    contexts=('teacher_conditioned','autonomous_own','autonomous_learned')
    for inp in (0,1):
        block=[r for r in rows if r['ranges_from_c']==inp]
        result[str(inp)]={}
        for mask in product((0,1),repeat=3):
            if not any(mask):
                continue
            name=':'.join(k for k,b in zip(HEADS,mask) if b)
            result[str(inp)][name]={}
            for ctx in contexts:
                terms=[]
                for row in block:
                    sign=1
                    for active,bit in zip(mask,row['targets_from_c']):
                        if active:
                            sign*=2*bit-1
                    terms.append(sign*row['deployment'][ctx]*1000)
                result[str(inp)][name][ctx]=sum(terms)/4
    return result


def factorial(cfg,seed,checkpoint,previous,target_strata_only=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    run,_,_=restored(cfg,seed,'C',checkpoint)
    saved=tuple(a.copy() for a in run.state)
    clock=run.rounds
    proposal=run.read(run.current_net)
    b=teacher_target(run,clock,saved,proposal,'exact')
    c=teacher_target(run,clock,saved,proposal,'played')
    teacher=tuple(a.copy() for a in run.state)
    expected=previous['points'][str(1/4096)]['trace']
    assert [digest(a) for a in teacher]==expected['teacher_state']
    if target_strata_only:
        return dict(seed=seed,label_strata=label_strata(run,b,c))
    bt,ct=b.tensors(run.game),c.tensors(run.game)
    for key in ('compatibility','type_mask','legal'):
        if isinstance(bt[key],tuple):
            assert all(torch.equal(x,y) for x,y in zip(bt[key],ct[key],strict=True))
        else:
            assert torch.equal(bt[key],ct[key]),key
    torch_rng=torch.get_rng_state()
    np_rng=np.random.get_state()
    py_rng=random.getstate()
    rows=[]
    stratified={}
    start=perf_counter()
    for inp in (0,1):
        for bits in product((0,1),repeat=3):
            run.snapshot=run.last_deployed=None
            run.restore(checkpoint,fork=True)
            run.state=tuple(a.copy() for a in teacher)
            run.rounds=clock+run.cfg.batch
            run.fits_done+=1
            run.schedule_rounds+=run.cfg.batch
            torch.set_rng_state(torch_rng)
            np.random.set_state(np_rng)
            random.setstate(py_rng)
            params=digest(run.playing.state_dict())
            adam=digest(optimizers(run)['playing'])
            target=hybrid(bt,ct,bits,inp)
            gradients=run.fitter.interference(target)
            if bits in ((0,0,0),(1,1,1)):
                stratified[f'{inp}:{bits[0]}']=strata(run,target,c if bits[0] else b,b)
            tick=perf_counter()
            steps=run.setup.playing_steps
            adam_steps=run.fitter.adam_steps
            norms=run.fitter.fit(target,run.schedule_rounds,steps)
            fit_s=perf_counter()-tick
            assert run.fitter.adam_steps==adam_steps+steps
            l=run.playing.state_dict()
            if bits==(0,0,0) and inp==0:
                assert digest(l)==previous['b_control']['playing_digest']
            if bits==(1,1,1) and inp==1:
                assert digest(l)==expected['playing_digest']
            assert [digest(a) for a in run.state]==expected['teacher_state']
            run.snapshot=c
            deployment=metrics(run)
            run.snapshot=b
            b_context=metrics(run)['teacher_conditioned']
            rows.append(dict(targets_from_c=bits,ranges_from_c=inp,initial_playing_digest=params,
                             initial_adam_digest=adam,gradients=gradients,adam_parameter_delta=norms,
                             playing_adam_steps=run.fitter.adam_steps,fit_seconds=fit_s,
                             deployment=deployment,teacher_conditioned_b_ranges=b_context))
        # All rows start from the same model and Adam moments.
    assert len({(r['initial_playing_digest'],r['initial_adam_digest']) for r in rows})==1
    return dict(seed=seed,elapsed_seconds=perf_counter()-start,rows=rows,
                strata=stratified,interactions_milli=factor_effects(rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('guard',type=Path)
    parser.add_argument('admission',type=Path)
    parser.add_argument('--target-strata-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    stage=load(args.matrix)['games']['ld6']['B']
    assert stage['status']=='Certified'
    guard={r['seed']:r for r in map(json.loads,args.guard.read_text().splitlines())}
    base={r['seed']:r for r in map(json.loads,args.admission.read_text().splitlines())}
    for seed in (0,42):
        source=stage['seeds'][str(seed)]['artifact']
        checkpoint=verified(args.runs,source)
        c=next(t for t in guard[seed]['results']['tests'] if t['alpha']==1/4096)
        previous=dict(points={str(1/4096):c},b_control=base[seed]['results']['b_control'])
        result=factorial(stage['identity']['config'],seed,checkpoint,previous,args.target_strata_only)
        verified(args.runs,source)
        print(json.dumps(dict(source=source,**result),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
