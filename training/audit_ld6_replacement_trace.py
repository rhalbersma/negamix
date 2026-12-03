# SPDX-License-Identifier: BSL-1.0
"""Bounded LD6 proposal traces for the existing played and diagnostic shadow mechanisms."""
import argparse
from pathlib import Path
from time import perf_counter
import gc
import json

import numpy as np
import torch

from audit_ld6_transition import digest, metrics, restored
from audit_ld6_admission import proposal_metrics
from calibration_state import load, verified
from cfr_optimizer import SCHEDULES, apply_seat, discount
from generic_neural_tree import evaluate, forward, policy, realization
from nnue_loop import ClosedLoop, snapshot_targets

ALPHAS = (0.,1/4096,1/1024,1/64,1/16,1/4,1.)
NAMES = ('current','regret','average','innovation')


def change(before, after):
    return {'changed_entries': int(np.count_nonzero(before!=after)), 'max_abs': float(np.max(np.abs(after-before)))}


def compare(reference, replacement, tree):
    _,owners,info,chance,_,_,reps,_,_,seats,_ = tree
    tv = .5*np.abs(reference-replacement).sum(1)
    reach = forward(replacement,tree)
    own = reach[reps,seats]
    decision = owners>=0
    joint = np.bincount(info[decision],weights=(chance*reach[:,0]*reach[:,1])[decision],minlength=len(tv))
    return dict(max_tv=float(tv.max()),unweighted_tv=float(tv.mean()),
                own_reach_tv_sum=[float(np.dot(own[seats==s],tv[seats==s])) for s in (0,1)],
                normalized_joint_reach_tv=float(np.average(tv,weights=joint)))


def phase_metrics(run):
    return {k: v for k,v in metrics(run).items()}


def teacher_step(run, clock, reference, played=None):
    """For shadow mode, pass a separate played buffer and keep the baseline in state[0]."""
    state = run.state
    tree = run.backend.game.tree
    counts,seats = tree[-3:-1]
    rule = SCHEDULES['pdcfr+']
    events = []
    traversal = state[0] if played is None else played
    for seat in (0,1):
        reach = forward(traversal,tree)
        q,value = evaluate(traversal,reach,tree,seat)
        weighted = realization(traversal,reach,tree)
        rows = seats==seat
        gap = (q[rows]*(traversal[rows]-state[0][rows])).sum(1)
        internal_value = (q[rows]*state[0][rows]).sum(1)
        baseline_error_vs_b = (q[rows]*(traversal[rows]-reference[rows])).sum(1)
        own = reach[tree[6][rows],seat]
        cf_cost = -float(np.dot(own,baseline_error_vs_b))
        old_regret = state[1][rows].copy()
        old_average = state[2][rows].copy()
        legal = np.arange(state[0].shape[1])[None,:]<counts[rows,None]
        apply_seat(*state,q,weighted,counts,seats,seat,rule.kind,rule.alpha,rule.beta,rule.gamma,rule.damping,clock,clock)
        if played is not None:
            played[rows] = state[0][rows]
        gains = np.where(legal,q[rows]-internal_value[:,None],0.)
        # Floating-point reduction can differ from the scalar baseline ordering, so check tightly.
        np.testing.assert_allclose(state[3][rows][legal],gains[legal],rtol=0.,atol=2e-14)
        expected = np.maximum(0.,discount(clock-1,rule.alpha,rule.damping)*old_regret+gains)
        np.testing.assert_allclose(state[1][rows][legal],expected[legal],rtol=0.,atol=2e-14)
        average = ((clock-1.)/clock)**rule.gamma*old_average+weighted[rows]
        np.testing.assert_allclose(state[2][rows][legal],average[legal],rtol=4e-15,atol=2e-14)
        events.append(dict(seat=seat,root_value_seat0=float(value),baseline_shift_max_abs=float(np.max(np.abs(gap))),
                           played_baseline_delta_vs_b_max_abs=float(np.max(np.abs(baseline_error_vs_b))),
                           same_traversal_cf_cost_vs_b=cf_cost,
                           gain_max_abs=float(np.abs(gains).max())))
    run.rounds = clock
    return events


def pretrain(cfg,seed,checkpoint):
    run,_,_=restored(cfg,seed,'C',checkpoint)
    invariants=[digest(array) for array in run.state]
    playing=digest(run.playing.state_dict())
    policy0=run.state[0].copy()
    traces=[]
    start=perf_counter()
    for fit in range(17):
        proposal=run.read(run.current_net)
        traces.append(dict(fit=fit,adam_steps=run.adam_steps,wall_seconds=perf_counter()-start,
                           strategic_round=run.rounds,optimizer_state_digests=invariants,
                           error=compare(policy0,proposal,run.backend.game.tree),
                           fit_metrics=proposal_metrics(run,policy0)))
        if fit!=16:
            ClosedLoop.fit(run,run.current_net,policy0,'current')
    assert [digest(array) for array in run.state]==invariants
    assert digest(run.playing.state_dict())==playing
    return traces


def admission(cfg,seed,checkpoint,alpha,mode,baseline):
    run,_,_=restored(cfg,seed,'B' if mode=='exact' else 'C',checkpoint)
    tree=run.backend.game.tree
    before=tuple(array.copy() for array in run.state)
    initial=before[0]
    proposed=initial.copy() if mode=='exact' else (1-alpha)*initial+alpha*run.read(run.current_net)
    alternate=proposed.copy() if mode=='shadow' else None
    if mode=='played':
        run.state[0][:]=proposed
    insertion={name:change(x,y) for name,x,y in zip(NAMES,before,run.state,strict=True)}
    assert all(insertion[k]['changed_entries']==0 for k in ('regret','average','innovation'))
    assert mode!='shadow' or insertion['current']['changed_entries']==0
    was=run.rounds
    traces=[]
    controls=[]
    for offset in range(1,run.cfg.batch+1):
        old=tuple(x.copy() for x in run.state)
        played=old[0] if alternate is None else alternate.copy()
        ref=initial if baseline is None and offset==1 else (
            old[0] if baseline is None else baseline[offset-1][0])
        events=teacher_step(run,was+offset,ref,alternate)
        controls.append(tuple(x.copy() for x in run.state))
        traces.append(dict(round=run.rounds,round_in_batch=offset,exogenous_replacement=(mode!='exact' and offset==1),
                           played_current_exploit=run.backend.exploit(played),
                           post_current_exploit=run.backend.exploit(run.state[0]),
                           post_average_exploit=run.backend.exploit(policy(run.state[2],run.game.game.counts)),
                           error_vs_exact_continuation=compare(ref,played,tree),
                           error_vs_internal=compare(old[0],played,tree),seats=events,
                           strategic_change={name:change(x,y) for name,x,y in zip(NAMES,old,run.state,strict=True)}))
        if baseline is not None:
            traces[-1]['state_divergence_vs_exact']={name:change(x,y) for name,x,y in
                                                    zip(NAMES,baseline[offset][0:4],run.state,strict=True)}
    run.fits_done+=1
    run.schedule_rounds+=run.cfg.batch
    expected=[digest(x) for x in run.state]
    if mode!='exact':
        ClosedLoop.fit(run,run.current_net,run.state[0],'current')
    snapshot=snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
    run.last_update=run.fitter.fit(snapshot.tensors(run.game),run.schedule_rounds,run.setup.playing_steps)
    run.snapshot=snapshot
    assert expected==[digest(x) for x in run.state]
    summary=dict(mode=mode,alpha=alpha,insertion=insertion,initial_error=compare(initial,proposed,tree),
                 trace=traces,teacher_digests=expected,playing_digest=digest(run.playing.state_dict()),
                 after_playing_fit=phase_metrics(run))
    return summary,[before,*controls]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('matrix',type=Path)
    parser.add_argument('previous_admission',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    record=load(args.matrix)['games']['ld6']['B']
    assert record['status']=='Certified'
    cfg=record['identity']['config']
    previous={str(r['seed']):r['results']['points'] for r in map(json.loads,args.previous_admission.read_text().splitlines())}
    for seed in ('0','42'):
        evidence=record['seeds'][seed]['artifact']
        checkpoint=verified(args.runs,evidence)
        fits=pretrain(cfg,int(seed),checkpoint)
        print(json.dumps(dict(seed=int(seed),type='pretrain',rows=fits),allow_nan=False),flush=True)
        gc.collect()
        reference,baseline=admission(cfg,int(seed),checkpoint,0.,'exact',None)
        print(json.dumps(dict(seed=int(seed),type='admission',**reference),allow_nan=False),flush=True)
        for mode,alphas in (('played',ALPHAS),('shadow',(0.,1/4096,1/64,1.))):
            for alpha in alphas:
                result,_=admission(cfg,int(seed),checkpoint,alpha,mode,baseline)
                if alpha==0.:
                    assert result['teacher_digests']==reference['teacher_digests']
                    assert result['playing_digest']==reference['playing_digest']
                if mode=='played' and str(alpha) in previous[seed]:
                    archived=previous[seed][str(alpha)]['trace']
                    assert result['teacher_digests']==archived['teacher_state']
                    assert result['playing_digest']==archived['playing_digest']
                print(json.dumps(dict(seed=int(seed),type='admission',**result),allow_nan=False),flush=True)
                gc.collect()
        verified(args.runs,evidence)


if __name__=='__main__':
    main()
