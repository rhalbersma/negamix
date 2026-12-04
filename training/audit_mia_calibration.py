# SPDX-License-Identifier: BSL-1.0
"""Paired Mia Phase A calibration with fixed local realization measures."""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from mia import PROBABILITIES, START, Turn, best_response_interval, profile_values, states
from mia_cfr import sender_flow
from mia_nnue import Encoder, deployment_outputs, forward_chunks, read_profile, loss_for
from mia_units import MBB_PER_CASH_UNIT
from mia_value_phase_a import metrics, network
from negamix_nnue import distribution_kl

ARMS=('pv','realization','dual','dual_bpv','dual_policy','dual_value_detached','dual_bpv_detached',
      'dual_value_detached_large_batch','dual_value_detached_pv4096','dual_value_detached_occupancy')


def measures(encoder,teacher,target):
    """Same local turn-entry measure for all states; no prior opponent reach."""
    public=torch.zeros_like(target.bw)
    own=target.pw.clone()
    for key,(p,_) in teacher.items():
        turn=Turn(*key)
        flux,_,signals=sender_flow(p,turn.challenge(),PROBABILITIES)
        for j in range(p.shape[0]):
            roller=encoder.roller[key,j]
            private=flux[j].sum(1)
            own[roller,0]=torch.from_numpy(private)
            public[roller]=private.sum()
            for i,signal in enumerate(signals[j]):
                public[encoder.receiver[key,j,turn.first+i]]=signal
    # Preserve the expected aggregate policy scale separately for each role.
    for role_rows in (encoder.roller_indices,encoder.receiver_indices):
        own[role_rows]*=target.pw[role_rows].sum()/own[role_rows].sum()
    assert torch.all(public[target.bw==0]==0)
    return public,own


def expected_sum(values,encoder):
    return sum(values[rows].sum()/len(rows) for rows in
               (encoder.roller_indices,encoder.receiver_indices))


def entry_reaches(teacher):
    """Unconditional probability of entering each Markov state under the teacher."""
    reach={key:0. for key in teacher}
    reach[START]=1.
    terminal_mass=0.
    for key in reversed(tuple(states())):
        p,challenge=teacher[key]
        turn=Turn(*key)
        _,_,signals=sender_flow(p,turn.challenge(),PROBABILITIES)
        transferred=0.
        for throw in range(turn.throws):
            edge=(1.-challenge[throw])*signals[throw]
            assert edge[-1]==0.
            for offset,probability in enumerate(edge[:-1]):
                flow=reach[key]*float(probability)
                reach[turn.first+offset,throw+1]+=flow
                transferred+=flow
        terminal_mass+=reach[key]-transferred
    assert abs(terminal_mass-1.)<1.e-10
    return reach


def occupancy_weights(encoder,teacher,own):
    """Blend coverage and observed public entry occupancy without dropping weight support."""
    reach=entry_reaches(teacher)
    visitation=own*own.new_tensor([reach[key] for key,_,_ in encoder.rows])[:,None,None]
    for rows in (encoder.roller_indices,encoder.receiver_indices):
        visitation[rows]*=own[rows].sum()/visitation[rows].sum()
    return .5*(own+visitation)


def terms(model,encoder,ids,target,alt,public,weights,belief_denom,policy_denom):
    out=encoder.forward(model,ids,target.belief[ids])
    _,base=loss_for(encoder,model,ids,target,out=out)
    if weights is None:
        return base
    row=distribution_kl(target.policy[ids],out['policy'])
    if alt is not None:
        again=encoder.forward(model,ids,alt[ids])['policy']
        row=.5*(row+distribution_kl(target.policy[ids],again))
    policy=(row*weights[ids]).sum()/policy_denom
    belief=base['belief']
    if public is not None:
        per_public=distribution_kl(target.belief[ids,0],out['learned_ranges'][:,0])
        belief=(per_public*public[ids]).sum()/belief_denom
    return dict(policy=policy,value=base['value'],belief=belief)


def coefficients(arm, policy=.05, value=1.):
    return dict(policy=policy,value=0. if arm=='dual_policy' else value,belief=float(arm in ('dual_bpv','dual_bpv_detached')))


def measure_gradients(model,loss,scale):
    groups=(
        ('trunk', (model.transform.weight,model.transform_bias,model.shared.weight,model.shared.bias)),
        ('strategic',(model.strategic.weight,model.strategic.bias)),
    )
    result={}
    for name,p in groups:
        gradients={}
        for head,term in loss.items():
            raw=torch.autograd.grad(term,p,retain_graph=True,allow_unused=True)
            gradients[head]=torch.cat([(x if x is not None else torch.zeros_like(q)).flatten() for x,q in zip(raw,p)])
        norms={k:float(v.norm()) for k,v in gradients.items()}
        cosine={}
        for k,a in gradients.items():
            for j,b in gradients.items():
                if k<j:
                    denom=norms[k]*norms[j]
                    cosine[f'{k}/{j}']=float(a@b/denom) if denom else None
        result[name]=dict(norm=norms,weighted={k:v*scale[k] for k,v in norms.items()},cosine=cosine)
    return result


@torch.no_grad()
def own_range(encoder,model,target):
    p=forward_chunks(encoder,model,target.belief)['policy']
    return encoder.beliefs(encoder.decode(p))


def blob_checkpoint(state):
    buf=io.BytesIO()
    with gzip.GzipFile(fileobj=buf,mode='wb',mtime=0,compresslevel=3) as f:
        torch.save(state,f)
    b=buf.getvalue()
    payload=json.dumps(dict(content=base64.b64encode(b).decode(),encoding='base64')).encode()
    record=json.loads(subprocess.check_output(['gh','api','repos/rhalbersma/negamix/git/blobs','--input','-'],input=payload))
    assert record['sha']==hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
    return dict(blob=record['sha'],sha256=hashlib.sha256(b).hexdigest(),bytes=len(b))


def read_checkpoint(path,blob,sha):
    if blob is not None:
        record=json.loads(subprocess.check_output(['gh','api',f'repos/rhalbersma/negamix/git/blobs/{blob}']))
        raw=base64.b64decode(record['content'])
        assert hashlib.sha256(raw).hexdigest()==sha
        if raw.startswith(b'\x1f\x8b'):
            raw=gzip.decompress(raw)
        return torch.load(io.BytesIO(raw),weights_only=True)
    return torch.load(path,weights_only=True)


def evaluate(encoder,model,target,reference,arm):
    model._pv_only=arm not in ('dual_bpv','dual_bpv_detached')
    contexts=metrics(encoder,model,target,reference,explicit=model._pv_only)
    if all(v['exploitability_mbb_per_hand']<1. for v in contexts.values()):
        output=deployment_outputs(encoder,model,target,include_learned=not model._pv_only)
        for key,o in output.items():
            lo,hi=best_response_interval(encoder.decode(o['policy']),exact=True)
            x=float((hi-lo)/2)*MBB_PER_CASH_UNIT
            assert abs(contexts[key]['exploitability_mbb_per_hand']-x)<1.e-9
            contexts[key]['rational_mbb']=x
    return contexts


def run(args,encoder,teacher,reference,target,arm,initial,initial_digest):
    seed=args.seed
    torch.manual_seed(seed)
    model=network(encoder,initial['width'],seed)
    model.load_state_dict(initial['model'])
    rng=torch.Generator().manual_seed(seed)
    rng.set_state(initial['rng'])
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    opt.load_state_dict(initial['adam'])
    start=initial['step']
    schedule=initial['schedule_steps']
    if initial.get('arm') is not None:
        assert initial['arm']==arm or args.fork_arm
    if arm.startswith('dual_value_detached') or arm=='dual_bpv_detached':
        model.value.register_forward_pre_hook(lambda module, inputs:(inputs[0].detach(),))
    if arm=='dual_bpv_detached':
        model.belief.register_forward_pre_hook(lambda module, inputs:(inputs[0].detach(),))
    public,weights=measures(encoder,teacher,target)
    if arm=='dual_value_detached_occupancy':
        weights=occupancy_weights(encoder,teacher,weights)
    batch=args.role_batch
    bd=float(expected_sum(public,encoder))*batch
    pd=float(expected_sum(weights,encoder))*batch
    if 'role_batch' in initial:
        assert initial['role_batch']==batch or args.fork_arm
    weight_b=public if arm in ('dual_bpv','dual_bpv_detached') else None
    weight_p=weights if arm!='pv' else None
    coeff=coefficients(arm, initial['policy_coefficient'], initial['value_weight'])
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    alt=None
    started=perf_counter()
    for step in range(start,args.end+1):
        if step==start or step==args.end or step%args.interval==0:
            contexts=evaluate(encoder,model,target,reference,arm)
            report=dict(seed=seed,arm=arm,step=step,fit_block=args.refresh,contexts=contexts,
                        base_sha256=initial_digest,teacher_sha256=initial['teacher_sha256'],
                        elapsed_s=perf_counter()-started,policy_denom=pd,belief_denom=bd,coeff=coeff,
                        role_batch=batch,batch_examples=2*batch*(step-start))
            if args.archive and (step==args.end or (args.save_every and step>start and step%args.save_every==0)):
                snapshot=dict(model=model.state_dict(),adam=opt.state_dict(),rng=rng.get_state(),seed=seed,
                              width=initial['width'],teacher_sha256=initial['teacher_sha256'],arm=arm,
                              step=step,schedule_steps=schedule,policy_coefficient=initial['policy_coefficient'],
                              value_weight=initial['value_weight'],role_batch=batch)
                report['checkpoint']=blob_checkpoint(snapshot)
            print(json.dumps(report,allow_nan=False),flush=True)
        if step==args.end:
            break
        if arm.startswith('dual') and (step==start or step%args.refresh==0):
            alt=own_range(encoder,model,target)
        ids=torch.cat([r[torch.randint(len(r),(batch,),generator=rng)] for r in
                       (encoder.roller_indices,encoder.receiver_indices)])
        parts=terms(model,encoder,ids,target,alt,weight_b,weight_p,bd,pd)
        if step in (start,args.end-1):
            grads=measure_gradients(model,parts,coeff)
            change={name:float((p.detach()-before[name]).norm()) for name,p in model.named_parameters()}
            print(json.dumps(dict(seed=seed,arm=arm,before_step=step,gradient=grads,displacement=change,
                                  loss={k:float(v.detach()) for k,v in parts.items()}),allow_nan=False),flush=True)
        opt.param_groups[0]['lr']=.002/(1+3*step/schedule)
        opt.zero_grad()
        sum(coeff[k]*v for k,v in parts.items() if coeff[k]).backward()
        opt.step()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('teacher',type=Path)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('--seed',type=int,choices=(0,42),required=True)
    parser.add_argument('--arms',choices=ARMS,nargs='+',required=True)
    parser.add_argument('--end',type=int,required=True)
    parser.add_argument('--interval',type=int,default=256)
    parser.add_argument('--refresh',type=int,default=128)
    parser.add_argument('--archive',action='store_true')
    parser.add_argument('--blob')
    parser.add_argument('--blob-sha')
    parser.add_argument('--fork-arm',action='store_true')
    parser.add_argument('--save-every',type=int,default=0)
    parser.add_argument('--role-batch',type=int,default=96)
    args=parser.parse_args()
    large_batch_arms={'dual_value_detached_large_batch','dual_value_detached_occupancy'}
    assert all((arm in large_batch_arms)==(args.role_batch>96) for arm in args.arms)
    torch.set_num_threads(1)
    with args.teacher.open('rb') as f:
        teacher_sha=hashlib.file_digest(f,'sha256').hexdigest()
    initial=read_checkpoint(args.checkpoint,args.blob,args.blob_sha)
    assert initial['seed']==args.seed and initial['teacher_sha256']==teacher_sha
    assert 0<initial['step']<args.end and args.interval>0 and args.refresh>0 and args.role_batch>0
    teacher=read_profile(args.teacher)
    ref=profile_values(teacher)
    encoder=Encoder()
    target=encoder.targets(teacher,ref)
    if args.blob:
        identity=args.blob_sha
    else:
        with args.checkpoint.open('rb') as f:
            identity=hashlib.file_digest(f,'sha256').hexdigest()
    for arm in args.arms:
        run(args,encoder,teacher,ref,target,arm,initial,identity)


if __name__=='__main__':
    main()
