# SPDX-License-Identifier: BSL-1.0
"""Compare matched Mia policy fits by public reach and shared-trunk gradients."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch

from audit_mia_calibration import (
    entry_reaches, expected_sum, measures, occupancy_weights, read_checkpoint, terms,
)
from mia import PROBABILITIES, profile_values
from mia_nnue import Encoder, deployment_outputs, read_profile
from mia_nnue_audit import exploit
from mia_value_phase_a import network
from negamix_nnue import distribution_kl


def reach_report(encoder,model,target,teacher,public,weights,meta):
    entry=entry_reaches(teacher)
    row_reach=public.new_tensor([entry[key] for key,_,_ in encoder.rows])
    reach=torch.zeros_like(target.pw)
    roller=encoder.roller_indices
    receiver=encoder.receiver_indices
    reach[roller,0]=row_reach[roller,None]*public[roller,None]*torch.as_tensor(PROBABILITIES)
    reach[receiver,1,0]=row_reach[receiver]*public[receiver]
    tiers={'zero':reach==0.,'positive_le_1e-6':(reach>0.) & (reach<=1.e-6),
           '1e-6_to_1e-3':(reach>1.e-6) & (reach<=1.e-3),
           '1e-3_to_1e-1':(reach>1.e-3) & (reach<=.1),'above_1e-1':reach>.1}
    for context,out in deployment_outputs(encoder,model,target,include_learned=False).items():
        prediction=out['policy']
        baseline=exploit(encoder,prediction)
        kl=distribution_kl(target.policy,prediction)
        tv=.5*(target.policy-prediction).abs().sum(-1)
        print(json.dumps(dict(meta,context=context,exploitability_mbb=baseline,
                              exact_weighted_policy_kl=float(expected_sum(kl*weights,encoder)
                                                            /expected_sum(weights,encoder))),
                         allow_nan=False))
        for name,mask in tiers.items():
            eligible=mask & (target.pw>0)
            if not eligible.any():
                continue
            replaced=torch.where(eligible[...,None],target.policy,prediction)
            row=dict(meta,context=context,tier=name,count=int(eligible.sum()),
                     mean_tv=float(tv[eligible].mean()),maximum_tv=float(tv[eligible].max()),
                     policy_kl=float(kl[eligible].mean()),objective_weight=float(weights[eligible].sum()),
                     exploitability_mbb=baseline,gain_mbb=baseline-exploit(encoder,replaced))
            print(json.dumps(row,allow_nan=False))


def gradient_report(encoder,model,target,out,weights,meta):
    params=(model.transform.weight,model.transform_bias,model.shared.weight,model.shared.bias,
            model.strategic.weight,model.strategic.bias)
    alt=encoder.beliefs(encoder.decode(out['teacher']['policy']))
    for batch in (96,384):
        rng=torch.Generator().manual_seed(7401)
        policy_grads=[]
        cosines=[]
        norms=[]
        for _ in range(12):
            ids=torch.cat([rows[torch.randint(len(rows),(batch,),generator=rng)]
                           for rows in (encoder.roller_indices,encoder.receiver_indices)])
            losses=terms(model,encoder,ids,target,alt,None,weights,1.,
                         float(expected_sum(weights,encoder))*batch)
            policy,value=(torch.cat([g.flatten() for g in torch.autograd.grad(
                weight*losses[head],params,retain_graph=head=='policy')])
                          for head,weight in (('policy',meta['policy_coefficient']),('value',meta['value_weight'])))
            policy_grads.append(policy)
            norm_p,norm_v=policy.norm(),value.norm()
            norms.append((float(norm_p),float(norm_v)))
            cosines.append(float((policy@value)/(norm_p*norm_v)))
        gradients=torch.stack(policy_grads)
        mean=gradients.mean(0)
        variance=float((gradients-mean).square().sum()/(len(gradients)-1))
        print(json.dumps(dict(meta,role_batch=batch,replicates=len(gradients),
                              policy_gradient_variance=variance,
                              relative_policy_gradient_variance=variance/float(mean.square().sum()),
                              mean_policy_norm=statistics.mean(p for p,_ in norms),
                              mean_candidate_value_norm=statistics.mean(v for _,v in norms),
                              median_candidate_cosine=statistics.median(cosines),
                              active_value_trunk_norm=0.),allow_nan=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('teacher',type=Path)
    parser.add_argument('--blob',required=True)
    parser.add_argument('--sha256',required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    state=read_checkpoint(None,args.blob,args.sha256)
    with args.teacher.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==state['teacher_sha256']
    teacher=read_profile(args.teacher)
    encoder=Encoder()
    target=encoder.targets(teacher,profile_values(teacher))
    model=network(encoder,state['width'],state['seed'])
    model.load_state_dict(state['model'])
    public,weights=measures(encoder,teacher,target)
    if state['arm']=='dual_value_detached_occupancy':
        weights=occupancy_weights(encoder,teacher,weights)
    meta={k:state[k] for k in ('seed','arm','step','policy_coefficient','value_weight')}
    meta['checkpoint_sha256']=args.sha256
    output=deployment_outputs(encoder,model,target,include_learned=False)
    reach_report(encoder,model,target,teacher,public,weights,meta)
    gradient_report(encoder,model,target,output,weights,meta)


if __name__=='__main__':
    main()
