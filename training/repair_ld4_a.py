# SPDX-License-Identifier: BSL-1.0
"""Checkpointed LD4 Phase A range-transfer controls and independent dice audit."""

import argparse
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import huber_loss

from calibration_neural import resume_metadata
from calibration_state import CONTEXTS, WINDOW, window_result, write
from ld4_reference import enumerate_reference
from ld6_reference import payoff, security
from ld6_verify import from_generic
from logspace import log_inputs, log_posterior, log_ranges, safe_log
from negamix_nnue import distribution_kl
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment, action_values, deployed_policy_log, snapshot_targets

OBS = 1
PATH = (0,)
TARGET = .001
START_SHA = 'cdd08ca5ad825eb5e2b4e3b05481a138aabb2cf333d39216175362e5dc3096ec'
TEACHER_SHA = '1336a3058e235ae3d8574461a563c745f001fa109f5f2041c638349af6d70cbc'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Ref:
    """Independent zero-based bid coordinates and full-tree sequence-form BRs."""

    def __init__(self, game):
        self.game = game
        self.independent = enumerate_reference()
        self.payoff = payoff(self.independent)
        reverse = {tuple(key):i for i,key in enumerate(game.game.groups)}
        self.rows = {tuple(bid-1 for bid in path):np.array([reverse[obs,d] for d in range(4)])
                     for obs,path in enumerate(game.rules.public)}
        assert tuple(self.rows[PATH]) == tuple(np.flatnonzero(game.row_obs==OBS))
        self.sequence_rows = [[self.rows[path][die] for path,die in table.keys]
                              for table in self.independent.seats]

    def evaluate(self, p):
        x,y = from_generic(self.independent,self.sequence_rows,p)
        b0,b1,half = security(self.independent,self.payoff,x,y)
        return [b0,b1],max(0.,half)

    def reach(self, p, path):
        reaches = np.ones((2,4))
        for i,bid in enumerate(path):
            previous = path[:i]
            first = previous[-1]+1 if previous else 0
            reaches[i%2] *= p[self.rows[previous],bid-first]
        return reaches

    def audit_posterior(self, p, path=PATH):
        obs = self.game.rules.observations[tuple(bid+1 for bid in path)]
        reach = self.reach(p,path)
        prior = np.full((4,4),1/16)
        absolute = reach[0,:,None]*reach[1,None,:]*prior
        mass = float(absolute.sum())
        joint = absolute/mass if mass>0 else np.zeros((4,4))
        ranges = np.divide(reach,reach.sum(axis=1,keepdims=True),out=np.zeros_like(reach),
                           where=reach.sum(axis=1,keepdims=True)>0)
        np.testing.assert_array_equal(self.game.chance[obs],prior)
        c0,c1 = self.game.chance_factors
        np.testing.assert_array_equal(c0[obs,:,None]*c1[obs,None,:],prior)
        many = log_inputs(self.game,safe_log(p))
        got_ranges,defined = log_ranges(self.game,many)
        got_joint,log_mass,_ = log_posterior(self.game,many)
        np.testing.assert_allclose(np.exp(many[obs]),reach,atol=2e-15,rtol=0.)
        np.testing.assert_allclose(np.exp(got_ranges[obs]),ranges,atol=2e-15,rtol=0.)
        np.testing.assert_array_equal(defined[obs],reach.sum(axis=1)>0)
        np.testing.assert_allclose(got_joint[obs],joint,atol=2e-15,rtol=0.)
        np.testing.assert_allclose(np.exp(log_mass[obs]),mass,atol=2e-15,rtol=0.)
        return dict(reach=reach, ranges=ranges, joint=joint, mass=mass, defined=defined[obs])

    def continuations(self,p,path=PATH):
        hand = np.arange(4)

        def actions(history):
            return list(range(history[-1]+1 if history else 0,8))+([8] if history else [])

        def branch(history,move):
            if move!=8:
                return continuation(history+(move,))
            count,face = divmod(history[-1],4)
            match = ((hand==face)|(hand==3)).astype(int)
            truth = match[:,None]+match[None,:]>=count+1
            sign = 1 if len(history)%2 else -1
            return np.where(truth,sign,-sign).astype(float)

        @lru_cache(None)
        def continuation(history):
            vals = np.stack([branch(history,a) for a in actions(history)],axis=-1)
            rows = p[self.rows[history],:vals.shape[-1]]
            mix = rows[:,None,:] if len(history)%2==0 else rows[None,:,:]
            return (vals*mix).sum(axis=-1)

        return np.stack([branch(path,a) for a in actions(path)],axis=-1)


def action_data(posterior, terminal):
    r0,r1 = posterior['ranges']
    # The challenger acts at observation 1. Its counterfactual mass is summed
    # over the bidder's reach, weighted by the joint chance probability.
    q = -np.einsum('iab,i->ab',terminal,r0)
    cf_mass = posterior['reach'][0].sum()/16
    return q, q*cf_mass, cf_mass


def value_data(ranges, terminal, response):
    matrix = (terminal*response[None,:,:]).sum(axis=-1)
    return np.stack((matrix@ranges[1],-ranges[0]@matrix))


@torch.no_grad()
def deployment(run, snapshot, oracle):
    game,net,setup=run.game,run.playing,run.setup
    _,raw = deployed_policy_log(game,net,'learned',setup,values=snapshot.action_values)
    self_q = action_values(game,np.exp(raw['log_policy_rows']))
    result = {}
    ranges = torch.from_numpy(snapshot.ranges)
    for k,mode,q in zip(CONTEXTS,('snapshot','own','learned'),(snapshot.action_values,self_q,self_q)):
        p,out = deployed_policy_log(game,net,mode,setup,ranges,values=q)
        responses,ex = oracle.evaluate(p)
        assert abs(ex-run.backend.exploit(p))<2e-13,(k,ex)
        result[k]=(p,np.exp(out['log_policy_rows']),responses,ex)
    return result,self_q


def counterfactual_check(run,oracle,prefix,continuation,expected):
    hybrid=continuation.copy()
    hybrid[oracle.rows[()]]=prefix[oracle.rows[()]]
    q,valid=action_values(run.game,hybrid)
    assert valid[oracle.rows[PATH]].all()
    np.testing.assert_allclose(q[oracle.rows[PATH]],expected,atol=4e-15,rtol=0.)


def plain(record):
    if isinstance(record,np.ndarray):
        return record.tolist()
    if isinstance(record,np.generic):
        return record.item()
    raise TypeError(type(record))


def load_run(root, parent):
    with (root/'start.pt.gz').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==START_SHA
    with (root/'teacher.npz').open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==TEACHER_SHA
    cfg=Experiment('ld4',0,'sparse',128,adam='persistent')
    run,setup=make_run('ld4',0,(256,64),'negamix','equal',cfg)
    run.setup=run.fitter.setup=replace(setup,phase='A',freeze_teacher=True)
    data=run.restore(parent)
    resume_metadata(run,data['progress'])
    assert run.rounds==265 and run.fitter.full is not None
    with np.load(root/'teacher.npz',allow_pickle=False) as t:
        np.testing.assert_array_equal(run.state[2],t['deployed'])
        np.testing.assert_allclose(run.snapshot_policy(),t['deployed'],atol=3e-16,rtol=0.)
    run.snapshot=snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
    run.last_deployed=None
    return run,data['progress']


def make_audit(run, oracle):
    snap = run.snapshot
    baseline,self_q = deployment(run,snap,oracle)
    goal=[.47100557143755006,13.349214936831965,.47127208175984026]
    np.testing.assert_allclose([1000*baseline[k][3] for k in CONTEXTS],goal,rtol=0.,atol=2e-10)
    teacher=oracle.audit_posterior(snap.sigma)
    own=oracle.audit_posterior(baseline['autonomous_own'][0])
    np.testing.assert_allclose(snap.ranges[OBS],teacher['ranges'],rtol=0.,atol=2e-15)
    terminal=oracle.continuations(snap.sigma)
    rows=oracle.rows[PATH]
    unperturbed=oracle.continuations(snap.policy_target)
    q,cf,cf_mass=action_data(teacher,terminal)
    qo,cfo,own_mass=action_data(own,terminal)
    for p,r in ((snap.sigma,q),(baseline['autonomous_own'][0],qo)):
        counterfactual_check(run,oracle,p,snap.sigma,r)
    np.testing.assert_allclose(q*cf_mass,cf,rtol=0.,atol=2e-15)
    no_tremble=oracle.audit_posterior(snap.policy_target)
    qa,_,_=action_data(no_tremble,unperturbed)
    np.testing.assert_allclose(qa,snap.action_values[0][rows],rtol=0.,atol=3e-13)
    v=value_data(teacher['ranges'],terminal,snap.sigma[rows])
    np.testing.assert_allclose(v,snap.values[OBS],rtol=0.,atol=3e-13)
    # Force genuinely impossible and partially supported public reach.
    other=snap.sigma.copy()
    root_rows=oracle.rows[()]
    other[root_rows[0],1]+=other[root_rows[0],0]
    other[root_rows[0],0]=0.
    partial=oracle.audit_posterior(other)
    assert np.all(partial['joint'][0]==0.) and partial['mass']>0.
    other[root_rows,1]+=other[root_rows,0]
    other[root_rows,0]=0.
    impossible=oracle.audit_posterior(other)
    assert impossible['mass']==0. and not impossible['defined'][0] and impossible['defined'][1]
    # Greedy response under the archived own ranges, keeping all descendants
    # at the frozen perturbed teacher. Preserve teacher's mass over exact ties.
    optimal=qo>=qo.max(axis=-1,keepdims=True)-1e-14
    filtered=np.where(optimal,snap.policy_target[rows],0.)
    total=filtered.sum(axis=-1,keepdims=True)
    greedy=np.divide(filtered,total,out=optimal/optimal.sum(axis=-1,keepdims=True),where=total>0.)
    exp=np.exp((qo-qo.max(axis=-1,keepdims=True))/run.setup.tau)
    greedy_play=(1-run.setup.tremble)*greedy+run.setup.tremble*exp/exp.sum(axis=-1,keepdims=True)
    frozen_value=value_data(own['ranges'],terminal,snap.sigma[rows])
    greedy_value=value_data(own['ranges'],terminal,greedy_play)
    grafts = {}
    for context,(strategy,_,_,_) in baseline.items():
        local = {}
        for label,local_rows in (('teacher',snap.sigma[rows]),('C_greedy',greedy_play)):
            graft = strategy.copy()
            graft[rows] = local_rows
            local[label] = oracle.evaluate(graft)[1]*1000
        grafts[context] = local
    diagnostic=dict(teacher=teacher,own=own,partial_zero=partial,impossible=impossible,
                    fixed_observation_grafts_milli=grafts,
                    bid_ids=[0],legal_ids=list(range(1,9)),chance=run.game.chance[OBS],
                    teacher_continuation_values_by_hand_pair_and_move=terminal,
                    teacher_continuation=dict(q=q,cfv=cf,cf_mass=cf_mass,values=v),
                    own_continuation=dict(q=qo,cfv=cfo,cf_mass=own_mass,
                                          values_frozen_at_observation=frozen_value,
                                          values_after_greedy=greedy_value),
                    own_C_policy_target=greedy,teacher_policy_target=snap.policy_target[rows],
                    quantal_teacher_q=snap.action_values[0][rows],quantal_self_q=self_q[0][rows],
                    deployment={k:dict(exploitability_native=item[3],br=item[2],
                                       policy=item[0][rows],raw_policy=item[1][rows])
                                for k,item in baseline.items()},
                    posterior_tv=.5*float(np.abs(teacher['joint']-own['joint']).sum()))
    return baseline,diagnostic,terminal


class RoutedLoss:
    def __init__(self,run,audit,arm,tensors):
        self.base=run.fitter.losses
        self.run=run
        self.tensors=tensors
        self.features=run.game.features.subset(np.array([OBS]))
        self.ranges=torch.from_numpy(audit['own']['ranges'][None])
        self.policy=torch.from_numpy(audit['own_C_policy_target'] if arm=='C' else
                                     audit['teacher_policy_target'])
        self.value=torch.from_numpy(audit['own_continuation']['values_after_greedy'] if arm=='C' else
                                    audit['teacher_continuation']['values'])
        self.pden=float(tensors['policy_weight'].sum())
        self.vden=float(tensors['value_weight'].sum())
        self.pmask=tensors['policy_weight'][OBS,1]
        self.vmask=tensors['value_weight'][OBS]
        self.delta=run.fitter.objective.huber_delta

    def extra(self):
        t=self.tensors
        compat=t['compatibility']
        if isinstance(compat,tuple):
            compat=tuple(x[OBS:OBS+1] for x in compat)
        else:
            compat=compat[OBS:OBS+1]
        out=self.run.playing(self.features,compat,t['type_mask'][OBS:OBS+1],
                             t['legal'][OBS:OBS+1],self.ranges,need_joint=False)
        policy=(distribution_kl(self.policy,out['policy'][0,1])*self.pmask).sum()/self.pden
        value=(huber_loss(out['values'][0],self.value,reduction='none',delta=self.delta)*self.vmask).sum()/self.vden
        return policy,value

    def __call__(self,tensors):
        total,terms,out=self.base(tensors)
        p,v=self.extra()
        return total+p+v,dict(terms,extra_policy=p,extra_value=v),out

    def gradient(self):
        model=self.run.playing
        params=(model.transform.weight,model.transform_bias,model.shared.weight,model.shared.bias,
                model.strategic.weight,model.strategic.bias)
        base,terms,_=self.base(self.tensors)
        pt,vt=self.extra()
        objects=dict(base=base,base_policy=terms['policy'],base_value=terms['value'],
                     base_belief=terms['belief'],extra_policy=pt,extra_value=vt,extra=pt+vt)
        grads={}
        for k,t in objects.items():
            raw=torch.autograd.grad(t,params,retain_graph=True,allow_unused=True)
            grads[k]=torch.cat([x.flatten() if x is not None else torch.zeros_like(p).flatten()
                                for x,p in zip(raw,params)])
        norms={k:float(v.norm()) for k,v in grads.items()}
        cos={}
        for a,b in (('base','extra'),('base_policy','extra_policy'),('base_value','extra_value'),
                    ('base_belief','extra'),('extra_policy','extra_value')):
            denom=norms[a]*norms[b]
            cos[a+'/'+b]=float((grads[a]@grads[b])/denom) if denom else None
        return dict(loss={k:float(v.detach()) for k,v in objects.items()},norm=norms,cosine=cos,
                    full_policy_denominator=self.pden,full_value_denominator=self.vden,
                    extra_policy_rows=int(self.pmask.sum()),extra_value_rows=int(self.vmask.sum()),
                    extra_policy_fraction=float(self.pmask.sum())/self.pden,
                    extra_value_fraction=float(self.vmask.sum())/self.vden)


def measure(run,oracle,baseline,terminal):
    deployed,_=deployment(run,run.snapshot,oracle)
    rowid=oracle.rows[PATH]
    complement=run.game.row_obs!=OBS
    own=oracle.audit_posterior(deployed['autonomous_own'][0])
    q,cf,cf_mass=action_data(own,terminal)
    probe={}
    for key,(p,raw,responses,ex) in deployed.items():
        responsibility=deployed['teacher_conditioned'][1][rowid]
        anchor=run.snapshot.sigma
        hybrid=p.copy()
        hybrid[rowid]=anchor[rowid]
        _,rest=oracle.evaluate(hybrid)
        changes=.5*np.abs(p-baseline[key][0]).sum(-1)
        gain=(q.max(axis=-1)-(p[rowid]*q).sum(axis=-1))
        probe[key]=dict(exploitability_native=ex,br=responses,
                        observation_policy=p[rowid],observation_raw_policy=raw[rowid],
                        observation_tv_to_teacher_target=.5*np.abs(
                            raw[rowid]-run.snapshot.policy_target[rowid]).sum(axis=1),
                        observation_belief_input_sensitivity_tv=.5*np.abs(
                            raw[rowid]-responsibility).sum(axis=1),
                        observation_conditional_regret=gain,
                        observation_counterfactual_regret=gain*cf_mass,
                        others_anchored_exploitability_native=rest,
                        other_policy_tv_mean=float(changes[complement].mean()),
                        other_policy_tv_max=float(changes[complement].max()))
    return dict({k:deployed[k][3] for k in CONTEXTS},contexts=probe,own_posterior=own,
                own_conditional_action_values=q,own_counterfactual_action_values=cf)


def json_write(path,obj):
    data=json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False,indent=2)
    temp=path.with_suffix('.tmp')
    temp.write_text(data+'\n')
    temp.replace(path)


def run_train(root,arm,limit,replay=None):
    run,original=load_run(root,root/'start.pt.gz')
    oracle=Ref(run.game)
    baseline,audit,terminal=make_audit(run,oracle)
    if arm=='audit':
        json_write(root/'belief-audit.json',audit)
        print('audit passed',audit['posterior_tv'])
        return
    folder=root/arm
    folder.mkdir(exist_ok=True)
    records=[json.loads(path.read_bytes()) for path in sorted(folder.glob('fit-*.json'))]
    if records:
        last=records[-1]
        parent=folder/last['checkpoint']
        assert hashlib.sha256(parent.read_bytes()).hexdigest()==last['sha256']
        run,point=load_run(root,parent)
        assert point['arm']==arm and point['fit']==last['fit']
        measured=measure(run,oracle,baseline,terminal)
        np.testing.assert_allclose([last[k] for k in CONTEXTS],
                                   [measured[k] for k in CONTEXTS],atol=2e-13,rtol=0.)
        if replay:
            assert window_result(records,CONTEXTS,TARGET)['passed']
            json_write(root/f'replay-{arm}.json',dict(checkpoint_sha256=last['sha256'],fit=last['fit'],
                       seed=0,exact={k:measured[k] for k in CONTEXTS},
                       max_difference=max(abs(last[k]-measured[k]) for k in CONTEXTS),
                       window=window_result(records,CONTEXTS,TARGET)))
            return
    assert not replay
    tensors=run.snapshot.tensors(run.game)
    # A operates directly on the archived loss. Its measured update uses the
    # identical 17-clock increment with 64 full plus 64 sparse Adam steps.
    extra=None if arm=='A' else RoutedLoss(run,audit,arm,tensors)
    gradient_start=(extra.gradient() if extra is not None and not records else None)
    if gradient_start:
        json_write(folder/'gradient-start.json',gradient_start)
    for fit in range(len(records)+1,limit+1):
        begin=perf_counter()
        if extra is not None:
            run.fitter.losses=extra
        try:
            run.update()
        finally:
            if extra is not None:
                run.fitter.losses=extra.base
        result=measure(run,oracle,baseline,terminal)
        score=max(result[k] for k in CONTEXTS)
        point=dict(result,seed=0,arm=arm,fit=fit,adam_steps=run.fitter.adam_steps,
                   proposal_adam_steps=run.adam_steps,rounds=run.rounds,
                   seconds=run.elapsed+perf_counter()-run.started,fit_seconds=run.fitter.seconds,
                   training_passes=run.training_passes,training_seconds=run.training_seconds,
                   elapsed_s=perf_counter()-begin,added_adam_steps=run.fitter.adam_steps-original['adam_steps'],
                   public_examples=(256+(arm!='A'))*128*fit)
        if fit==limit or window_result([*records,point],CONTEXTS,TARGET)['passed']:
            if extra is not None:
                json_write(folder/f'gradient-{fit:03}.json',extra.gradient())
        name=f'check-{fit:03}.pt.gz'
        run.save(folder/name, point)
        point.update(checkpoint=name,sha256=hashlib.sha256((folder/name).read_bytes()).hexdigest())
        json_write(folder/f'fit-{fit:03}.json',point)
        records.append(point)
        print(arm,fit, [round(1000*point[k],6) for k in CONTEXTS],flush=True)
        if window_result(records,CONTEXTS,TARGET)['passed']:
            break
    last=records[-1]
    recent=records[-WINDOW:]
    report=dict(arm=arm,fit=last['fit'],checkpoint=last['checkpoint'],sha256=last['sha256'],
                endpoint={k:1000*last[k] for k in CONTEXTS},
                observed_max={k:1000*max(f[k] for f in recent) for k in CONTEXTS},
                observed_median={k:1000*median(f[k] for f in recent) for k in CONTEXTS},
                added_adam_steps=last['added_adam_steps'],examples=last['public_examples'],
                strategic_rounds_added=last['rounds']-original['rounds'],
                schedule_rounds=run.schedule_rounds,
                elapsed_fit_eval_seconds=sum(f['elapsed_s'] for f in records),
                gate=window_result(records,CONTEXTS,TARGET))
    json_write(folder/'summary.json',report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('arm',choices=('audit','A','B','C'))
    parser.add_argument('--fits',type=int,default=8)
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    run_train(args.work,args.arm,args.fits,args.replay)


if __name__=='__main__':
    main()
