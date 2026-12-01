"""Belief-producing Negamix B extension. SPDX-License-Identifier: BSL-1.0."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from negamix_b import NegamixB


CUT = 1e-10


@dataclass
class Output:
    policy: torch.Tensor
    value: torch.Tensor | None
    cfv: torch.Tensor | None
    log_belief: torch.Tensor | None
    regret: torch.Tensor | None = None
    average: torch.Tensor | None = None
    magnet: torch.Tensor | None = None
    hidden: torch.Tensor | None = None


class BootstrapNNUE(NegamixB):
    """Reuse the two perspective accumulators and clipped dense trunk."""

    def __init__(self, budget, actions, variant='D', width=64, memory=False, channels=3):
        if variant not in ('A','B','C','D','E','P'):
            raise ValueError('unknown belief ablation')
        super().__init__(budget)
        self.variant,self.actions=variant,actions
        self.channels=channels
        self.deals=channels**2
        self.static_context=False
        self.fixed_strategy_ranges=False
        self.tied_regret=False
        self.dense1=nn.Linear(512 if variant=='P' else 512+2*channels,width)
        self.belief=nn.Linear(width,self.deals) if variant in ('C','D','E') else None
        self.dense2=nn.Linear(width if variant in ('E','P') else width+self.deals,width)
        self.policy=nn.Linear(width,channels*actions)
        self.value=nn.Linear(width,1) if variant!='P' else None
        self.cfv=nn.Linear(width,2*channels*(actions+1)) if variant!='P' else None
        self.regret=nn.Linear(width,channels*actions) if memory else None
        self.average=nn.Linear(width,channels*actions) if memory else None
        self.magnet=nn.Linear(width,channels*actions) if memory and variant!='P' else None
        with torch.no_grad():
            self.policy.bias.fill_(.25)
            if memory:
                for head in (self.regret,self.average,self.magnet):
                    if head is not None:
                        head.weight.zero_()
                        head.bias.zero_()

    def accumulators(self, public):
        return (self.transform(public.indices,public.offsets)+self.transform_bias).clamp(0,1)

    def forward(self, public, ranges=None, exact=None, bags=None):
        bags=self.accumulators(public) if bags is None else bags
        public_features=bags.reshape(-1,512)
        if self.variant=='P':
            first=self.dense1(public_features).clamp(0,1)
        else:
            if self.static_context:
                ranges=torch.full_like(ranges,1/self.channels)
            first=self.dense1(torch.cat((public_features,ranges),dim=1)).clamp(0,1)
        if self.variant in ('E','P'):
            x=self.dense2(first).clamp(0,1)
            log_b=(self.belief(x).masked_fill(~public.valid_deals,-torch.inf).log_softmax(1)
                   if self.belief is not None else None)
        else:
            log_b=(self.belief(first).masked_fill(~public.valid_deals,-torch.inf).log_softmax(1)
                   if self.belief is not None else None)
            if self.variant=='D':
                connected=log_b.exp()
            elif self.variant=='B':
                if exact is None:
                    raise ValueError('oracle variant requires an exact public posterior')
                connected=exact
            else:
                connected=first.new_zeros((len(first),self.deals))
            x=self.dense2(torch.cat((first,connected),dim=1)).clamp(0,1)

        strategy=x
        if self.fixed_strategy_ranges:
            # Reuse the same parameters and public accumulators. Only the
            # auxiliary heads see the live ranges.
            reference=torch.full_like(ranges,1/self.channels)
            public_hidden=self.dense1(torch.cat((public_features,reference),dim=1)).clamp(0,1)
            strategy=self.dense2(public_hidden).clamp(0,1)

        def ranks(head):
            return None if head is None else head(strategy).reshape(-1,self.channels,self.actions)

        raw=ranks(self.policy)
        return Output(raw,self.value(x).ravel() if self.value is not None else None,
                      self.cfv(x).reshape(-1,2,self.channels,self.actions+1) if self.cfv is not None else None,log_b,
                      raw if self.tied_regret else ranks(self.regret),ranks(self.average),ranks(self.magnet),strategy)

    @staticmethod
    def probabilities(scores, legal, cutoff=CUT):
        active=(scores-cutoff).clamp_min(0)*legal[:,None]
        mass=active.sum(-1,keepdim=True)
        uniform=legal.to(scores.dtype)/legal.sum(1,keepdim=True)
        return torch.where(mass>0.,active/mass.clamp_min(1e-300),uniform[:,None])

    def infer(self, public, ranges, exact=None, average=False):
        output=self(public,ranges,exact)
        if average and output.average is None:
            raise ValueError('no average head')
        return self.probabilities(output.average if average else output.policy,public.legal)

    @torch.no_grad()
    def polish_heads(self, game, context, joint, p, memory):
        output=self(game.features,torch.from_numpy(context),
                    torch.from_numpy(joint) if self.variant=='B' else None)
        feature=np.column_stack((output.hidden.numpy(),np.ones(len(context))))
        r,a,m=memory
        heads=[(self.policy,policy_targets(game,p)),(self.regret,game.dense(r)),
               (self.average,game.dense(a))]
        if m is not None:
            heads.append((self.magnet,game.dense(m)))
        target=np.concatenate([x.reshape(len(context),-1) for _,x in heads],axis=1)
        coeff,_,rank,_=np.linalg.lstsq(feature,target,rcond=1e-10)
        index=0
        for head,_ in heads:
            end=index+head.out_features
            head.weight.copy_(torch.from_numpy(coeff[:-1,index:end].T))
            head.bias.copy_(torch.from_numpy(coeff[-1,index:end]))
            index=end
        return int(rank)

    @torch.no_grad()
    def factor_supervised(self, game, p, targets, memory=None):
        """Feasible width certificate using public NNUE tokens and both layers."""
        # Assign policy scores directly, which gives exact structural zeros.
        scores=policy_targets(game,p)
        heads=[(self.policy,scores)]
        if self.value is not None:
            heads.extend(((self.value,targets.value),(self.cfv,targets.cfv)))
        if memory is not None:
            regret,average=memory[:2]
            heads.extend(((self.regret,game.dense(regret)),(self.average,game.dense(average))))
            if len(memory)==3 and self.magnet is not None:
                heads.append((self.magnet,game.dense(memory[2])))
        output=np.column_stack([target.reshape(len(scores),-1) for _,target in heads])
        # Mixed strategic coordinates can span many orders of magnitude.
        # Equilibrate output columns before the rank test, then undo the
        # unit conversion in the output weights. Keep legacy fits unchanged.
        units=(np.maximum(np.max(np.abs(output),axis=0),1e-12)
               if memory is not None and len(memory)==3 else np.ones(output.shape[1]))
        output=output/units
        width=self.dense1.out_features
        # A rank-revealing chart can reduce the width needed by the concatenated
        # targets. Learn each head's linear map in that shared chart.
        mean=output.mean(0)
        u,s,v=np.linalg.svd(output-mean,full_matrices=False)
        rank=int(np.sum(s>1e-13))
        lead=(9 if self.channels==3 else len(scores)) if self.belief is not None else 0
        if lead+rank>width:
            return False
        coordinates=u[:,:rank]*s[:rank]
        scale=np.maximum(np.max(np.abs(coordinates),axis=0),1e-15)/.23
        h=coordinates/scale+.5
        code=np.zeros((len(h),width))
        if lead:
            b=np.log(np.maximum(targets.joint,1e-30))
            bscale=np.full(9,160.)
            code[:,:lead]=.65+b/bscale if self.channels==3 else np.eye(lead)
        code[:,lead:lead+rank]=h
        for param in self.parameters():
            param.zero_()
        path=torch.as_tensor(game.tokens[:,0])
        self.transform.weight[path,:width]=torch.as_tensor(code)
        self.dense1.weight[:,:width]=torch.eye(width,dtype=self.dense1.weight.dtype)
        if lead and self.channels==3:
            self.belief.weight[:, :9]=torch.diag(torch.as_tensor(bscale))
            self.belief.bias.copy_(torch.as_tensor(-.65*bscale))
        elif lead:
            # One knot per public observation, preserving the full 13x13
            # posterior with four fixed-width private-deal logit features.
            self.belief.weight[:,:lead]=torch.as_tensor(b.T)
        self.dense2.weight[:,:width]=torch.eye(width,dtype=self.dense2.weight.dtype)
        if self.variant in ('B','D') and rank:
            # Give the connection nonzero influence while preserving the exact
            # equilibrium on its own public distribution.
            coupling=np.random.default_rng(411).uniform(-.025,.025,(rank,self.deals))
            self.dense2.weight[lead:lead+rank,width:]=torch.as_tensor(coupling)
            self.transform.weight[path,lead:lead+rank]=torch.as_tensor(h-targets.joint@coupling.T)
        factors=(v[:rank]*scale[:,None]).T
        biases=(mean-.5*factors.sum(1))*units
        factors=factors*units[:,None]
        k=0
        for head,_ in heads:
            count=head.out_features
            head.weight[:,lead:lead+rank]=torch.as_tensor(factors[k:k+count])
            head.bias.copy_(torch.as_tensor(biases[k:k+count]))
            k+=count
        return True


def policy_targets(game,p):
    return game.dense(np.where(p>0.,p+CUT,-.03))


@torch.no_grad()
def rollout(game,net,average=False,root_average=False):
    if net.variant=='P':
        p=public_policy(game,net(game.features),average,root_average)
        reach=game.inputs(p)
        return p,reach,game.feature_ranges(reach),game.posterior(reach)[0]
    reach=np.ones((len(game.seat),2,game.channels))
    dense=np.zeros((len(game.seat),game.channels,game.width))
    inputs=np.zeros((len(game.seat),2*game.channels))
    predicted=np.zeros((len(game.seat),game.channels**2))
    bags=net.accumulators(game.features).reshape(-1,512)
    for group, public, transition in zip(game.levels,game.layer_features,game.layer_transitions):
        valid,prev,action,seat=transition
        reach[valid]=reach[prev]
        reach[valid,seat]*=dense[prev,:,action]
        inputs[group]=game.feature_ranges(reach[group])
        exact=None
        if net.variant=='B':
            # Oracle-only ablation. Learned deployment never calls posterior.
            exact=torch.from_numpy(game.posterior(reach)[0][group])
        output=net(public,torch.from_numpy(inputs[group]),exact,bags[group])
        scores=output.average if average else output.policy
        if average and root_average:
            # The root codec stores square roots of realization mass.
            scores=scores.clamp_min(0.).square()
            dense[group]=net.probabilities(scores,public.legal,cutoff=0.).numpy()
        else:
            dense[group]=net.probabilities(scores,public.legal).numpy()
        if output.log_belief is not None:
            predicted[group]=output.log_belief.exp().numpy()
    return game.rows(dense),reach,inputs,predicted


def public_policy(game,out,average=False,root_average=False):
    scores=out.average if average else out.policy
    if average and root_average:
        scores=scores.clamp_min(0.).square()
        return game.rows(BootstrapNNUE.probabilities(scores,game.features.legal,cutoff=0.).numpy())
    return game.rows(BootstrapNNUE.probabilities(scores,game.features.legal).numpy())
