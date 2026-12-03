"""Zero-lookahead policy fitting for standard Leduc. SPDX-License-Identifier: BSL-1.0."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
from scipy.linalg import lstsq
import torch
from torch import nn

from standard_leduc_spectral import behavior, solve
from strategic_acceleration import GameChart


class Features:
    """Encode observed public actions and board events, with optional beliefs."""
    def __init__(self, chart):
        self.chart = chart
        game = chart.game
        self.static, self.paths = self.encode_public(game)
        self.mask = chart.legal_tree[game.ids,0,:3]
        self.mask = np.broadcast_to(self.mask,(len(game.ids),3)).copy()

    @staticmethod
    def encode_public(game, rank_count=3):
        paths = [()] * game.N
        slots = 3 + rank_count
        for parent, kids in enumerate(game.ch):
            for a,k in enumerate(kids):
                token = a+3 if game.owner[parent]==-2 else a
                paths[k] = (*paths[parent],token)
        depth = max(map(len,paths))
        static = np.zeros((game.N,depth*slots+2))
        for h,path in enumerate(paths):
            static[h,slots*np.arange(len(path),dtype=int)+np.array(path,dtype=int)] = 1.
            owner = game.owner[h]
            if owner>=0:
                static[h,-2+owner] = 1.
        return static, paths

    def input(self, ids, reach, beliefs):
        if not beliefs:
            return self.static[ids]
        # Reach includes each seat's own action history. Card feasibility is
        # restored by multiplying through the physical six-card chance table.
        reach = reach[ids]
        sums = reach.sum(axis=-1,keepdims=True)
        ranges = np.divide(reach,sums,out=np.full_like(reach,1/3),where=sums>0.)
        joint = self.chart.deck[ids]*ranges[:,0,:,None]*ranges[:,1,None,:]
        total = joint.sum(axis=(1,2),keepdims=True)
        fallback = self.chart.deck[ids]/self.chart.deck[ids].sum(axis=(1,2),keepdims=True)
        joint = np.divide(joint,total,out=fallback.copy(),where=total>0.)
        return np.concatenate((self.static[ids],joint.reshape(len(ids),9)),axis=1)

    def rollout(self, infer, beliefs):
        game = self.chart.game
        reach = np.zeros((game.N,2,3))
        reach[0] = 1.
        policy = np.zeros_like(self.chart.neutral_tree)
        level = np.array([len(p) for p in self.paths])
        for depth in range(level.max()+1):
            histories = np.flatnonzero(level==depth)
            actors = histories[np.asarray(game.owner)[histories]>=0]
            if len(actors):
                legal = np.arange(3)[None,:]<np.array([len(game.ch[h]) for h in actors])[:,None]
                p = infer(self.input(actors,reach,beliefs),legal)
                policy[actors,:,:3] = p
            for parent in histories:
                seat = game.owner[parent]
                for a, child in enumerate(game.ch[parent]):
                    reach[child] = reach[parent]
                    if seat>=0:
                        reach[child,seat] *= policy[parent,:,a]
        return policy,self.input(game.ids,reach,beliefs),reach


class WidthNet(nn.Module):
    """Two width-256 perspective accumulators and two controlled hidden layers."""
    def __init__(self,n,width):
        super().__init__()
        self.transformer = nn.Linear(n+1,256)
        self.h1 = nn.Linear(512,width)
        self.h2 = nn.Linear(width,width)
        self.head = nn.Linear(width,9)

    def forward(self,x):
        side = torch.stack((torch.zeros_like(x[:,:1]),torch.ones_like(x[:,:1])),dim=1)
        features = torch.cat((x[:,None,:].expand(-1,2,-1),side),dim=-1)
        h = self.transformer(features).clamp(0.,1.).flatten(1)
        return self.head(self.h2(self.h1(h).clamp(0.,1.)).clamp(0.,1.)).reshape(-1,3,3)


class SharedFeatureNet(nn.Module):
    """A fixed random ReLU transform with an analytically fitted neural readout."""
    def __init__(self,n,width,seed):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.register_buffer('W',torch.from_numpy(rng.normal(size=(n,width))))
        self.register_buffer('b',torch.from_numpy(rng.normal(size=width)))
        self.head = nn.Linear(width,9,dtype=torch.float64)

    def features(self,x):
        return torch.relu(x @ self.W+self.b)

    def forward(self,x):
        return self.head(self.features(x)).reshape(-1,3,3)


def probabilities(raw,mask,readout):
    legal = mask[:,None,:]
    if readout=='softmax':
        return raw.masked_fill(~legal,-torch.inf).softmax(-1)
    positive = (raw.square() if readout=='square' else raw.clamp_min(0.)).masked_fill(~legal,0.)
    total = positive.sum(-1,keepdims=True)
    uniform = legal.to(raw.dtype)/legal.sum(-1,keepdims=True)
    return torch.where(total>0.,positive/total.clamp_min(1e-50 if raw.dtype==torch.float64 else 1e-30),uniform)


def predictor(net,readout):
    dtype = next(net.parameters()).dtype
    @torch.no_grad()
    def infer(x,mask):
        return probabilities(net(torch.as_tensor(x,dtype=dtype)),torch.as_tensor(mask),readout).numpy()
    return infer


def teacher_data(feat):
    chart = feat.chart
    game = chart.game
    plans = solve(game)
    target = behavior(game,plans,chart.neutral_tree)
    # The original LP can leave an acting player's own realization mass at zero.
    # Choose the existing deterministic uniform completion for those rows.
    p = target[game.ids,:,:3]
    table = {tuple(x):row for x,row in zip(feat.static[game.ids],p)}

    def assign(x,mask):
        return np.array([table[tuple(row[:feat.static.shape[1]])] for row in x])
    teacher,x,reach = feat.rollout(assign,True)
    own = reach[game.ids,np.asarray(game.owner)[game.ids]]
    joint = chart.deck[game.ids]*reach[game.ids,0,:,None]*reach[game.ids,1,None,:]
    actor_joint = np.where(np.asarray(game.owner)[game.ids,None]==0,joint.sum(2),joint.sum(1))
    return teacher,x,own,actor_joint


def metrics(feat,teacher,x,own,path_weight,infer,beliefs):
    chart = feat.chart
    game = chart.game
    ids = game.ids
    before = perf_counter()
    fixed = np.zeros_like(teacher)
    fixed[ids,:,:3] = infer(x,feat.mask)
    actual,_,_ = feat.rollout(infer,beliefs)
    report = {}
    np.testing.assert_allclose(actual[ids].sum(axis=-1),1.,rtol=0,atol=2e-7)
    for name,p in [('fixed',fixed),('rollout',actual)]:
        tv = np.abs(p[ids]-teacher[ids]).sum(-1)/2.
        target_plans = chart.realization(teacher[ids].reshape(chart.neutral.shape))
        plans = chart.realization(p[ids].reshape(chart.neutral.shape))
        err = max(np.max(abs(a-b)) for a,b in zip(plans,target_plans))
        peak = np.unravel_index(tv.argmax(),tv.shape)
        report[name] = dict(exploit_micro_bb=1e6*chart.exploit(plans),
                            tv_mean=float(tv.mean()),tv_max=float(tv.max()),
                            target_own_reach_weighted_tv=float(np.sum(tv*own)/own.sum()),
                            positive_joint_reach_tv=float(tv[path_weight>1e-12].mean()),
                            zero_joint_reach_tv=float(tv[path_weight<=1e-12].mean()),
                            max_realization_error=float(err),
                            worst_history=list(feat.paths[ids[peak[0]]]),
                            worst_private_rank=int(peak[1]))
    report['fixed_to_rollout_tv'] = float(.5*np.abs(fixed[ids]-actual[ids]).sum(-1).mean())
    report['evaluation_seconds'] = perf_counter()-before
    return report


def fit_width(feat,teacher,inputs,own,weights,width,precision,beliefs,readout,loss_name,adam,lbfgs,seed):
    torch.manual_seed(seed)
    dtype = torch.float64 if precision=='fp64' else torch.float32
    x = inputs if beliefs else inputs[:,:feat.static.shape[1]]
    net = WidthNet(x.shape[1],width).to(dtype)
    if readout!='softmax':
        with torch.no_grad():
            net.head.bias.fill_(1/3)
    target = torch.as_tensor(teacher[feat.chart.game.ids,:,:3],dtype=dtype)
    xx = torch.as_tensor(x,dtype=dtype)
    mask = torch.as_tensor(feat.mask)
    reach = torch.as_tensor(own,dtype=dtype)
    checkpoints = []
    calls = 0

    def closure(opt):
        nonlocal calls
        opt.zero_grad(set_to_none=True)
        calls += 1
        raw = net(xx)
        if loss_name=='ce':
            logp = raw.masked_fill(~mask[:,None,:],-torch.inf).log_softmax(-1)
            loss = -(target*logp.masked_fill(~mask[:,None,:],0.)).sum(-1).mean()
        else:
            p = probabilities(raw,mask,readout)
            squared = ((p-target)**2).sum(-1)
            loss = ((squared*reach).sum()/reach.sum() if loss_name=='realization' else squared.mean())
        loss.backward()
        return loss

    train_seconds = 0.
    for name,steps in [('adam',adam),('lbfgs',lbfgs)]:
        if not steps:
            continue
        if name=='adam':
            opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=0.)
            chunk = 256
        else:
            opt = torch.optim.LBFGS(net.parameters(),max_iter=50,max_eval=65,history_size=25,
                                   line_search_fn='strong_wolfe',tolerance_grad=1e-13,
                                   tolerance_change=1e-15)
            chunk = 50
        losses = []
        for start in range(0,steps,chunk):
            now = perf_counter()
            count = calls
            if name=='adam':
                for _ in range(min(chunk,steps-start)):
                    loss = opt.step(lambda: closure(opt))
            else:
                opt.param_groups[0]['max_iter'] = min(chunk,steps-start)
                loss = opt.step(lambda: closure(opt))
            train_seconds += perf_counter()-now
            losses.append(float(loss.detach()))
            diag = metrics(feat,teacher,x,own,weights,predictor(net,readout),beliefs)
            checkpoints.append(dict(stage=name,closures=calls,loss=losses[-1],seconds=train_seconds,**diag))
            if diag['rollout']['exploit_micro_bb']<1 or (name=='lbfgs' and calls-count<=1):
                break
        if checkpoints[-1]['rollout']['exploit_micro_bb']<1:
            break
    return net,dict(width=width,precision=precision,beliefs=beliefs,readout=readout,loss=loss_name,
                    adam_cap=adam,lbfgs_cap=lbfgs,seed=seed,parameters=sum(p.numel() for p in net.parameters()),
                    checkpoints=checkpoints)


def fit_features(feat,teacher,own,weights,width,seed):
    ids = feat.chart.game.ids
    x = feat.static[ids]
    net = SharedFeatureNet(x.shape[1],width,seed)
    t = perf_counter()
    with torch.no_grad():
        m = net.features(torch.from_numpy(x)).numpy()
        m = np.column_stack((m,np.ones(len(m))))
        target = teacher[ids,:,:3].reshape(-1,9)
        coeff,_,rank,s = lstsq(m,target,lapack_driver='gelsd')
        net.head.weight.copy_(torch.from_numpy(coeff[:-1].T))
        net.head.bias.copy_(torch.from_numpy(coeff[-1]))
    train = perf_counter()-t
    score = metrics(feat,teacher,x,own,weights,predictor(net,'positive'),False)
    return net,dict(width=width,seed=seed,rank=int(rank),train_seconds=train,
                    max_abs_linear_residual=float(np.max(abs(m@coeff-target))),
                    input_dim=x.shape[1],count_coefficients=sum(p.numel() for p in net.parameters())+
                    sum(b.numel() for b in net.buffers()),condition=float(s[0]/s[-1]),**score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    chart = GameChart('leduc')
    feat = Features(chart)
    teacher,x,own,weights = teacher_data(feat)
    ids = chart.game.ids
    report = dict(teacher_micro_bb=chart.exploit(chart.realization(
        teacher[ids].reshape(chart.neutral.shape)))*1e6,
        histories=len(ids),tree_nodes=chart.game.N,zero_own_reach=int((own==0).sum()),
        policy_floor={},screen=[],analytic=[])
    for floor in (1e-7,1e-8,1e-9):
        mixed = (1-floor)*teacher[ids]+floor*chart.neutral_tree[ids]
        report['policy_floor'][str(floor)] = 1e6*chart.exploit(chart.realization(mixed.reshape(chart.neutral.shape)))
    for spec in ((64,'fp64',False,'softmax','ce',768,200,42),
                 (64,'fp64',True,'softmax','ce',768,200,42),
                 (64,'fp32',False,'softmax','ce',768,200,42),
                 (64,'fp64',False,'softmax','ce',0,200,42),
                 (64,'fp64',False,'softmax','realization',768,200,42),
                 (16,'fp64',False,'softmax','ce',512,100,42),
                 (32,'fp64',False,'softmax','ce',512,100,42),
                 (128,'fp64',False,'softmax','ce',512,100,42),
                 (256,'fp64',False,'softmax','ce',512,100,42)):
        net,item = fit_width(feat,teacher,x,own,weights,*spec)
        report['screen'].append(item)
        print('screen',spec,item['checkpoints'][-1]['rollout']['exploit_micro_bb'],flush=True)
    for width in (16,32,64,80,96,112,128,256):
        net,result = fit_features(feat,teacher,own,weights,width,42)
        report['analytic'].append(result)
        print('analytic',width,result['rank'],result['rollout']['exploit_micro_bb'],flush=True)
        if result['rollout']['exploit_micro_bb']<1:
            torch.save(dict(model=net.state_dict(),config=dict(width=width,seed=42,
                       input_dim=feat.static.shape[1],readout='positive')),args.output/'supervised.pt')
            break
    report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    (args.output/'summary.json').write_text(json.dumps(report,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
