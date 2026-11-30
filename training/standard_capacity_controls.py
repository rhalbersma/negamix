"""Standard-Leduc teacher and small-game regression controls. SPDX-License-Identifier: BSL-1.0."""
import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from kuhn_ladder import metric, EQUILIBRIUM
from matrix_ladder import GAMES, nashconv
from standard_leduc_spectral import behavior
from standard_neural_capacity import Features, WidthNet, fit_features, fit_width, teacher_data
from strategic_acceleration import GameChart


def verify_archive(chart,path):
    spec = importlib.util.spec_from_file_location('archive_cfr_energy',path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    game = chart.game
    np.testing.assert_array_equal(reference.owner, game.owner)
    np.testing.assert_array_equal(reference.board, game.pub)
    for h,kids in enumerate(game.ch):
        assert len(kids)==reference.n[h]
        np.testing.assert_array_equal(reference.child[h,:len(kids)],kids)
    expected = reference.pay*chart.deck
    np.testing.assert_allclose(game.term,expected,rtol=0.,atol=1e-14)
    rng = np.random.default_rng(42)
    discrepancies = []
    neutral = chart.neutral_tree.copy()
    for _ in range(3):
        p = neutral*rng.uniform(.25,1.25,neutral.shape)
        p /= p.sum(-1,keepdims=True).clip(1e-30)
        current = chart.exploit(chart.realization(p[game.ids].reshape(chart.neutral.shape)))*1e6
        other = reference.gap(p[:,:,:3].copy())
        discrepancies.append(abs(float(other)-current))
    assert max(discrepancies)<1e-7
    return dict(max_exploit_discrepancy_micro_bb=max(discrepancies),profiles=3)


def cfr_teacher(feat,steps):
    chart = feat.chart
    game = chart.game
    gen = chart.cfr(chart.neutral)
    total = [np.zeros(n) for n in game.seq]
    start = perf_counter()
    for step in range(steps+1):
        for dest,part in zip(total,next(gen)):
            dest += (step+1)*part
    average = [x/((steps+1)*(steps+2)/2) for x in total]
    teacher = behavior(game,average,chart.neutral_tree)
    score = 1e6*chart.exploit(chart.realization(teacher[game.ids].reshape(chart.neutral.shape)))
    policy = teacher[game.ids,:,:3]
    table = {tuple(x):row for x,row in zip(feat.static[game.ids],policy)}
    teacher,_,reach = feat.rollout(lambda x,mask: np.array([table[tuple(row)] for row in x]),False)
    actors = np.asarray(game.owner)[game.ids]
    own = reach[game.ids,actors]
    joint = chart.deck[game.ids]*reach[game.ids,0,:,None]*reach[game.ids,1,None,:]
    weights = np.where(actors[:,None]==0,joint.sum(2),joint.sum(1))
    elapsed = perf_counter()-start
    _,diag = fit_features(feat,teacher,own,weights,96,42)
    return dict(steps=steps,teacher_micro_bb=score,teacher_seconds=elapsed,fit=diag)


def regressions():
    report = {}
    fixtures = [('matching-pennies','pennies',np.full((2,3,2),1/2),lambda p: nashconv(GAMES['pennies'],p[0,0],p[1,0])/2),
                ('rps','rps',np.full((2,3,3),1/3),lambda p: nashconv(GAMES['rps'],p[0,0],p[1,0])/2),
                ('kuhn','kuhn',np.stack((1-EQUILIBRIUM,EQUILIBRIUM),axis=-1),lambda p: metric(p[:,:,1]))]
    for name,_,target,score in fixtures:
        n,_,a = target.shape
        torch.manual_seed(42)
        net = WidthNet(n,64).double()
        xx = torch.eye(n,dtype=torch.float64)
        yy = torch.tensor(target,dtype=torch.float64)
        opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=0)
        start = perf_counter()
        for _ in range(512):
            logp = net(xx)[:,:,:a].log_softmax(-1)
            loss = -(yy*logp).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = net(xx)[:,:,:a].softmax(-1).numpy()
        report[name] = dict(teacher_exploit=float(score(target)),learned_exploit=float(score(p)),
                            tv=float(abs(p-target).sum(-1).mean()/2),steps=512,
                            seconds=perf_counter()-start)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--save-policy',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    chart = GameChart('leduc')
    feat = Features(chart)
    teacher,inputs,own,weights = teacher_data(feat)
    refinement = []
    smallest = None
    for width in (92,94,95,96):
        net,record = fit_features(feat,teacher,own,weights,width,42)
        refinement.append(record)
        if record['rollout']['exploit_micro_bb']<1 and smallest is None:
            smallest = width
            if args.save_policy:
                torch.save(dict(model=net.state_dict(),width=width,seed=42,
                                feature_dim=feat.static.shape[1],readout='positive'),args.save_policy)
    probabilities = []
    for readout in ('positive','square'):
        _,diag = fit_width(feat,teacher,inputs,own,weights,64,'fp64',False,readout,'mse',768,200,42)
        probabilities.append(diag)
    print(json.dumps(dict(archive=verify_archive(chart,args.archive),
                          cfr_teacher=cfr_teacher(feat,100000),
                          smaller_widths=refinement,smallest_demonstrated=smallest,
                          direct_readouts=probabilities,small_games=regressions()),separators=(',',':')))


if __name__=='__main__':
    main()
