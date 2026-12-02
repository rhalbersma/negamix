# SPDX-License-Identifier: BSL-1.0
"""Per-step fitting cost and peak memory of the LD6 playing network under three belief representations:
  dense-input   : strategic layer reads [h, r0, r1, vec B]; joint formed densely; dense joint KL
  dense-loss    : strategic layer reads [h, r0, r1]; joint formed densely; dense joint KL (before this change)
  factorized    : strategic layer reads [h, r0, r1]; product posterior, factor KL; no T^2 tensor in training
One configuration per process (peak RSS is per process). Phase-A style step: exact snapshot ranges consumed,
belief head supervised through its learned joint/factors, equal recipe, Adam."""

from argparse import ArgumentParser
import json
import resource
from time import perf_counter

import numpy as np
import torch

from ld6_benchmark import LD6Benchmark
from negamix_nnue import NegamixNNUE, playing_loss
from nnue_loop import Targets


def main():
    parser = ArgumentParser()
    parser.add_argument('config', choices=('dense-input', 'dense-loss', 'factorized'))
    parser.add_argument('--steps', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    g = LD6Benchmark()
    rng = np.random.default_rng(0)
    c = g.game.counts
    p = rng.random((len(c), g.width))*(np.arange(g.width)[None] < c[:, None])
    p /= p.sum(1, keepdims=True)
    t = Targets(g, p)
    tens = t.tensors(g)
    rss_setup = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    indep = args.config == 'factorized'
    net = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width, joint_input=args.config == 'dense-input',
                      independent_chance=indep).double().initialize(0)
    compat = tens['compatibility'] if indep else torch.from_numpy(g.chance)
    target_joint = None if indep else torch.from_numpy(t.joint)
    adam = torch.optim.Adam(net.parameters(), lr=1e-4)
    times = []
    for k in range(args.steps):
        start = perf_counter()
        adam.zero_grad(set_to_none=True)
        out = net(g.features, compat, tens['type_mask'], tens['legal'], tens['ranges'], need_joint=False)
        learned = net(g.features, compat, tens['type_mask'], tens['legal'], need_joint=False)
        out = dict(out, joint=learned['joint'], factors=learned['factors'])
        total, _ = playing_loss(out, target_joint, tens['values'], tens['policy'], tens['belief_weight'],
                                tens['value_weight'], tens['policy_weight'],
                                target_factors=tens['belief_factors'] if indep else None)
        total.backward()
        adam.step()
        times.append(perf_counter() - start)
    with torch.no_grad():
        start = perf_counter()
        net(g.features, compat, tens['type_mask'], tens['legal'], need_joint=False)
        infer = perf_counter() - start
    params = sum(x.numel() for x in net.parameters())
    out = dict(config=args.config, parameters=params, strategic_parameters=sum(x.numel() for x in net.strategic.parameters()),
               step_seconds_median=float(np.median(times[1:])), fit_seconds_per_128_steps=float(128*np.median(times[1:])),
               inference_seconds=infer, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
               setup_rss_mb=rss_setup/1024, start_rss_mb=rss0/1024,
               training_tensor_mb=sum(v.numel()*v.element_size() for v in tens.values() if torch.is_tensor(v))/2**20
               + (sum(x.numel()*8 for x in tens['compatibility'])/2**20 if indep else g.chance.nbytes/2**20)
               + (0 if indep else t.joint.nbytes/2**20))
    print(json.dumps(out))


if __name__ == '__main__':
    main()
