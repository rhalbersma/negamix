"""G-L0/3a F9 (report-only): exact exploitability of the oracle-leaf ReBeL agent on LD4.
SPDX-License-Identifier: BSL-1.0.

Resumable: each repeat appends one JSON line; rerunning skips completed repeats.

    python lseries_gate_f9.py OUT.jsonl --sampler linear_even --T 64 --horizon 2 --repeats 32 --entropy 20261204
"""

import argparse
import json
import os
import time

import numpy as np

from lseries_assemble import LD4Profiles, mixture, sampled_to_leaf
from lseries_kernel import ExactLeafOracle, IterationSampler, PublicTree, digest
from lseries_rng import Streams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--sampler', default='linear_even')
    ap.add_argument('--T', type=int, default=64)
    ap.add_argument('--horizon', type=int, default=2)
    ap.add_argument('--repeats', type=int, default=32)
    ap.add_argument('--entropy', type=int, default=20261204)
    a = ap.parse_args()
    tree = PublicTree()
    oracle = ExactLeafOracle(tree)
    sampler = IterationSampler(a.sampler)
    profiles = LD4Profiles(tree)
    done = []
    if os.path.exists(a.out):
        done = [json.loads(line) for line in open(a.out)]
    deployed = []
    for k in range(a.repeats):
        streams = Streams(a.entropy, actor=k)
        start = time.time()
        log = []
        sigma = sampled_to_leaf(tree, oracle, sampler, streams['iteration'], a.horizon, a.T, log=log)
        deployed.append(sigma)
        if k < len(done):
            assert done[k]['profile_digest'] == digest(sigma), 'nondeterministic replay'
            continue
        single, br = profiles.exploitability(sigma)
        mixed, mbr = profiles.exploitability(mixture(tree, deployed))
        mixed6, _ = profiles.exploitability(mixture(tree, deployed, 1e-6))
        row = dict(repeat=k, sampler=a.sampler, T=a.T, horizon=a.horizon, entropy=a.entropy,
                   iteration_draws=streams['iteration'].draws, sampled_t=[t for _, t in log],
                   post_final_draws=sum(t == a.T for _, t in log), subgames=len(log),
                   single_exploitability=single, single_br=br.tolist(),
                   mixture_exploitability=mixed, mixture_br=mbr.tolist(), mixture_eps1e6_exploitability=mixed6,
                   profile_digest=digest(sigma), oracle_version=oracle.version, seconds=time.time() - start)
        with open(a.out, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(k, single, mixed, flush=True)


if __name__ == '__main__':
    main()
