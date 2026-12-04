"""G-L0/3c deployment comparison grid (report). SPDX-License-Identifier: BSL-1.0.

    python lseries_deploy_run.py OUT.json
"""
import json
import sys
import time

import numpy as np

from lseries_deploy import S1Run
from lseries_kernel import PublicTree
from lseries_kp3 import KP3PublicTree


def cases():
    kp, ld = KP3PublicTree(), PublicTree()
    ones3, ones4 = np.ones((2, 3)), np.ones((2, 4))
    zero3 = np.array([[1., 0., 1.], [1., 1., 1.]])
    floor3 = np.array([[1., 1e-80, 1.], [1., 1., 1.]])
    mid = ld.node_of_obs[ld.rules.observations[(3,)]]
    zero4 = np.array([[1., 0., 1., 1.], [1., 1., 1e-80, 1.]])
    for T in (16, 64, 256):
        yield 'kp3/root/uniform', kp, 0, 1, ones3, T
        yield 'kp3/root/exact-zero-type', kp, 0, 1, zero3, T
        yield 'kp3/root/floor-type', kp, 0, 1, floor3, T
        yield 'ld4/(3,)/uniform', ld, mid, 2, ones4, T
        yield 'ld4/(3,)/zero+floor-types', ld, mid, 2, zero4, T
    for T in (16, 64):
        yield 'ld4/root/uniform', ld, 0, 2, ones4, T


def main():
    rows = []
    for label, tree, node, H, r, T in cases():
        for floor in (False, True):
            start = time.time()
            run = S1Run(tree, node, H, r, T, floor=floor, zero=1e-9 if floor else 0.)
            b, eps = run.deploy_s1rs()
            row = dict(case=label, T=T, trunk_floor=floor, completion_zero=run.zero,
                       certificate=run.certificate(), nc_explicit=run.nashconv(run.deploy_explicit()),
                       nc_naive=run.nashconv(run.deploy_naive()), nc_s1rs=run.nashconv(b), gadget_eps=eps,
                       lemma_r1=run.max_lemma_r1, **run.memory(), seconds=time.time() - start)
            row['s1rs_within_certificate'] = row['nc_s1rs'] <= row['certificate'] + 1e-12 + eps * 2 * tree.hands
            rows.append(row)
            print(row, flush=True)
    json.dump(rows, open(sys.argv[1], 'w'), indent=1)


if __name__ == '__main__':
    main()
