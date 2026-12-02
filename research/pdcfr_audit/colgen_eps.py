# SPDX-License-Identifier: BSL-1.0
import numpy as np, colgen as C, colgen_profile as CP
D=C.witness_D(1e8); lib=C.Library(6); T=C.target(D,np.zeros(6))
for eps in (1e-1,1e-2,1e-3,1e-4,1e-5,1e-6):
    for kappa in (1e1,1e3):
        M=C.Master(lib,T,eps=eps,kappa=kappa); r=M.run(maxit=60); pr=CP.profile(M)
        print(f'eps={eps:.0e} kappa={kappa:.0e} residual={r:.3e} L1min/max={min(pr["L1"]):.2e} L2={pr["L2"]}',flush=True)
