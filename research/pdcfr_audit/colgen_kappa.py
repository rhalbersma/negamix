# SPDX-License-Identifier: BSL-1.0
import numpy as np, colgen as C, colgen_profile as CP
D=C.witness_D(1e8); lib=C.Library(6); T=C.target(D,np.zeros(6))
for kappa in (1e1,1e2,1e3,1e4,1e5,1e6,1e8):
    M=C.Master(lib,T,eps=1e-3,kappa=kappa); r=M.run(maxit=80); pr=CP.profile(M)
    l2=np.array(pr['L2']); print(f'kappa={kappa:.0e} residual={r:.4e} L2 min/max={l2.min():.4f} (exact-orbit bound 1/32=0.0312) total debt={pr["total_debt"]:.3f}',flush=True)
