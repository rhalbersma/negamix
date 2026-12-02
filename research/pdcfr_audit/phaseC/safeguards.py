# SPDX-License-Identifier: BSL-1.0
"""Row-level prediction rules for discounted PDCFR+ (research only).

b = d_t R_t after the accumulator update. Rules return the played prediction Zhat_{t+1}.
  full : [b + g]_+                       (PDCFR+, optimizer.hpp Kind 3)
  half : [b + 0.5 d_t g]_+               (ledger section 10)
  mono : [b + lam* g]_+, lam* = min{lam>=1 : <g,[b+lam g]_+> >= 0}   (ledger section 10)
"""
import numpy as np

def f(b, g, lam):
    return g @ np.maximum(0., b + lam * g)

def mono_lambda(b, g):
    """Smallest lam >= 1 with <g,[b+lam g]_+> >= 0. f is continuous, piecewise linear and
    nondecreasing in lam; exact root by scanning breakpoints lam_a = -b_a/g_a (g_a<0)."""
    if f(b, g, 1.) >= 0: return 1.
    bps = sorted(set([1.] + [(-b[a] / g[a]) for a in range(len(g)) if g[a] < 0 and -b[a] / g[a] > 1.]))
    bps.append(np.inf)
    for lo, hi in zip(bps[:-1], bps[1:]):
        act = (b + (lo + (1e-12 if np.isfinite(hi) else 1.)) * g) > 0   # active set on (lo,hi)
        if np.isinf(hi): act = (g > 0) | ((g == 0) & (b > 0))
        c0 = g[act] @ b[act]; c1 = g[act] @ g[act]
        if c1 > 0:
            lam = -c0 / c1
            if lo - 1e-12 <= lam <= hi: return max(lam, lo)
        elif c0 >= 0: return lo
    return bps[-2]

def predict(rule, R, g, d):
    b = d * R
    if rule == 'full': return np.maximum(0., b + g), 1.
    if rule == 'half': return np.maximum(0., b + 0.5 * d * g), 0.5 * d
    if rule == 'mono':
        lam = mono_lambda(b, g); return np.maximum(0., b + lam * g), lam
    raise ValueError(rule)
