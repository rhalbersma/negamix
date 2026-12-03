# SPDX-License-Identifier: BSL-1.0
"""Track 3: procedural and incremental certification cost (docs/c5-procedural-spd.md).

Game T(k): solver P with private type X in {0,1} (prior c), k streets; each street P acts (2 actions, sees X),
then the exploiter acts (2 actions, public only). The exploiter's best response is a max-sum over the public
tree with type weights w_X(p) (c5_caps.py structure). Costs are node visits.
Verification of a candidate sigma' against teacher sigma (bound on the exploiter's BR increase):
  full      : exact BR of the candidate, one traversal of every node
  incr      : exact BR with cached teacher node values; recompute only subtrees whose type weights changed and
              their ancestor paths
  screen    : stage 1 of the hierarchy: per changed row an increment bound w_X(p) * span(p) * TV, propagated with
              cached trunk gaps (incremental max-sum along root paths); reads each changed row once, no subtree
  hierarchy : screen -> incr (exact); accept as soon as a sound upper bound <= eps; reject only on the exact value
Families: A (local): one row changed deep in the tree; B (global): every row changed slightly (shared parameters).
"""
import itertools
import numpy as np

class T:
    def __init__(self, k=5, seed=3):
        rng = np.random.default_rng(seed); self.L = 2 * k; self.c = np.array([.4, .6])
        self.u = {p: rng.uniform(-1, 1, 2) for p in itertools.product((0, 1), repeat=self.L)}
        self.sig = {p: rng.uniform(.2, .8, 2) for n in range(0, self.L, 2) for p in itertools.product((0, 1), repeat=n)}
        self.visits = 0; self.nodes = 2 ** (self.L + 1) - 1
        self.span = {}
        def sp(p):
            if len(p) == self.L: v = -self.u[p]; self.span[p] = (v.min(), v.max()); return self.span[p]
            a, b = sp(p + (0,)), sp(p + (1,)); self.span[p] = (min(a[0], b[0]), max(a[1], b[1])); return self.span[p]
        sp(()); self.span = {p: hi - lo for p, (lo, hi) in self.span.items()}
    def V(self, p, w, sig, cache=None, dirty=None):
        """exploiter BR value (counterfactual); with cache, reuse nodes not in dirty"""
        if cache is not None and p not in dirty: return cache[p]
        self.visits += 1
        if len(p) == self.L: v = float(w @ -self.u[p])
        elif len(p) % 2 == 0:
            s0 = sig[p]; v = self.V(p + (0,), w * s0, sig, cache, dirty) + self.V(p + (1,), w * (1 - s0), sig, cache, dirty)
        else: v = max(self.V(p + (0,), w, sig, cache, dirty), self.V(p + (1,), w, sig, cache, dirty))
        if cache is not None: cache[p] = v
        return v
    def table(self, sig):
        tab = {}
        def rec(p, w):
            if len(p) == self.L: tab[p] = float(w @ -self.u[p]); return tab[p], w
            if len(p) % 2 == 0:
                s0 = sig[p]; v = rec(p + (0,), w * s0)[0] + rec(p + (1,), w * (1 - s0))[0]
            else: v = max(rec(p + (0,), w)[0], rec(p + (1,), w)[0])
            tab[p] = v; return v, w
        rec((), self.c.copy()); return tab
    def weights(self, sig, p):
        w = self.c.copy()
        for i in range(0, len(p), 2):
            q = p[:i]; s0 = sig[q]; w = w * (s0 if p[i] == 0 else 1 - s0)
        return w

def scenario(g, kind, rng, mag):
    sig2 = {p: v.copy() for p, v in g.sig.items()}; changed = []
    if kind == 'A':
        n = 2 * rng.integers(g.L // 2 - 2, g.L // 2)          # deep row
        p = tuple(rng.integers(0, 2, n)); X = rng.integers(2)
        sig2[p][X] = np.clip(sig2[p][X] + mag * rng.choice([-1, 1]), 0, 1); changed.append(p)
    else:
        for p in sig2:
            sig2[p] = np.clip(sig2[p] + mag * rng.uniform(-1, 1, 2), 0, 1); changed.append(p)
    return sig2, changed

def verify(g, tab, sig2, changed, eps):
    V0 = tab[()]
    # full
    g.visits = 0; full = g.V((), g.c.copy(), sig2) - V0; c_full = g.visits
    # incremental exact: dirty = changed rows' subtrees + ancestors
    dirty = set()
    for p in changed:
        for n in range(len(p) + 1): dirty.add(p[:n])
        stack = [p]
        while stack:
            q = stack.pop(); dirty.add(q)
            if len(q) < g.L: stack += [q + (0,), q + (1,)]
    g.visits = 0; cache = dict(tab); incr = g.V((), g.c.copy(), sig2, cache, dirty) - V0; c_incr = g.visits
    # screen: increment bound per changed row, propagated by an incremental max-sum along root paths
    g.visits = 0; inc = {}
    for p in changed:
        g.visits += 1
        w = g.weights(g.sig, p); tv = .5 * np.abs(sig2[p] - g.sig[p]) * 2       # per-type TV of a binary row
        inc[p] = inc.get(p, 0.) + float((w * tv) @ np.full(2, g.span[p]))
    val = dict(tab); touched = sorted({p[:n] for p in inc for n in range(len(p) + 1)}, key=len, reverse=True)
    bump = {}
    for q in touched:
        g.visits += 1
        own = inc.get(q, 0.)
        if len(q) == g.L: continue
        kids = [q + (0,), q + (1,)]
        kv = [tab[k] + bump.get(k, 0.) for k in kids]
        if len(q) % 2 == 0: new = sum(kv) + own
        else: new = max(kv) + own
        bump[q] = new - tab[q]
    screen = bump.get((), 0.); c_screen = g.visits
    # hierarchy: screen, then incr
    if screen <= eps: c_h, decision = c_screen, 'accept@screen'
    else: c_h = c_screen + c_incr; decision = 'accept@exact' if incr <= eps else 'reject@exact'
    return dict(full=full, incr=incr, screen=screen, c_full=c_full, c_incr=c_incr, c_screen=c_screen, c_h=c_h,
                decision=decision, sound=screen >= incr - 1e-12)

def main():
    for k in (4, 6, 8):
        g = T(k); tab = g.table(g.sig); rng = np.random.default_rng(1)
        print(f'T({k}): {g.nodes} public nodes')
        for kind, mag in (('A', .3), ('A', .05), ('B', .002), ('B', .05)):
            res = [verify(g, tab, *scenario(g, kind, rng, mag), eps=1e-3) for _ in range(20)]
            dec = {d: sum(r['decision'] == d for r in res) for d in ('accept@screen', 'accept@exact', 'reject@exact')}
            print(f'  family {kind} mag {mag:<5}: visits full {np.mean([r["c_full"] for r in res]):8.0f}  incr {np.mean([r["c_incr"] for r in res]):8.0f}'
                  f'  screen {np.mean([r["c_screen"] for r in res]):7.0f}  hierarchy {np.mean([r["c_h"] for r in res]):8.0f}'
                  f'  | sound {all(r["sound"] for r in res)}  decisions {dec}')

if __name__ == '__main__':
    main()
