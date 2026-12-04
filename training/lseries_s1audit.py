"""G-L0/3d Part B: numerical audit of the S1-RS reference (``lseries_deploy``, G-L0/3c; unchanged).
SPDX-License-Identifier: BSL-1.0.

Adds, without modifying ``S1Run``:
* an independent check of every gadget solution: the rival's typed counterfactual BR values against the
  reconstructed behavioural continuation (``traverse(mode='br')``, not the LP's dual variables), compared with
  Vbar_J; plus the LP's own primal residuals;
* the theorem's D term, measured per round (#139 A.3; G5-EQ A.7):
      D_t = sum_p sum_h r_p[h] max_{p's trunk paths} sum_{leaves J} [B^t_J - l^t_J]^+,
  with B^t_J = p's typed BR value at leaf J against the rival's completed continuation c^t (independent traverse),
  and l^t_J = the theorem-literal learning value = the completed ON-POLICY value of c^t (Lemma R1).  The G-L0/3c
  runs stored l = oracle BR values instead; both variants are run here ('leaf' = 'br' | 'onpolicy');
* the deployment-side analogue E (rival gain from gadget violations, same trunk max-path form), so that
      W NC <= sum_s sum_h r_s[h] sum_I [max L_I]^+ + W E + sum_t w_t D_t
  is checked term by term rather than only as the final inequality.
Alternating trunk updates (Gamma != 0) are outside the claimed guarantee and are not run.
"""

import numpy as np

from lseries_closure import complete
from lseries_deploy import S1Run, normalized
from lseries_kernel import reaches, traverse


def trunk_max_path(sub, seat, leaf_vals):
    """max over seat's own trunk paths of the sum over reachable leaves (per own type); rival nodes sum."""
    tree = sub.tree
    v = {}
    for n in reversed(sub.nodes):
        if n in sub.is_leaf:
            v[n] = leaf_vals.get(n, np.zeros(tree.hands))
        elif tree.actor[n] < 0:
            v[n] = np.zeros(tree.hands)
        else:
            cols = np.stack([v[c] for c in tree.children[n]], 1)
            v[n] = cols.max(1) if tree.actor[n] == seat else cols.sum(1)
    return v[sub.root]


class S1Audit(S1Run):
    def __init__(self, *args, leaf='br', **kw):
        self.leaf = leaf
        self.D = []                       # per round: (w, D_t)
        self.lemma_r1 = []                # per round: max |on - br| over leaf types with rival mass
        super().__init__(*args, **kw)

    def step(self, t, w):
        tree, sub = self.tree, self.sub
        sigma = self.policy()
        R = reaches(sub, self.ranges, sigma)
        leaves, cont, gaps = {}, {}, {0: {}, 1: {}}
        r1max = 0.
        for leaf in sub.leaves:
            r0, r1 = R[leaf]
            ranges = np.stack([r0, r1])
            lsub, eq, _, _ = self.oracle.solve(leaf, normalized(r0), normalized(r1))
            c = eq
            for s in (0, 1):
                c, _ = complete(lsub, ranges, c, s, self.zero)
            Rl = reaches(lsub, ranges, c)
            on = [traverse(lsub, Rl, c, s)[0][leaf] for s in (0, 1)]
            br = [traverse(lsub, Rl, c, s, mode='br')[0][leaf] for s in (0, 1)]
            for s in (0, 1):
                gaps[s][leaf] = np.maximum(0., br[s] - on[s])
                r1max = max(r1max, float(np.abs(br[s] - on[s]).max()))
            leaves[leaf] = tuple(on) if self.leaf == 'onpolicy' else tuple(br)
            cont.update(c)
            self.Vbar[leaf] += w * np.stack(leaves[leaf])
        Dt = sum(float(self.ranges[s] @ trunk_max_path(sub, s, gaps[s])) for s in (0, 1))
        self.D.append((w, Dt))
        self.lemma_r1.append(r1max)
        self.max_lemma_r1 = max(self.max_lemma_r1, r1max)
        for s in (0, 1):
            _, q = traverse(sub, R, sigma, s, {l: leaves[l][s] for l in sub.leaves})
            for n, qq in q.items():
                self.L[n] += w * (qq - (sigma[n] * qq).sum(1, keepdims=True))
        complete_profile = {**sigma, **cont}
        Rf = reaches(self.full, self.ranges, complete_profile)
        for n, p in complete_profile.items():
            x = w * Rf[n][tree.actor[n]][:, None] * p
            self.acc[n] = self.acc.get(n, 0.) + x
            if n in self.xbar:
                self.xbar[n] += x
        self.W += w

    def D_cum(self):
        return sum(w * d for w, d in self.D)

    def audit_s1rs(self):
        """Deploy S1-RS and check every gadget independently."""
        trunk = self.trunk_average()
        R = reaches(self.sub, self.ranges, trunk)
        out = dict(trunk)
        eps_lp, rows = 0., []
        viol = {0: {}, 1: {}}
        for leaf in self.sub.leaves:
            for p in (0, 1):
                o = 1 - p
                prof, e = self.gadget(leaf, p, R[leaf][p])
                eps_lp = max(eps_lp, e)
                out.update(prof)
                lsub = self.oracle.structure(leaf)[0]
                H = self.tree.hands
                rng = np.ones((2, H))
                rng[p] = R[leaf][p]
                full = {**{n: np.full((H, len(self.tree.children[n])), 1. / len(self.tree.children[n]))
                           for n in lsub.decisions}, **prof}
                br = traverse(lsub, reaches(lsub, rng, full), full, o, mode='br')[0][leaf]
                vb = self.Vbar[leaf][o] / self.W
                d = br - vb
                viol[o][leaf] = np.maximum(0., d)
                entry = R[leaf][p]
                rows.append(dict(leaf=int(leaf), seat=p, eps_lp=e, max_violation=float(d.max()),
                                 rel_violation=float(d.max() / max(1e-300, np.abs(vb).max())),
                                 entry_min=float(entry.min()), entry_max=float(entry.max()),
                                 floor_level_entry=bool(((entry > 0) & (entry < 1e-30)).any()),
                                 zero_entry=bool((entry <= 0).any())))
        E = sum(float(self.ranges[o] @ trunk_max_path(self.sub, o, viol[o])) for o in (0, 1))
        return out, eps_lp, E, rows

    def report(self):
        prof, eps_lp, E, rows = self.audit_s1rs()
        nc = self.nashconv(prof)
        cert = self.certificate()
        dcum = self.D_cum() / self.W
        return dict(leaf=self.leaf, W=self.W, certificate_regret=cert, D_cum_over_W=dcum,
                    D_max_round=max(d for _, d in self.D), E_gadget=E, eps_lp=eps_lp,
                    max_gadget_violation=max([r['max_violation'] for r in rows], default=0.),
                    max_lemma_r1=self.max_lemma_r1, nc_s1rs=nc,
                    nc_explicit=self.nashconv(self.deploy_explicit()),
                    bound_full=cert + E + dcum, holds_full=bool(nc <= cert + E + dcum + 1e-12),
                    holds_regret_only=bool(nc <= cert + 1e-12), gadgets=rows)
