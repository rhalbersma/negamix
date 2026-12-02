# SPDX-License-Identifier: BSL-1.0
"""Exact deterrence diagnostics of complete profiles at fragile public states (Leduc obs 50/53, LD6 obs 2).

Adapted from `training/tabular_offpath.py` (Analysis.deviation_of, best_response, conditional_values,
substitution gains) and `training/mmd_mechanisms.py` (advantage) on branch claude/mmd-offpath (same authors,
BSL-1.0), rewritten on the native search module: exact best responses, counterfactual values and masses,
sequence-form values and public reach are native. Observation numbers are the C++ observation labels, which
equal the `Benchmark` / `LD6Benchmark` public-state indices used by those tools (checked through the public
paths: Leduc obs 50 = krrc|Q|r, obs 53 = krrc|K|k; LD6 obs 2 = 1a).

For a public state s with acting (responding) seat r, the deviating seat d = 1 - r and its nearest own decision
(p, a) on the public path:
* substitution gain: exploitability(candidate) - exploitability(candidate with its rows at s replaced by the
  reference's rows);
* deterrence margin (advantage): per deviator type (row at p), Q(p, a) - max_{b != a} Q(p, b) in conditional
  units (counterfactual value / counterfactual mass), with the current continuation and with d's best-response
  continuation; positive means the deviation into s is strictly profitable for that type, i.e. not deterred;
* counterfactual reach: the responder's counterfactual mass at s (per row), the deviator's deviation
  probability per type, and the public reach of s.
Exploitability is half-NashConv in native units (Leduc: big blinds, 1e-3 = 1 mBB).
"""

import numpy as np

from native_search import contiguous, label, load

FRAGILE = {'leduc': (50, 53), 'ld6': (2,)}


class Diagnostics:
    def __init__(self, name, reference):
        self.ns = load()
        self.name = name
        info = self.ns.game_info(name)
        self.info = info
        self.counts, self.seats, self.parents = info['counts'], info['seats'], info['parents']
        self.width = info['width']
        self.groups = info['groups']
        self.paths = info['paths']
        self.index = {tuple(p): o for o, p in enumerate(self.paths)}
        self.rows_at = [np.flatnonzero(self.groups[:, 0] == o) for o in range(len(self.paths))]
        self.obs_seat = np.array([self.seats[r[0]] if len(r) else -1 for r in self.rows_at])
        self.reference = contiguous(reference)
        self.reference_exploit = self.exploit(self.reference)

    def exploit(self, p):
        return self.ns.exploit(self.name, contiguous(p))

    def label(self, o):
        return label(self.name, self.paths[o])

    def deviation_of(self, s):
        """Deviating seat d, its nearest own decision observation p on the public path and the action slot a."""
        d = 1 - int(self.obs_seat[s])
        path = tuple(self.paths[s])
        for k in range(len(path) - 1, -1, -1):
            p = self.index.get(path[:k])
            if p is not None and self.obs_seat[p] == d:
                return d, p, list(self.info['symbols'][p]).index(path[k])
        return d, -1, -1

    def best_response(self, p, seat):
        """Pure best response of `seat` to p: (profile, Q^BR counterfactual action values [rows, width])."""
        grad, _ = self.ns.sequence_values(self.name, contiguous(p))
        q = grad.copy()
        prof = p.copy()
        for i in reversed(range(len(self.counts))):
            if self.seats[i] != seat:
                continue
            n = self.counts[i]
            a = int(np.argmax(q[i, :n]))
            prof[i] = 0.
            prof[i, a] = 1.
            j, b = self.parents[i]
            if j >= 0:
                q[j, b] += q[i, a]
        return prof, q

    def conditional(self, p):
        q = np.zeros_like(p)
        stats = self.ns.reach_statistics(self.name, contiguous(p))
        for seat in (0, 1):
            _, qs = self.ns.counterfactual_values(self.name, contiguous(p), seat)
            rows = self.seats == seat
            q[rows] = qs[rows]
        return q, stats

    def state(self, cand, s, exploit=None):
        cand = contiguous(cand)
        e = self.exploit(cand) if exploit is None else exploit
        patched = cand.copy()
        patched[self.rows_at[s]] = self.reference[self.rows_at[s]]
        d, p, a = self.deviation_of(s)
        q, stats = self.conditional(cand)
        _, qbr = self.best_response(cand, d)
        mass = stats['mass']
        current, brcont = [], []
        for i in self.rows_at[p]:
            n = self.counts[i]
            others = [b for b in range(n) if b != a]
            if mass[i] > 0 and others:
                current.append(float((q[i, a] - q[i, others].max()) / mass[i]))
                brcont.append(float((qbr[i, a] - qbr[i, others].max()) / mass[i]))
            else:
                current.append(None)
                brcont.append(None)
        ref_stats = self.ns.reach_statistics(self.name, self.reference)
        return dict(observation=int(s), label=self.label(s), deviator=d, deviation_state=int(p),
                    deviation_label=self.label(p), action=int(a),
                    substitution_gain=float(e - self.exploit(patched)),
                    margin_current=current, margin_brcont=brcont,
                    max_margin_brcont=max((x for x in brcont if x is not None), default=None),
                    deviation_probability=[float(cand[i, a]) for i in self.rows_at[p]],
                    deviator_types=[int(self.groups[i, 1]) for i in self.rows_at[p]],
                    responder_cf_mass=[float(mass[i]) for i in self.rows_at[s]],
                    public_reach=float(stats['public_reach'][s]),
                    reference_public_reach=float(ref_stats['public_reach'][s]))

    def forced_profile(self, cand, s, seats=(0, 1)):
        """`seats` forced along the public path to s: their rows at every decision state strictly before s on the
        path play the path action with probability 1. Rows at s and below, and all other rows, are unchanged."""
        out = contiguous(cand).copy()
        path = tuple(self.paths[s])
        for k in range(len(path)):
            o = self.index.get(path[:k])
            if o is None or int(self.obs_seat[o]) not in seats:
                continue
            slot = list(self.info['symbols'][o]).index(path[k])
            for i in self.rows_at[o]:
                out[i] = 0.
                out[i, slot] = 1.
        return out

    def forced(self, cand, s, mode='deviator'):
        """Forced-entry diagnostics at s.

        mode 'deviator': the deviator's rows on the path to s are forced (all deviator types enter the branch); the
        responder keeps its strategy, so the responder's reach and the deviator's posterior about it are those of the
        profile. The deviator's per-type conditional values at p (the deviation a, with its current and with its
        best-response continuation, against its best alternative) and the responder's per-type conditional action
        values at s, which are defined even when no deviator type enters under the profile. A deviation that is
        unprofitable here is deterred; one that is merely unreached shows up with a positive margin.
        mode 'path': both seats are forced along the path (prior posterior): a robustness diagnostic, not deterrence;
        it can be positive at an exact equilibrium."""
        d, p, a = self.deviation_of(s)
        forced = self.forced_profile(cand, s, (d,) if mode == 'deviator' else (0, 1))
        q, stats = self.conditional(forced)
        _, qbr = self.best_response(forced, d)
        mass = stats['mass']
        types = []
        for i in self.rows_at[p]:
            n = self.counts[i]
            others = [b for b in range(n) if b != a]
            if mass[i] <= 0 or not others:
                types.append(dict(type=int(self.groups[i, 1]), mass=float(mass[i])))
                continue
            types.append(dict(type=int(self.groups[i, 1]), mass=float(mass[i]),
                              deviation_current=float(q[i, a] / mass[i]), alternative_current=float(q[i, others].max() / mass[i]),
                              deviation_brcont=float(qbr[i, a] / mass[i]), alternative_brcont=float(qbr[i, others].max() / mass[i]),
                              margin_current=float((q[i, a] - q[i, others].max()) / mass[i]),
                              margin_brcont=float((qbr[i, a] - qbr[i, others].max()) / mass[i])))
        responder = []
        for i in self.rows_at[s]:
            n = self.counts[i]
            responder.append(dict(type=int(self.groups[i, 1]), mass=float(mass[i]),
                                  conditional=(q[i, :n] / mass[i]).tolist() if mass[i] > 0 else None,
                                  policy=forced[i, :n].tolist()))
        margins = [t['margin_brcont'] for t in types if 'margin_brcont' in t]
        return dict(observation=int(s), mode=mode, deviation_state=int(p), action=int(a), deviator=types,
                    responder=responder, max_margin_brcont=max(margins) if margins else None)

    def report(self, cand, exploit=None, forced=False):
        out = [self.state(cand, s, exploit) for s in FRAGILE.get(self.name, ())]
        if forced:
            for row in out:
                row['forced'] = self.forced(cand, row['observation'], 'deviator')
                row['forced_path'] = self.forced(cand, row['observation'], 'path')
        return out
