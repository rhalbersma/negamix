# SPDX-License-Identifier: BSL-1.0
"""Tabular off-path diagnostics for two behavioural policies (candidate, reference) of the same game.

The tabular analogue of nnue_offpath.py / nnue_mechanism.py (same quantities, no network): exact exploitability
is recomputed natively for every substitution.

* Localization: per public state, the exploitability reduction when the candidate's rows there are replaced by
  the reference's (substitution gain); the additive decomposition of each best responder's gain over the
  information sets where it deviates (performance-difference identity, sums exactly to BR_i - u_i); greedy
  minimal state sets covering 50/90/99% of the exploitability.
* Reach: public reach of each state under self-play and under the exploiting best response.
* Mechanism at a suspect state s (acting seat r, deviating seat d = 1 - r, deviation (p, a) = d's nearest own
  decision on the public path): candidate/reference probability of the deviation per type, absolute error, log-reach
  error of d's types at s, posterior TV (d's marginal and the joint), the responder's row TV, cf mass, and deterrence
  margins Q(p, a) - max_b Q(p, b) with the current continuation and with d's best-response continuation.
* Targeted substitutions: upstream (d's rows producing the deviation), downstream (r's rows at s), both, the whole
  continuation subtree (all rows at s and below), the responder's exact best response restricted to the subtree
  against the candidate (posterior-consistent response) and against the reference (reference-posterior response),
  plus matched substitutions at ordinary on-path states (negative controls).

Exploitability is half-NashConv in native units (Leduc: big blinds, 1e-3 = 1 mBB).
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from belief_bootstrap_game import Benchmark
from cpp_backend import contiguous
from mmd import Game, normalize


def leduc_label(path):
    """Readable public path of Leduc: k check, r raise, c call, f fold, |X| board rank."""
    out, owing, checked, rnd, raises, ranks = [], False, False, 0, 0, 'JQK'
    for sym in path:
        if rnd == 0 and len(out) and out[-1] == 'end0':
            out[-1] = '|%s|' % ranks[sym]
            rnd, owing, checked, raises = 1, False, False, 0
            continue
        if owing:
            name = 'fcr'[sym]
        else:
            name = 'kr'[sym]
        out.append(name)
        if name == 'r':
            owing, raises, checked = True, raises + 1, False
        elif name == 'c' or (name == 'k' and checked):
            if rnd == 0:
                out.append('end0')
            owing = False
        elif name == 'k':
            checked = True
    return ''.join(x for x in out if x != 'end0')


def ld6_label(path):
    """LD6 public path: claims as digits, accept as 'a' (obs 2 = '1a': opening claim 1, accepted)."""
    return ''.join('a' if sym == 0 else str(sym) for sym in path)


LD6_CHART = 'results/cpp-procedural/charts/ld6.npz'


class Analysis:
    def __init__(self, name='leduc'):
        self.name = name
        self.g = Game(name)
        if name == 'ld6':          # factored public beliefs (product posterior) from the native tables
            from cpp_backend import CppBenchmark
            self.b = CppBenchmark('ld6', LD6_CHART, topology='cpp-procedural')
        else:
            self.b = Benchmark(name)
        b = self.b
        self.factored = bool(getattr(b, 'independent_chance', False))
        self.nobs = len(b.seat)
        self.rows_at = [np.flatnonzero(b.row_obs == o) for o in range(self.nobs)]
        paths = self.g.info['paths']
        label = {'leduc': leduc_label, 'ld6': ld6_label}.get(name, lambda p: str(tuple(p)))
        self.labels = [label(p) for p in paths]
        self.children = [[] for _ in range(self.nobs)]
        for o in range(self.nobs):
            if b.parent[o, 0] >= 0:
                self.children[int(b.parent[o, 0])].append(o)

    # ---------------------------------------------------------------- basics
    def exploit(self, p):
        return self.g.exploit(p)

    def subtree(self, s):
        out, stack = [], [s]
        while stack:
            o = stack.pop()
            out.append(o)
            stack.extend(self.children[o])
        return sorted(out)

    def rows(self, observations):
        return np.concatenate([self.rows_at[o] for o in observations]) if len(observations) else np.zeros(0, int)

    def patch(self, base, donor, rows):
        out = base.copy()
        out[rows] = donor[rows]
        return out

    def public_reach(self, p):
        reach = self.b.inputs(p)
        if self.factored:      # chance compatibility C = c0 (x) c1 exactly
            c0, c1 = self.b.chance_factors
            return (c0*reach[:, 0]).sum(1)*(c1*reach[:, 1]).sum(1)
        return np.einsum('oxy,ox,oy->o', self.b.chance, reach[:, 0], reach[:, 1])

    def deviator_posterior(self, reach, s, d):
        """(deviator's marginal posterior at s, joint posterior at s), from the product factors if factored."""
        if self.factored:
            b0, b1, _ = self.b.posterior_factors(reach)
            joint = np.outer(b0[s], b1[s]).ravel()
            return (b0 if d == 0 else b1)[s], joint
        j, _ = self.b.posterior(reach)
        C = self.b.channels
        return j[s].reshape(C, C).sum(1 - d), j[s]

    # ---------------------------------------------------------------- best responses and decomposition
    def best_response(self, p, seat, restrict=None):
        """Pure best response of `seat` to p (restricted to `restrict` rows if given; other rows keep p).
        Returns (policy profile with seat's rows replaced, Q^BR cf action values [rows, w], V^BR per row)."""
        g = self.g
        grad, roots = g.native.sequence_values(contiguous(p))
        q = grad.copy()
        v = np.zeros(g.rows)
        prof = p.copy()
        allowed = np.ones(g.rows, bool) if restrict is None else np.isin(np.arange(g.rows), restrict)
        for i in reversed(range(g.rows)):
            if g.seats[i] != seat:
                continue
            n = g.counts[i]
            if allowed[i]:
                a = int(np.argmax(q[i, :n]))
                prof[i] = 0.
                prof[i, a] = 1.
            v[i] = float(prof[i, :n] @ q[i, :n])
            pi_, pa = g.parents[i]
            if pi_ >= 0:
                q[pi_, pa] += v[i]
        return prof, q, v

    def deviation_decomposition(self, p, form='sigma-reach'):
        """Additive split of each best responder's gain BR_i - u_i over its information sets I:
        'sigma-reach': x^p_p(I) (max_a Q^BR(I, a) - sum_a p(a|I) Q^BR(I, a))  (candidate own reach, BR continuation);
        'br-reach':    x^BR_p(I) (sum_a BR(a|I) Q^p(I, a) - sum_a p(a|I) Q^p(I, a)) (BR own reach, current continuation).
        Both telescope exactly to BR_i - u_i (performance-difference identity)."""
        g = self.g
        out = np.zeros(g.rows)
        for seat in (0, 1):
            prof, qbr, _ = self.best_response(p, seat)
            if form == 'sigma-reach':
                reach_policy, q, act = p, qbr, None
            else:
                reach_policy, act = prof, prof
                _, q = g.native.counterfactual_values(contiguous(p), seat)
            own = np.ones(g.rows)
            for i in range(g.rows):
                pi_, pa = g.parents[i]
                own[i] = 1. if pi_ < 0 else own[pi_]*reach_policy[pi_, pa]
            for i in range(g.rows):
                if g.seats[i] == seat:
                    n = g.counts[i]
                    top = q[i, :n].max() if act is None else float(act[i, :n] @ q[i, :n])
                    out[i] = own[i]*(top - float(p[i, :n] @ q[i, :n]))
        return out

    def substitution_gains(self, cand, ref):
        e = self.exploit(cand)
        return np.array([e - self.exploit(self.patch(cand, ref, self.rows_at[o])) for o in range(self.nobs)])

    def greedy_cover(self, cand, ref, targets=(.5, .9, .99), max_states=40):
        e0 = self.exploit(cand)
        chosen, cur, out, trail = [], cand.copy(), {}, []
        remaining = set(range(self.nobs))
        while remaining and len(chosen) < max_states:
            best = None
            for o in remaining:
                e = self.exploit(self.patch(cur, ref, self.rows_at[o]))
                if best is None or e < best[0]:
                    best = (e, o)
            e, o = best
            chosen.append(o)
            remaining.discard(o)
            cur = self.patch(cur, ref, self.rows_at[o])
            covered = 1. - e/e0 if e0 > 0 else 1.
            trail.append(dict(observation=o, label=self.labels[o], exploit=e, covered=covered))
            for t in targets:
                if t not in out and covered >= t:
                    out[t] = list(chosen)
            if all(t in out for t in targets):
                break
        return dict(exploit=e0, trail=trail, sets={str(k): v for k, v in out.items()})

    # ---------------------------------------------------------------- mechanism at a suspect state
    def deviation_of(self, s):
        """Deviating seat d (opponent of the acting seat at s) and its nearest own decision (p, a) on the path."""
        b = self.b
        d = 1 - int(b.seat[s])
        node = s
        while b.parent[node, 0] >= 0:
            prev, act = (int(x) for x in b.parent[node])
            if b.seat[prev] == d:
                return d, prev, act
            node = prev
        return d, -1, -1

    def conditional_values(self, p):
        """Exact conditional action values per row (native units) and cf mass, current continuation."""
        g = self.g
        q = np.zeros_like(p)
        mass = np.zeros(g.rows)
        for seat in (0, 1):
            _, qs = g.native.counterfactual_values(contiguous(p), seat)
            ms = g.native.counterfactual_mass(contiguous(p), seat)
            rows = g.seats == seat
            q[rows], mass[rows] = qs[rows], ms[rows]
        cond = np.where(mass[:, None] > 0, q/np.where(mass > 0, mass, 1.)[:, None], np.nan)
        return cond, mass

    def mechanism(self, cand, ref, s):
        b, g = self.b, self.g
        d, p, a = self.deviation_of(s)
        r = 1 - d
        mask = np.stack((b.chance.sum(2) > 0, b.chance.sum(1) > 0), axis=1)
        reach_c, reach_r = b.inputs(cand), b.inputs(ref)
        types = np.flatnonzero(mask[s, d])
        rc, rr = reach_c[s, d, types], reach_r[s, d, types]
        ok = (rc > 0) & (rr > 0)
        mc, jcs = self.deviator_posterior(reach_c, s, d)
        mr, jrs = self.deviator_posterior(reach_r, s, d)
        cond_c, mass_c = self.conditional_values(cand)
        cond_r, mass_r = self.conditional_values(ref)
        # d's best-response continuation values (conditional) against each profile
        _, qbr_c, _ = self.best_response(cand, d)
        _, qbr_r, _ = self.best_response(ref, d)
        dev_rows = [i for i in self.rows_at[p]] if p >= 0 else []
        resp_rows = list(self.rows_at[s])

        def margins(cond, rows):
            out = []
            for i in rows:
                n = g.counts[i]
                if not np.all(np.isfinite(cond[i, :n])):
                    out.append(None)
                    continue
                out.append(float(cond[i, a] - cond[i, :n].max()))
            return out

        def br_cond(qbr, mass, rows):
            return np.where(mass[rows, None] > 0, qbr[rows]/np.where(mass[rows] > 0, mass[rows], 1.)[:, None], np.nan)

        tv = lambda x, y: float(.5*np.abs(x - y).sum())
        return dict(
            observation=int(s), label=self.labels[s], acting_seat=r, deviator=d, parent=int(p),
            parent_label=self.labels[p] if p >= 0 else None, action=int(a),
            deviation_probability_candidate=[float(cand[i, a]) for i in dev_rows],
            deviation_probability_reference=[float(ref[i, a]) for i in dev_rows],
            deviation_types=[int(b.row_rank[i]) for i in dev_rows],
            abs_probability_error=float(max(abs(cand[i, a] - ref[i, a]) for i in dev_rows)) if dev_rows else None,
            deviator_reach_candidate=rc.tolist(), deviator_reach_reference=rr.tolist(),
            log_reach_error=np.log(rc[ok]/rr[ok]).tolist(),
            max_abs_log_reach_error=float(np.abs(np.log(rc[ok]/rr[ok])).max()) if ok.any() else None,
            posterior_deviator_candidate=mc[types].tolist(), posterior_deviator_reference=mr[types].tolist(),
            posterior_tv_deviator=tv(mc, mr), posterior_tv_joint=tv(jcs, jrs),
            public_reach_candidate=float(self.public_reach(cand)[s]), public_reach_reference=float(self.public_reach(ref)[s]),
            responder_rows_candidate=cand[resp_rows].tolist(), responder_rows_reference=ref[resp_rows].tolist(),
            responder_types=[int(b.row_rank[i]) for i in resp_rows],
            response_tv=[tv(cand[i], ref[i]) for i in resp_rows],
            responder_cf_mass_candidate=mass_c[resp_rows].tolist(), responder_cf_mass_reference=mass_r[resp_rows].tolist(),
            deterrence_margin_current_candidate=margins(cond_c, dev_rows),
            deterrence_margin_current_reference=margins(cond_r, dev_rows),
            deterrence_margin_brcont_candidate=margins(br_cond(qbr_c, mass_c, np.arange(g.rows)), dev_rows),
            deterrence_margin_brcont_reference=margins(br_cond(qbr_r, mass_r, np.arange(g.rows)), dev_rows))

    # ---------------------------------------------------------------- targeted substitutions
    def substitutions(self, cand, ref, s, controls=3):
        d, p, a = self.deviation_of(s)
        r = 1 - d
        e0 = self.exploit(cand)
        sub = self.subtree(s)
        sub_rows = self.rows(sub)
        resp_sub_rows = [i for i in sub_rows if self.g.seats[i] == r]
        out = dict(observation=int(s), label=self.labels[s], exploit=e0, subtree_states=len(sub))
        cases = {
            'upstream (deviator rows at p)': self.rows_at[p] if p >= 0 else np.zeros(0, int),
            'downstream (responder rows at s)': self.rows_at[s],
            'both': np.concatenate([self.rows_at[p], self.rows_at[s]]) if p >= 0 else self.rows_at[s],
            'subtree (all rows at s and below)': sub_rows,
            'responder subtree rows only': np.array(resp_sub_rows, int),
        }
        for k, rows in cases.items():
            e = self.exploit(self.patch(cand, ref, rows))
            out[k] = dict(exploit=e, reduction=e0 - e, rows=int(len(rows)))
        # posterior-consistent response: responder's exact BR restricted to its subtree rows vs the candidate
        prof, _, _ = self.best_response(cand, r, restrict=resp_sub_rows)
        e = self.exploit(prof)
        out['responder subtree BR vs candidate (own posterior)'] = dict(exploit=e, reduction=e0 - e)
        prof_r, _, _ = self.best_response(ref, r, restrict=resp_sub_rows)
        e = self.exploit(self.patch(cand, prof_r, resp_sub_rows))
        out['responder subtree BR vs reference (reference posterior)'] = dict(exploit=e, reduction=e0 - e)
        # negative controls: same acting seat, most-reached ordinary states outside s's ancestry/subtree
        reach = self.public_reach(cand)
        anc, node = set(), s
        while node >= 0:
            anc.add(node)
            node = int(self.b.parent[node, 0])
        pool = [o for o in np.argsort(-reach) if int(self.b.seat[o]) == r and o not in anc and o not in sub
                and o != p]
        ctl = []
        for o in pool[:controls]:
            e1 = self.exploit(self.patch(cand, ref, self.rows_at[o]))
            osub = self.rows(self.subtree(o))
            e2 = self.exploit(self.patch(cand, ref, osub))
            ctl.append(dict(observation=int(o), label=self.labels[o], public_reach=float(reach[o]),
                            downstream_reduction=e0 - e1, subtree_reduction=e0 - e2, subtree_rows=int(len(osub))))
        out['negative_controls'] = ctl
        return out

    # ---------------------------------------------------------------- full report
    def report(self, cand, ref, top=6):
        e = self.exploit(cand)
        gains = self.substitution_gains(cand, ref)
        dev = self.deviation_decomposition(cand, 'sigma-reach')
        dev_obs = np.zeros(self.nobs)
        np.add.at(dev_obs, self.b.row_obs, dev)
        br = self.g.best_responses(cand)
        reach_self = self.public_reach(cand)
        reach_ref = self.public_reach(ref)
        reach_br = []
        for seat in (0, 1):
            prof, _, _ = self.best_response(cand, seat)
            reach_br.append(self.public_reach(prof))
        cover = self.greedy_cover(cand, ref)
        order = np.argsort(-gains)
        states = []
        for o in order[:top]:
            states.append(dict(observation=int(o), label=self.labels[o], seat=int(self.b.seat[o]), gain=float(gains[o]),
                               share=float(gains[o]/e) if e > 0 else 0., deviation_mass=float(dev_obs[o]),
                               public_reach_self=float(reach_self[o]), public_reach_reference=float(reach_ref[o]),
                               public_reach_br0=float(reach_br[0][o]), public_reach_br1=float(reach_br[1][o])))
        decomp = {}
        for form in ('sigma-reach', 'br-reach'):
            dv = self.deviation_decomposition(cand, form)
            dob = np.zeros(self.nobs)
            np.add.at(dob, self.b.row_obs, dv)
            order_ = np.argsort(-dob)
            total = float(dv.sum())
            cum = np.cumsum(dob[order_])/total if total > 0 else np.zeros(self.nobs)
            decomp[form] = dict(
                total=total,
                sets={str(t): [int(x) for x in order_[:int(np.searchsorted(cum, t) + 1)]] for t in (.5, .9, .99)},
                states=[dict(observation=int(o), label=self.labels[o], mass=float(dob[o]),
                             share=float(dob[o]/total) if total > 0 else 0.) for o in order_[:top]])
        # where does the exploitability sit? shares of each additive decomposition by the reference's public reach
        for form, dd in decomp.items():
            dv = self.deviation_decomposition(cand, form)
            dob = np.zeros(self.nobs)
            np.add.at(dob, self.b.row_obs, dv)
            total = dd['total']
            dd['share_by_reference_reach'] = {
                lab: float(dob[(reach_ref >= lo) & (reach_ref < hi)].sum()/total) if total > 0 else 0.
                for lab, lo, hi in (('<1e-9', -1., 1e-9), ('1e-9..1e-6', 1e-9, 1e-6), ('1e-6..1e-3', 1e-6, 1e-3),
                                    ('>=1e-3', 1e-3, 2.))}
        # responder states entered by the best responders' main deviations (children of the top br-reach states)
        entered = []
        for st in decomp['br-reach']['states'][:top]:
            o = st['observation']
            dv = self.deviation_decomposition(cand, 'br-reach')
            rows_o = self.rows_at[o]
            i = rows_o[int(np.argmax(dv[rows_o]))]
            seat = int(self.g.seats[i])
            prof, _, _ = self.best_response(cand, seat)
            a = int(np.argmax(prof[i]))
            child = [c for c in self.children[o] if int(self.b.parent[c, 1]) == a and int(self.b.seat[c]) != seat]
            entered.append(dict(deviation_state=int(o), label=self.labels[o], row=int(i), action=a,
                                entered=[int(c) for c in child]))
        return dict(exploit=e, nashconv_parts=br.tolist(), reference_exploit=self.exploit(ref),
                    top_states=states, greedy=cover, deviation=decomp, entered=entered)


def load_policy(path, key):
    data = np.load(path, allow_pickle=False)
    return data[key]


def reference_policy(kind='q1'):
    from mmd import teacher_policy
    if kind == 'ld6':         # LD6 Q1 PDCFR+ realization average at 1e-6 (exploitability 9.9e-7)
        return np.load('results/ld6-four-quadrant/q1-pdcfr+/1e-6.npz')['deployed']
    if kind == 'q1':
        import gzip
        import torch
        from generic_neural_tree import policy
        with gzip.open('results/four-quadrant-convergence/q1/leduc/checkpoint.pt.gz', 'rb') as f:
            data = torch.load(f, weights_only=False)
        b = Benchmark('leduc')
        return policy(data['state'][2], b.game.counts)
    return teacher_policy()[0]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--keys', nargs='+', default=['early_played', 'best_played', 'final_played'])
    parser.add_argument('--reference', type=Path, help='npz with key "average" (default: the Q1 Leduc checkpoint)')
    parser.add_argument('--top', type=int, default=6)
    parser.add_argument('--mechanism', type=int, default=4, help='number of top states analysed in depth')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    an = Analysis('leduc')
    ref = load_policy(args.reference, 'average') if args.reference else reference_policy()
    out = dict(checkpoint=str(args.checkpoint), reference=str(args.reference or 'q1 checkpoint'), results={})
    data = np.load(args.checkpoint, allow_pickle=False)
    for key in args.keys:
        if key not in data:
            continue
        cand = normalize(data[key], an.g.counts)
        rep = an.report(cand, ref, args.top)
        suspects = []
        for st in rep['top_states'][:args.mechanism]:
            suspects.append(st['observation'])
        for en in rep['entered'][:args.mechanism]:
            suspects.extend(c for c in en['entered'][:1])
        suspects = list(dict.fromkeys(suspects))
        rep['mechanism'] = [an.mechanism(cand, ref, o) for o in suspects]
        rep['substitutions'] = [an.substitutions(cand, ref, o) for o in suspects]
        out['results'][key] = rep
        print_report(key, rep)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1))


def print_report(key, rep):
    print('== %s exploit %.3e (ref %.2e) greedy sets %s' % (key, rep['exploit'], rep['reference_exploit'],
                                                           {k: len(v) for k, v in rep['greedy']['sets'].items()}))
    for form, dd in rep['deviation'].items():
        print('  deviation %-11s sets %s top %s | by ref reach %s' % (
            form, {k: len(v) for k, v in dd['sets'].items()},
            ', '.join('%d %s %.0f%%' % (x['observation'], x['label'], 100*x['share']) for x in dd['states'][:4]),
            {k: round(v, 3) for k, v in dd['share_by_reference_reach'].items()}))
    for st in rep['top_states']:
        print('  obs %2d %-14s seat %d gain %.2e (%.0f%%) dev %.2e reach self %.1e ref %.1e br %.1e/%.1e' % (
            st['observation'], st['label'], st['seat'], st['gain'], 100*st['share'], st['deviation_mass'],
            st['public_reach_self'], st['public_reach_reference'], st['public_reach_br0'], st['public_reach_br1']))
    for m in rep.get('mechanism', []):
        print('  mech obs %2d %-12s <- %s a%d by %d: dev p cand %s ref %s | logerr %.1f | postTV %.2f | respTV %s | '
              'margin cur %s / brcont %s (ref %s / %s)' % (
                  m['observation'], m['label'], m['parent_label'], m['action'], m['deviator'],
                  ['%.1e' % x for x in m['deviation_probability_candidate']],
                  ['%.1e' % x for x in m['deviation_probability_reference']],
                  m['max_abs_log_reach_error'] or float('nan'), m['posterior_tv_deviator'],
                  ['%.2f' % x for x in m['response_tv']],
                  fmt(m['deterrence_margin_current_candidate']), fmt(m['deterrence_margin_brcont_candidate']),
                  fmt(m['deterrence_margin_current_reference']), fmt(m['deterrence_margin_brcont_reference'])))
    for sb in rep.get('substitutions', []):
        print('  subst obs %2d: ' % sb['observation'] + ' | '.join(
            '%s %.2e' % (k.split(' (')[0], v['reduction']) for k, v in sb.items() if isinstance(v, dict)) +
              ' | controls ' + ', '.join('%d:%.1e/%.1e' % (c['observation'], c['downstream_reduction'],
                                                           c['subtree_reduction']) for c in sb['negative_controls']))


def fmt(xs):
    return '[' + ','.join('-' if x is None else '%.3f' % x for x in xs) + ']'


if __name__ == '__main__':
    main()
