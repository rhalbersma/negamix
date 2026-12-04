# SPDX-License-Identifier: BSL-1.0
"""P2: network-side strategic sensitivity of exported policies (note v2, section 5).

Consumes policy exports. No torch, no training. Codex produces the exports from
archived checkpoints. Export format (npz), one file per checkpoint:

  groups              (rows, 2) int    (observation, private type), the repository generic row order
  <context>           (rows, A) float  deployed behavioural rows, one array per context,
                                       e.g. teacher, own, learned
  label (optional)    str              e.g. "C-repro/0 rejected fit 1", "C-lp1/0 certified"

For every checkpoint, context and seat, measured against the anchor (the teacher):
  exact        signed one-seat exploitability change (native) and half-NashConv change
  w1           Lemma W1 bound;  own_tv = sum own-reach x chance x TV;  real_tv = joint-realization-weighted TV
  rare_rows    teacher-only statistic: number of rows at teacher rare-binding public states
  localization per public state: standalone change (only that state's rows replaced)
  coordination joint change minus the sum of standalone changes
  margins      trunk-gap consumption from the exact difference recursion:
               switches (Delta > g on a non-active action) and shared-margin violations
               (every coexistent child within the gap, their sum not)
Currently implemented for LD4. Other games need the generic sequence-form exporter (D.3).
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import certify as C  # noqa: E402
import efg  # noqa: E402
from ld4_certificates import public_states  # noqa: E402


def rows_from(G, groups, array):
    pub = public_states()
    rows = [[None] * len(s.parent) for s in G.seats]
    for r, (obs, die) in enumerate(groups):
        bids = tuple(b - 1 for b in pub[obs])
        p = len(bids) % 2
        i = G.seats[p].keys[(bids, int(die))]
        row = np.array(array[r, :G.seats[p].actions[i]], dtype=float)
        rows[p][i] = row / row.sum()
    return rows


def margin_consumption(seat, dq, g, floor=1e-5):
    """Only gaps above `floor` (10x the teacher NashConv) count as margins; smaller gaps are
    teacher noise on the equilibrium support."""
    D = np.array(dq, dtype=float)
    Dk = np.zeros(len(seat.parent))
    switches, shared, consumed = 0, [], []
    for i in range(len(seat.parent) - 1, -1, -1):
        f, k = seat.first[i], seat.actions[i]
        for a in range(k):
            s = f + a
            if g[s] > floor:
                consumed.append(max(0., D[s]) / g[s])
                if D[s] > g[s]:
                    switches += 1
                    kids = [Dk[c] for c in seat.children[s]]
                    if kids and max(kids + [dq[s]]) <= g[s]:
                        shared.append(dict(infoset=int(i), action=int(a), gap=float(g[s]), total=float(D[s]),
                                           largest_child=float(max(kids))))
        Dk[i] = max(D[f + a] - g[f + a] for a in range(k))
        D[seat.parent[i]] += Dk[i]
    return dict(switches=switches, shared_violations=len(shared), shared=shared[:10],
                max_consumption=float(max(consumed, default=0.)),
                p90_consumption=float(np.percentile(consumed, 90)) if consumed else 0.)


def analyse(G, p, ra, rc, rare_publics, localize=True):
    o = 1 - p
    xa = efg.realization(G.seats[p], ra)
    xc = efg.realization(G.seats[p], rc)
    an, ca = C.anchor(G, p, xa), C.anchor(G, p, xc)
    exact = float(ca['Q'][0] - an['Q'][0])
    dq = ca['q'] - an['q']
    out = dict(exact=exact, w1=C.w1_bound(G, p, ra, rc, xa))
    own_tv = real_tv = 0.
    for i, hist in enumerate(G.histories[p]):
        tv = .5 * np.abs(rc[i] - ra[i]).sum()
        c = sum(m for m, _, _, _ in hist)
        own_tv += xa[G.seats[p].parent[i]] * c * tv
        # joint realization: chance x own x opponent (anchor opponent: the teacher's other seat)
        real_tv += sum(m * xa[sp] * OPP[o][so] for m, sp, so, _ in hist) * tv
    out['own_tv'], out['real_tv'] = own_tv, real_tv
    out['rare_rows_changed'] = sum(1 for i in range(len(ra)) if G.seats[p].public[i] in rare_publics
                                   and .5 * np.abs(rc[i] - ra[i]).sum() > 1e-9)
    out['margins'] = margin_consumption(an['seat'], dq, an['g'])
    if localize:
        by_public = {}
        for i, pub in enumerate(G.seats[p].public):
            if .5 * np.abs(rc[i] - ra[i]).sum() > 1e-12:
                by_public.setdefault(pub, []).append(i)
        standalone = {}
        for pub, idx in by_public.items():
            rr = list(ra)
            for i in idx:
                rr[i] = rc[i]
            xs = efg.realization(G.seats[p], rr)
            standalone[pub] = float(efg.br_dp(G.seats[o], efg.values(G, o, xs))[0] - an['Q'][0])
        top = sorted(standalone.items(), key=lambda kv: -kv[1])[:8]
        out['localization'] = dict(states_changed=len(by_public), top=[[list(k), v] for k, v in top],
                                   sum_standalone=float(sum(standalone.values())),
                                   coordination=float(exact - sum(standalone.values())))
    return out


OPP = None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('teacher', type=Path)
    ap.add_argument('exports', nargs='+', type=Path)
    ap.add_argument('--contexts', nargs='+', default=['deployed'])
    a = ap.parse_args()
    global OPP
    G = efg.build('ld4')
    z = np.load(a.teacher)
    anchor = rows_from(G, z['groups'], z['deployed'])
    xa = [efg.realization(s, r) for s, r in zip(G.seats, anchor)]
    OPP = xa
    rare = {}
    for r in efg.margins(G, xa):
        if r['rare'] and r['binding']:
            for i, hist in enumerate(G.histories[r['seat']]):
                if any(h[2] == r['tau'] for h in hist):
                    rare.setdefault(r['seat'], set()).add(G.seats[r['seat']].public[i])
    report = dict(teacher=str(a.teacher), checkpoints={})
    for path in a.exports:
        e = np.load(path, allow_pickle=True)
        res = dict(label=str(e['label']) if 'label' in e.files else path.stem, contexts={})
        for ctx in a.contexts:
            rc = rows_from(G, e['groups'], e[ctx])
            seats = {p: analyse(G, p, anchor[p], rc[p], rare.get(p, set())) for p in (0, 1)}
            seats['half_nashconv_change'] = .5 * (seats[0]['exact'] + seats[1]['exact'])
            res['contexts'][ctx] = seats
        report['checkpoints'][path.stem] = res
        print(path.stem, json.dumps({c: {p: {k: v for k, v in s.items() if k in ('exact', 'w1', 'own_tv', 'real_tv')}
                                         for p, s in d.items() if p in (0, 1)} for c, d in res['contexts'].items()}),
              flush=True)
    a.output.write_text(json.dumps(report, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
