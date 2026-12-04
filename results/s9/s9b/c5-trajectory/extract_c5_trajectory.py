# SPDX-License-Identifier: BSL-1.0
"""Provenance extractor: C5's augmented-game solver trajectories and portfolios at research/c-series c9ae489, as data.

This script is isolated from S9. It executes C5 code (c5_efg, c5_safe, c5_proc from git), and no S9 module or test
imports or runs it. S9 reads its outputs as data only. It was authorized to settle the S9b findings on seat-1 averages
and portfolio duplicates.

    OPENBLAS_NUM_THREADS=1 nice -n 19 python -I extract_c5_trajectory.py      (from this directory)

For each instance and optimizer it writes `<instance>__<algo>.npz` and a manifest `c5_trajectory.json`.
* Information sets, in C5's order of first creation. Keys are JSON-encoded C5 keys:
  - original game: (player, private card, history);
  - frontier choice: ('F', player, (private state, frontier public state)).
* Per iteration t = 1..T_full, flattened over (infoset, action) with offsets:
  - pre-update current policy x_t (`pol_pre`): the snapshot C5 takes before seat 0's update;
  - after the full iteration (both seats): R, Z, the current policy `pol`, the unnormalized average accumulator
    `avg`, and its increment in this iteration, `avg_inc`;
  - the averaging weight w_t and the clocks: t, disc(t-1), disc(t);
  - the number of average-accumulation events per infoset in this iteration (`acc_events`). Each infoset belongs to
    one seat, so this is a per-seat count.
* At the checkpoints T = 10 / 100 / 1000 the full state is stored, together with C5's printed metrics R - V_R* for the
  average and the current iterate.
* Portfolios:
  - searcher members per type, in C5's order, with duplicates kept, as behaviour over C5 infoset keys;
  - rival witnesses per type, in order;
  - the private-type maps smap/omap and the Frontier stype/type maps;
  - the initial frontier-choice probabilities. C5 starts all regrets at zero, so these are uniform.
"""
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy

COMMIT = 'c9ae489'
FILES = ('c5_efg.py', 'c5_safe.py', 'c5_proc.py')
HERE = Path(__file__).resolve().parent
T_FULL = 200
CHECK = (10, 100, 1000)
# (game, searcher seat, eps, Tmax), exactly as c5_proc.partA; each with witnesses {bp} and complete.
INSTANCES = (('KP3', 1, .03, 1000), ('KP13', 1, .3, 300), ('KP13', 0, .03, 300), ('KP3', 0, .3, 1000))
ALGOS = ('cfr+', 'pdcfr+')


def enc(k):
    if isinstance(k, tuple):
        return [enc(x) for x in k]
    if isinstance(k, (np.integer,)):
        return int(k)
    return k


def main():
    d = Path(tempfile.mkdtemp(prefix='c5_traj_'))
    sha = {}
    for f in FILES:
        src = subprocess.run(['git', 'show', f'{COMMIT}:research/c_series/c5/{f}'], cwd=HERE, capture_output=True,
                             text=True, check=True).stdout
        (d / f).write_text(src)
        sha[f] = hashlib.sha256(src.encode()).hexdigest()
    sys.path.insert(0, str(d))
    import c5_proc as P

    class Rec(P.Solver):
        """Records C5's own state; the update rules are inherited unchanged."""

        def __init__(self, spec, algo):
            super().__init__(spec, algo)
            self.events = {}

        def _walk(self, x, upd, pi, inst, acc, frozen=None):
            sp = self.spec
            if acc is not None and not sp.terminal(x) and sp.chance(x) is None:
                p = sp.player(x)
                if p in acc[0]:
                    I = sp.infoset(x)
                    self.events[I] = self.events.get(I, 0) + 1
            return super()._walk(x, upd, pi, inst, acc, frozen)

    manifest = {'commit': COMMIT, 'source_sha256': sha, 'T_full': T_FULL, 'checkpoints': list(CHECK),
                'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__},
                'conventions': {
                    'average_weight': 'cfr+: w_t = t; pdcfr+: w_t = t**5 (raw, no fade); accumulated as avg[I] += '
                                      'w_t * pi_own * sigma at every visited history of I (see acc_events)',
                    'order': 'alternating: seat 0 walk+update, then seat 1 walk+update; x_t = snapshot before seat 0',
                    'discount': 'pdcfr+: R = max(0, disc(t-1) R + r); Z = max(0, disc(t) R + r); disc(p) = '
                                'p^2.3/(p^2.3+1); cfr+: R = max(0, R + r), policy from R'},
                'instances': []}
    for name, s, eps, Tmax in INSTANCES:
        c = P.setup(name, s, eps, 0)
        G, F = c['G'], c['F']
        scont = list(F.stype)
        splans = {J: [c['bs']] + P.bias_beh(G, s, c['bs'], scont) for J in F.stypes}
        for wname in ('{bp}', 'complete'):
            if wname == '{bp}':
                oplans = {J: [c['bo']] for J in F.types}
            else:
                oplans = {}
                for J in F.types:
                    idx = [i for i, J2 in F.type.items() if J2 == J]
                    oplans[J] = [{**c['bo'], **p} for p in P.pure_plans(G, c['o'], idx)]
            aug = P.Aug(c['g'], G, F, splans, oplans)
            O = P.Oracle(aug)
            VR = O.VR()
            ikey = lambda p, i: enc(G.iset[p][i]['key'])

            def plans_json(plans, who):
                out = []
                for J, members in plans.items():
                    rows = []
                    for m in members:
                        rows.append({json.dumps(ikey(who, i)): [float(v) for v in np.asarray(b)] for i, b in m.items()})
                    f = F.splan if who == s else F.plan
                    real = [f(m, J) for m in members]
                    dup = [[int(a), int(b)] for a in range(len(real)) for b in range(a + 1, len(real))
                           if np.array_equal(real[a], real[b])]
                    out.append({'type': enc(J), 'members': rows, 'exact_duplicate_pairs_on_type': dup,
                                'initial_probabilities': [1. / len(members)] * len(members)})
                return out

            inst = {'game': name, 'searcher': s, 'eps': eps, 'seed': 0, 'witnesses': wname, 'V_R*': float(VR),
                    'searcher_portfolio': plans_json(splans, s), 'rival_witnesses': plans_json(oplans, c['o']),
                    'smap': [[enc(k), enc(v)] for k, v in aug.smap.items()],
                    'omap': [[enc(k), enc(v)] for k, v in aug.omap.items()],
                    'stype': [[int(i), enc(J)] for i, J in F.stype.items()],
                    'type': [[int(i), enc(J)] for i, J in F.type.items()],
                    'runs': []}
            for algo in ALGOS:
                S = Rec(aug, algo)
                T = max(t for t in CHECK if t <= Tmax)
                frames, metrics = [], {}

                def state():
                    keys = list(S.R)
                    return keys, {k: (S.R[k].copy(), S.Z[k].copy(), S.avg[k].copy(),
                                      S.strat(k, len(S.R[k])).copy()) for k in keys}

                for t in range(1, T + 1):
                    pre = S.snapshot(0) if t <= T_FULL else None
                    S.events = {}
                    # one C5 iteration, split at the seat boundary using C5's own iterate() for exactness
                    before_avg = {k: v.copy() for k, v in S.avg.items()} if t <= T_FULL else None
                    S.iterate(1)
                    if t <= T_FULL:
                        keys, st = state()
                        frames.append({'t': t, 'keys': keys, 'pre': pre, 'state': st,
                                       'events': dict(S.events), 'before_avg': before_avg})
                    if t in CHECK:
                        b, bc = S.behaviour('avg'), S.behaviour('cur')
                        metrics[t] = {'avg': float(O.R(b) - VR), 'cur': float(O.R(bc) - VR)}
                        keys, st = state()
                        frames.append({'t': t, 'keys': keys, 'pre': None, 'state': st, 'events': None,
                                       'before_avg': None, 'checkpoint': True})
                # flatten
                allkeys = []
                for fr in frames:
                    for k in fr['keys']:
                        if k not in allkeys:
                            allkeys.append(k)
                width = {k: max(len(fr['state'][k][0]) for fr in frames if k in fr['state']) for k in allkeys}
                off = np.cumsum([0] + [width[k] for k in allkeys])
                n = int(off[-1])
                arrs = {f: np.full((len(frames), n), np.nan) for f in ('R', 'Z', 'avg', 'pol', 'pol_pre', 'avg_inc')}
                ev = np.zeros((len(frames), len(allkeys)), np.int64)
                ts = np.array([fr['t'] for fr in frames])
                chk = np.array([bool(fr.get('checkpoint')) for fr in frames])
                for r, fr in enumerate(frames):
                    for j, k in enumerate(allkeys):
                        if k not in fr['state']:
                            continue
                        R_, Z_, A_, P_ = fr['state'][k]
                        sl = slice(off[j], off[j] + len(R_))
                        arrs['R'][r, sl], arrs['Z'][r, sl], arrs['avg'][r, sl], arrs['pol'][r, sl] = R_, Z_, A_, P_
                        if fr['pre'] is not None and k in fr['pre']:
                            arrs['pol_pre'][r, off[j]:off[j] + len(fr['pre'][k])] = fr['pre'][k]
                        if fr['before_avg'] is not None:
                            prev = fr['before_avg'].get(k, np.zeros(0))
                            inc = A_.copy()
                            inc[:len(prev)] -= prev
                            arrs['avg_inc'][r, sl] = inc
                        if fr['events'] is not None:
                            ev[r, j] = fr['events'].get(k, 0)
                gam = 1. if algo == 'cfr+' else 5.
                w = ts.astype(float) ** gam
                fname = f"{name}_s{s}_eps{eps}_{'bp' if wname == '{bp}' else 'complete'}__{algo}.npz"
                np.savez_compressed(HERE / fname, t=ts, checkpoint=chk, weight=w,
                                    disc_prev=np.array([P.disc(t - 1) for t in ts]),
                                    disc_now=np.array([P.disc(t) for t in ts]),
                                    offsets=off, acc_events=ev, **arrs,
                                    keys=np.array([json.dumps(enc(k)) for k in allkeys]))
                inst['runs'].append({'algo': algo, 'file': fname, 'T': T, 'metrics': {str(k): v for k, v in metrics.items()}})
                print(name, s, eps, wname, algo, metrics, flush=True)
            manifest['instances'].append(inst)
    (HERE / 'c5_trajectory.json').write_text(json.dumps(manifest, indent=1) + '\n')


if __name__ == '__main__':
    main()
