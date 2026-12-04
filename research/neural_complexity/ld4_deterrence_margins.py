# SPDX-License-Identifier: BSL-1.0
"""Exact LD4 deterrence margins of a frozen teacher (Proposition H audit).

For each public state s where seat p acts and each opponent private die d:

  M_d(s)   steering cost: opponent best-response value minus its best value among
           plans forced through s (sum of the opponent's local counterfactual
           regrets along its own path to s), in native game-value units;
  B_d(s)   current opponent best-response continuation value of its path sequence into s;
  T_d(s)   team bound: the continuation value if seat p also played to maximize the
           opponent's payoff below s (an upper bound on what any change of p's
           policy below s can give the opponent), minus B_d(s);
  r_d(s)   the opponent's teacher realization reach of its path sequence.

Proposition H: if p's policy changes only below s, the exploitability increase is
sum_d [Delta_d - M_d(s)]_+ with Delta_d <= T_d(s). States with T_d <= M_d are
deterrence-safe (any policy below s is free); states with T_d > M_d and tiny r_d
are the rare-but-exploitable states that realization weighting cannot see.
No training is performed. Single-threaded.
"""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ld4_exploiter_weights as W  # noqa: E402


def path_infosets(seat, seq, owner):
    """Opponent infosets on the path ending in sequence seq, with their forced sequence."""
    forced = {}
    while seq != 0:
        j = owner[seq]
        forced[j] = seq
        seq = seat.parent[j]
    return forced


def dp(seat, q, forced=None):
    q = np.array(q, dtype=float)
    for i in range(len(seat.parent) - 1, -1, -1):
        f, k = seat.first[i], len(seat.labels[i])
        q[seat.parent[i]] += q[forced[i]] if forced and i in forced else q[f:f + k].max()
    return q


@lru_cache(maxsize=None)
def team(bids, dice, opponent):
    """Max over all moves of the opponent's utility below public state bids (dice fixed)."""
    actor = len(bids) % 2
    last = bids[-1] if bids else -1
    best = -np.inf
    for action in tuple(range(last + 1, W.CHALLENGE)) + ((W.CHALLENGE,) if bids else ()):
        if action != W.CHALLENGE:
            v = team(bids + (action,), dice, opponent)
        else:
            quantity, face = 1 + last // W.FACES, last % W.FACES
            valid = sum(d == face or d == W.FACES - 1 for d in dice) >= quantity
            u0 = (2 * actor - 1) if valid else (1 - 2 * actor)
            v = u0 if opponent == 0 else -u0
        best = max(best, v)
    return best


def margins(path, seats, A):
    key, rows = W.load_rows(path, seats)
    x = [W.realization(s, r) for s, r in zip(seats, rows)]
    owner = [{}, {}]
    for s, seat in enumerate(seats):
        for i, (f, labels) in enumerate(zip(seat.first, seat.labels)):
            for a in range(len(labels)):
                owner[s][f + a] = i
    out = []
    for p in (0, 1):
        o = 1 - p
        q = -(A.T @ x[p]) if p == 0 else A @ x[p]
        base = dp(seats[o], q)
        br = base[0]
        by_public = {}
        for (bids, die), i in seats[p].keys.items():
            if not bids or len(seats[p].labels[i]) == 1:
                continue
            by_public.setdefault(bids, {})[die] = i
        for bids, infos in by_public.items():
            for d in range(W.FACES):
                seq = seats[p].opponent[infos[0]][d][1]
                assert all(seats[p].opponent[i][d][1] == seq for i in infos.values())
                forced = path_infosets(seats[o], seq, owner[o])
                M = br - dp(seats[o], q, forced)[0]
                B = base[seq]
                team_value = 0.
                for dp_die, i in infos.items():
                    own = x[p][seats[p].parent[i]]
                    dice = (dp_die, d) if p == 0 else (d, dp_die)
                    team_value += own / 16. * team(bids, dice, o)
                out.append(dict(seat=p, bids=list(bids), opponent_die=d, M=float(M), B=float(B),
                                T=float(team_value - B), reach=float(x[o][seq]),
                                own=[float(x[p][seats[p].parent[i]]) for _, i in sorted(infos.items())]))
    return key, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('teachers', nargs='+', help='name=path.npz')
    parser.add_argument('--groups', type=Path)
    args = parser.parse_args()
    W.args_groups = args.groups
    seats, A = W.enumerate_ld4()
    publics = W.public_states()
    obs_of = {tuple(b - 1 for b in p): i for i, p in enumerate(publics)}
    report = dict(game='ld4', teachers={})
    for spec in args.teachers:
        name, path = spec.split('=', 1)
        key, rows = margins(path, seats, A)
        for r in rows:
            r['observation'] = obs_of[tuple(r['bids'])]
        rare = [r for r in rows if r['reach'] < 1e-4]
        binding = [r for r in rows if r['T'] > r['M'] + 1e-12]
        rare_binding = [r for r in rare if r['T'] > r['M'] + 1e-12]
        safe = [r for r in rows if r['T'] <= r['M'] + 1e-12]
        summary = dict(array=key, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                       pairs=len(rows), rare_pairs=len(rare), binding_pairs=len(binding),
                       rare_binding_pairs=len(rare_binding), safe_pairs=len(safe),
                       zero_margin_pairs=sum(r['M'] <= 1e-9 for r in rows),
                       rare_zero_margin_pairs=sum(r['M'] <= 1e-9 for r in rare),
                       min_margin_ratio_rare_binding=min((r['M'] / r['T'] for r in rare_binding), default=None),
                       focus=[r for r in rows if r['observation'] in (1, 3, 67, 129, 131)],
                       rare_binding_smallest_ratio=sorted(rare_binding, key=lambda r: r['M'] / r['T'])[:10])
        report['teachers'][name] = summary
        print(name, json.dumps({k: v for k, v in summary.items()
                                if k not in ('focus', 'rare_binding_smallest_ratio')}), flush=True)
        report['teachers'][name]['all'] = rows
    args.output.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
