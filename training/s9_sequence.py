# SPDX-License-Identifier: BSL-1.0
"""S9a: an independent sequence form over the repository's own game trees.

Built from a compiled `generic_neural_tree.Tree` (the repository representation of MP, RPS, RPS*, KP3, KP13 and of
local test games), never from the C5 engine. Provides

* per-player information sets keyed by the tree's global information-set index (= the row of a repository policy
  array) and its (observation, channel) group, which is also the native `game_info` row identity;
* sequences: sequence 0 of player p is the empty sequence, sequence 1 + off[i] + a is (infoset i, action a);
  the chance-weighted payoff matrix A (P0 utility, payoff units of the tree) with u_0 = r0' A r1;
* realization <-> behaviour conversion, with explicit zero-reach handling (a fallback behaviour, default uniform);
* exact best response per player by a bottom-up max-sum over the player's own information-set forest: value, pure
  best-response policy, per-sequence counterfactual best-response values q (the opponent's CBVs when the best
  responder is the opponent) and per-infoset values V;
* NashConv = BR_0(sigma_1) + BR_1(sigma_0) (both in the tree's units; native `exploit` is NashConv / 2);
* conversion to and from native policy arrays (rows x width) through the (observation, channel) groups;
* history action paths and region helpers (downward-closed sets of histories) used by the LP oracles.

Units: the tree's payoffs are already divided by the tree's payoff_units (1 for every game used in S9).
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class BestResponse:
    value: float                  # the best responder's value (its own units: P0 payoff, or minus P0 payoff for P1)
    policy: np.ndarray            # pure best-response behaviour rows (global rows; other player's rows uniform)
    q: np.ndarray                 # per own sequence: immediate payoff + sum of child infoset values (CBV, unnormalized)
    V: np.ndarray                 # per own information set (local index): max_a q


class SequenceForm:
    def __init__(self, tree):
        self.tree = tree
        (children, owners, info, chance, payoff, seq, reps, parent, counts, seats, width) = tree.data
        self.children, self.owners, self.info_of = children, owners, info
        self.chance, self.payoff = chance, payoff
        self.counts, self.seats, self.width = np.asarray(counts), np.asarray(seats), int(width)
        self.groups = np.asarray(tree.groups)
        self.n_info = len(self.counts)
        # ---- information sets and sequences per player (local index = rank among the player's global rows)
        self.isets = [[i for i in range(self.n_info) if self.seats[i] == p] for p in (0, 1)]
        self.local = [{i: k for k, i in enumerate(self.isets[p])} for p in (0, 1)]
        self.seq_of = [dict(), dict()]               # (global info, action) -> sequence index
        self.seq_info = [[-1], [-1]]                 # sequence -> global info (-1: empty)
        self.seq_act = [[-1], [-1]]
        self.iset_seqs = [[], []]                    # local infoset -> list of sequence indices
        for p in (0, 1):
            for i in self.isets[p]:
                seqs = []
                for a in range(self.counts[i]):
                    self.seq_of[p][(i, a)] = len(self.seq_info[p])
                    self.seq_info[p].append(i)
                    self.seq_act[p].append(a)
                    seqs.append(self.seq_of[p][(i, a)])
                self.iset_seqs[p].append(seqs)
        self.n = (len(self.seq_info[0]), len(self.seq_info[1]))
        self.parent_seq = [[], []]                   # local infoset -> parent sequence
        for p in (0, 1):
            for i in self.isets[p]:
                j, a = parent[i]
                if j >= 0 and self.seats[j] != p:
                    raise ValueError('own parent of another player')
                self.parent_seq[p].append(0 if j < 0 else self.seq_of[p][(int(j), int(a))])
                if j >= 0 and self.local[p][int(j)] >= self.local[p][i]:
                    raise ValueError('parents must precede children')
        self.child_isets = [[[] for _ in range(self.n[p])] for p in (0, 1)]
        for p in (0, 1):
            for k, s in enumerate(self.parent_seq[p]):
                self.child_isets[p][s].append(k)
        # ---- histories: parent, action, path, per-player current sequence
        nh = len(owners)
        self.h_parent = np.full(nh, -1, np.int64)
        self.h_action = np.full(nh, -1, np.int64)
        for h in range(nh):
            for a in range(children.shape[1]):
                c = children[h, a]
                if c < 0:
                    break
                self.h_parent[c], self.h_action[c] = h, a
        self.h_seq = np.zeros((2, nh), np.int64)
        self.path = [()] * nh                        # ((actor, action), ...) including chance (actor -2)
        for h in range(nh):                          # DFS preorder: parents first
            par = self.h_parent[h]
            if par < 0:
                continue
            self.h_seq[:, h] = self.h_seq[:, par]
            act = owners[par]
            if act >= 0:
                self.h_seq[act, h] = self.seq_of[act][(int(info[par]), int(self.h_action[h]))]
            self.path[h] = self.path[par] + ((int(act), int(self.h_action[h])),)
        self.iset_histories = [[] for _ in range(self.n_info)]
        for h in range(nh):
            if owners[h] >= 0:
                self.iset_histories[info[h]].append(h)
        for h in range(nh):                          # perfect recall check against the compiled sequences
            if owners[h] >= 0:
                p = owners[h]
                if self.h_seq[p, h] != self.parent_seq[p][self.local[p][info[h]]]:
                    raise ValueError('perfect recall violated')
        # ---- terminals and the payoff matrix
        self.terminals = np.array([h for h in range(nh) if owners[h] == -1], np.int64)
        t = self.terminals
        self.t_cp = np.asarray(chance)[t].astype(float)
        self.t_u = np.asarray(payoff)[t].astype(float)
        self.t_s = self.h_seq[:, t]
        self.A = csr_matrix((self.t_cp * self.t_u, (self.t_s[0], self.t_s[1])), shape=self.n)
        self.AT = csr_matrix(self.A.T)
        self.Ad = self.A.toarray()

    # ------------------------------------------------------------------------------------ strategies
    def uniform_policy(self):
        p = np.zeros((self.n_info, self.width))
        for i in range(self.n_info):
            p[i, :self.counts[i]] = 1. / self.counts[i]
        return p

    def realization(self, p, policy):
        """Player p's realization plan from a behaviour array (global rows x width)."""
        r = np.zeros(self.n[p])
        r[0] = 1.
        for k, i in enumerate(self.isets[p]):
            base = r[self.parent_seq[p][k]]
            for a, s in enumerate(self.iset_seqs[p][k]):
                r[s] = base * policy[i, a]
        return r

    def behaviour(self, p, r, fallback=None, zero=1e-300):
        """Player p's behaviour rows from a realization plan. Where the parent reach is <= `zero` the behaviour is
        undefined and taken from `fallback` (default uniform). Other players' rows come from `fallback` too."""
        out = self.uniform_policy() if fallback is None else np.array(fallback, float, copy=True)
        for k, i in enumerate(self.isets[p]):
            tot = r[self.parent_seq[p][k]]
            if tot > zero:
                seqs = self.iset_seqs[p][k]
                out[i, :len(seqs)] = np.maximum(r[seqs], 0.) / tot
        return out

    def combine(self, p, policy_p, policy_rest):
        """Profile with player p's rows from policy_p and the other rows from policy_rest."""
        out = np.array(policy_rest, float, copy=True)
        rows = self.isets[p]
        out[rows] = policy_p[rows]
        return out

    def check_realization(self, p, r, tol=1e-12):
        if abs(r[0] - 1.) > tol or np.min(r) < -tol:
            return False
        for k in range(len(self.isets[p])):
            if abs(r[self.iset_seqs[p][k]].sum() - r[self.parent_seq[p][k]]) > tol:
                return False
        return True

    # ------------------------------------------------------------------------------------ evaluation
    def payoff_vec(self, p, r_other):
        """Player p's payoff (own units) per own sequence, linear in the other player's realization."""
        return self.A @ r_other if p == 0 else -(self.AT @ r_other)

    def payoff_map(self, o):
        """Dense matrix M with payoff_vec(o, r_s) = M @ r_s."""
        return self.Ad if o == 0 else -self.Ad.T

    def best_response(self, p, r_other):
        g = self.payoff_vec(p, r_other)
        q = np.array(g, float)
        V = np.zeros(len(self.isets[p]))
        pol = self.uniform_policy()
        for k in range(len(self.isets[p]) - 1, -1, -1):
            seqs = self.iset_seqs[p][k]
            for s in seqs:
                q[s] = g[s] + sum(V[j] for j in self.child_isets[p][s])
            a = int(np.argmax(q[seqs]))
            V[k] = q[seqs[a]]
            i = self.isets[p][k]
            pol[i, :] = 0.
            pol[i, a] = 1.
        q[0] = g[0] + sum(V[j] for j in self.child_isets[p][0])
        return BestResponse(float(q[0]), pol, q, V)

    def br_value(self, p, r_other):
        return self.best_response(p, r_other).value

    def value(self, r0, r1):
        return float(r0 @ (self.A @ r1))

    def nashconv(self, r0, r1):
        return self.br_value(0, r1) + self.br_value(1, r0)

    def policy_nashconv(self, policy):
        return self.nashconv(self.realization(0, policy), self.realization(1, policy))

    def policy_brs(self, policy):
        """(BR_0 against sigma_1, BR_1 against sigma_0) of a full behaviour profile."""
        return (self.br_value(0, self.realization(1, policy)), self.br_value(1, self.realization(0, policy)))

    # ------------------------------------------------------------------------------------ native rows
    def native_map(self, info):
        """Index array m with native_row = m[global row], checked against native game_info (counts, seats)."""
        ng = [tuple(map(int, g)) for g in np.asarray(info['groups'])]
        where = {g: k for k, g in enumerate(ng)}
        if len(where) != len(ng) or len(ng) != self.n_info:
            raise ValueError('native rows are not a bijection with the tree rows')
        m = np.array([where[tuple(map(int, g))] for g in self.groups], np.int64)
        if not np.array_equal(np.asarray(info['counts'])[m], self.counts):
            raise ValueError('native action counts differ')
        if not np.array_equal(np.asarray(info['seats'])[m], self.seats):
            raise ValueError('native seats differ')
        nparents = np.asarray(info['parents'])
        for i in range(self.n_info):
            j, a = self.tree.data[7][i]
            nj, na = nparents[m[i]]
            if (j < 0) != (nj < 0) or (j >= 0 and (m[j] != nj or a != na)):
                raise ValueError('native parent sequences differ')
        return m

    def to_native(self, policy, m, width):
        out = np.zeros((self.n_info, width))
        out[m, :self.width] = policy
        return out

    def from_native(self, arr, m):
        return np.ascontiguousarray(np.asarray(arr)[m, :self.width])

    # ------------------------------------------------------------------------------------ regions
    def region(self, pred):
        """Downward-closed set of histories {h : pred(path[h])}; returned as a boolean mask, checked closed and
        consistent on information sets."""
        mask = np.array([bool(pred(pth)) for pth in self.path])
        for h in range(len(mask)):
            par = self.h_parent[h]
            if par >= 0 and mask[par] and not mask[h]:
                raise ValueError('region is not downward closed')
        for i in range(self.n_info):
            v = {mask[h] for h in self.iset_histories[i]}
            if len(v) != 1:
                raise ValueError(f'information set {i} straddles the region boundary')
        return mask

    def iset_in(self, mask, p):
        """Local infoset indices of player p inside the region."""
        return [k for k, i in enumerate(self.isets[p]) if mask[self.iset_histories[i][0]]]

    def region_sequences(self, mask, p):
        return sorted(s for k in self.iset_in(mask, p) for s in self.iset_seqs[p][k])

    def entry_histories(self, mask):
        return [h for h in range(len(mask)) if mask[h] and (self.h_parent[h] < 0 or not mask[self.h_parent[h]])]

    def root_sequences(self, mask, o):
        """Opponent sequences at the region's entry histories (Resolve's root sequences), in increasing order."""
        return sorted({int(self.h_seq[o, h]) for h in self.entry_histories(mask)})

    def entry_reach(self, mask, o, sigma, r_s):
        """pi_{-o}(sigma, K): chance x searcher reach summed over the region's entry histories under sigma."""
        s = 1 - o
        return float(sum(self.chance[h] * r_s[self.h_seq[s, h]] for h in self.entry_histories(mask)
                         if self.h_seq[o, h] == sigma))

    def region_cbv(self, mask, o, sigma, r_s):
        """Opponent o's exact counterfactual best-response value of sequence sigma restricted to region K,
        against searcher realization r_s (unnormalized: chance x searcher reach inside)."""
        br = self.best_response(o, r_s)
        return self.region_q_row(mask, o, sigma) @ np.r_[r_s, br.V]

    def region_q_row(self, mask, o, sigma):
        """Linear form of q^K_sigma in (r_s, z) where z are opponent infoset values (local indices):
        terminals in K whose opponent sequence is sigma, plus z of opponent infosets in K with parent sigma."""
        s = 1 - o
        ns, nz = self.n[s], len(self.isets[o])
        row = np.zeros(ns + nz)
        sign = 1. if o == 0 else -1.
        for k, h in enumerate(self.terminals):
            if mask[h] and self.t_s[o, k] == sigma:
                row[self.t_s[s, k]] += sign * self.t_cp[k] * self.t_u[k]
        for j in self.child_isets[o][sigma]:
            if mask[self.iset_histories[self.isets[o][j]][0]]:
                row[ns + j] += 1.
        return row
