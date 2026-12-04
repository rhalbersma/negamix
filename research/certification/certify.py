# SPDX-License-Identifier: BSL-1.0
"""Directional and recursive strategic certificates on sequence-form games.

Seat p is certified; o = 1 - p is the exploiter. Everything is expressed on the
exploiter's sequence form, so the opponent's imperfect information is respected
exactly: its maxima are taken per information set, never per history.

  anchor      Q  = br_dp(o, q(x_p))            accumulated anchor values
  gaps        g(J, a) = max_b Q(J, b) - Q(J, a) >= 0   (the anchor's deterrence margins)
  difference  Dacc(s) = dq(s) + sum_{K child of s} D_K,   D_K = max_a (Dacc(K, a) - g(K, a))

Theorem DC (note, A.1): Dacc(root) = BR_o(x'_p) - BR_o(x_p) exactly. Replacing any D_K by
an upper bound gives an upper bound (monotonicity), which is the recursive certificate.
"""

import numpy as np

import efg


def anchor(G, p, x_p):
    o = 1 - p
    seat = G.seats[o]
    q = efg.values(G, o, x_p)
    Q = efg.br_dp(seat, q)
    g = np.zeros(seat.sequences)
    for i, (f, k) in enumerate(zip(seat.first, seat.actions)):
        g[f:f + k] = Q[f:f + k].max() - Q[f:f + k]
    return dict(o=o, seat=seat, q=q, Q=Q, g=g)


def infoset_values(seat, Q):
    return np.array([Q[f:f + k].max() for f, k in zip(seat.first, seat.actions)])


def difference_dp(seat, dq, g, frontier=None, record=False):
    """Signed difference DP. frontier: {infoset: bound on D_K}; those subtrees are not read."""
    frontier = frontier or {}
    D = np.array(dq, dtype=float)
    Dk = np.zeros(len(seat.parent))
    skip = _below(seat, frontier) if frontier else set()
    choice = {}
    for i in range(len(seat.parent) - 1, -1, -1):
        if i in skip:
            continue
        if i in frontier:
            Dk[i] = frontier[i]
        else:
            f, k = seat.first[i], seat.actions[i]
            r = D[f:f + k] - g[f:f + k]
            a = int(np.argmax(r))
            Dk[i] = r[a]
            choice[i] = a
        D[seat.parent[i]] += Dk[i]
    if record:
        return D[0], Dk, choice, skip
    return D[0]


_below_cache = {}


def _below(seat, frontier):
    """Infosets strictly below any frontier infoset (not part of the trunk)."""
    key = (id(seat), len(seat.parent), frozenset(frontier))
    if key in _below_cache:
        return _below_cache[key]
    out = set()
    stack = []
    for i in frontier:
        f, k = seat.first[i], seat.actions[i]
        for s in range(f, f + k):
            stack.extend(seat.children[s])
    while stack:
        i = stack.pop()
        if i in out:
            continue
        out.add(i)
        f, k = seat.first[i], seat.actions[i]
        for s in range(f, f + k):
            stack.extend(seat.children[s])
    if len(_below_cache) > 4096:
        _below_cache.clear()
    _below_cache[key] = out
    return out


def influence(seat, choice, skip, frontier):
    """A subgradient of the root bound with respect to each frontier bound (0 or 1)."""
    infl_seq = np.zeros(seat.sequences)
    infl_seq[0] = 1.
    out = {}
    for i in range(len(seat.parent)):                 # parents precede children
        if i in skip:
            continue
        w = infl_seq[seat.parent[i]]
        if i in frontier:
            out[i] = w
            continue
        f = seat.first[i]
        if w and i in choice:
            infl_seq[f + choice[i]] = w
    return out


def history_br(G, p, rows_p):
    """Opponent value per history when it may condition on everything (decoupled bound)."""
    o = 1 - p
    val = [0.] * len(G.nodes)
    sign = 1. if o == 0 else -1.
    for idx in range(len(G.nodes) - 1, -1, -1):
        kind, payload, kids = G.nodes[idx]
        if kind == 'z':
            val[idx] = sign * payload
        elif kind == 'c':
            val[idx] = sum(w * val[c] for w, c in kids)
        elif kind == p:
            val[idx] = sum(rows_p[payload][a] * val[c] for a, c in kids)
        else:
            val[idx] = max(val[c] for _, c in kids)
    return val


def infoset_mass(G, p, o, x_p):
    """sum_{h in J} chance(h) * pi_p(h) for every exploiter infoset J (value scale of J)."""
    mass = np.zeros(len(G.seats[o].parent))
    for j, hist in enumerate(G.histories[o]):
        node_seq = [efg.own_sequence(G, node, p) for _, _, _, node in hist]
        mass[j] = sum(m * x_p[s] for (m, _, _, _), s in zip(hist, node_seq))
    return mass


def decoupled_values(G, p, x_p, rows_p):
    """Per exploiter infoset: sum over its histories of reach-weighted per-history BR value."""
    o = 1 - p
    hv = history_br(G, p, rows_p)
    out = np.zeros(len(G.seats[o].parent))
    for j, hist in enumerate(G.histories[o]):
        out[j] = sum(m * x_p[efg.own_sequence(G, node, p)] * hv[node] for m, _, _, node in hist)
    return out


def w1_bound(G, p, rows_anchor, rows_candidate, x_anchor):
    """Lemma W1 (#150 section 3.1): 2U sum_I own_teacher(I) c(I) TV_I, one seat, native."""
    U = max(abs(t[3]) for t in G.terminals)
    total = 0.
    for i, hist in enumerate(G.histories[p]):
        c = sum(m for m, _, _, _ in hist)
        tv = .5 * np.abs(rows_candidate[i] - rows_anchor[i]).sum()
        total += x_anchor[G.seats[p].parent[i]] * c * tv
    return 2 * U * total


def depth_frontier(G, o, depth):
    """Exploiter infosets whose public history is at least `depth` long and whose parent
    sequence lies in the trunk (shallower)."""
    seat = G.seats[o]
    out = []
    for i, pub in enumerate(seat.public):
        if len(pub) >= depth:
            par = seat.parent[i]
            if par == 0 or len(seat.public[seat.owner[par]]) < depth:
                out.append(i)
    return out


# --------------------------------------------------------------------------- movement bounds (v2)

def terminal_movement(G, p, x, xc):
    """m(s) = sum over terminals whose last exploiter sequence is s of c |delta pi_p| |u| (absolute
    per terminal: no cancellation), on the exploiter's sequences."""
    o = 1 - p
    m = np.zeros(G.seats[o].sequences)
    for z in G.terminals:
        s_p, s_o = (z[0], z[1]) if p == 0 else (z[1], z[0])
        m[s_o] += z[2] * abs(xc[s_p] - x[s_p]) * abs(z[3])
    return m


def movement_sum(seat, m):
    """S_K = sum over all descendants of m (v1; NOT dominated by W1)."""
    S = np.array(m, dtype=float)
    SK = np.zeros(len(seat.parent))
    for i in range(len(seat.parent) - 1, -1, -1):
        f, k = seat.first[i], seat.actions[i]
        SK[i] = S[f:f + k].sum()
        S[seat.parent[i]] += SK[i]
    return SK, S[0]


def movement_max(seat, m):
    """S~_K = max over exploiter plans below K of <y, m> (v2; consistent, dominated by W1)."""
    S = np.array(m, dtype=float)
    SK = np.zeros(len(seat.parent))
    for i in range(len(seat.parent) - 1, -1, -1):
        f, k = seat.first[i], seat.actions[i]
        SK[i] = S[f:f + k].max()
        S[seat.parent[i]] += SK[i]
    return SK, S[0]


def local_movement(G, p, x, rows_a, rows_c, xc):
    """L_K = U [ sum_{h in K} c(h) |pi'_p(h) - pi_p(h)|
                 + sum_{I below K} pi_p(par I) c_K(I) 2 TV_I ]   (local, incremental).
    Returns (L, updates) where updates counts (changed row, ancestor K) pairs."""
    o = 1 - p
    so, sp = G.seats[o], G.seats[p]
    U = max(abs(t[3]) for t in G.terminals)
    L = np.zeros(len(so.parent))
    for k, hist in enumerate(G.histories[o]):
        L[k] = sum(m * abs(xc[s] - x[s]) for m, _, s, _ in hist)
    updates = 0
    for i, hist in enumerate(G.histories[p]):
        tv = .5 * np.abs(rows_c[i] - rows_a[i]).sum()
        if tv == 0.:
            continue
        w = x[sp.parent[i]] * 2 * tv
        for m, _, s_o, _ in hist:
            seq = s_o
            while seq != 0:
                K = so.owner[seq]
                L[K] += m * w
                updates += 1
                seq = so.parent[K]
    return U * L, updates
