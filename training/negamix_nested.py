"""Compositional nested strategic search with local certificates.

SPDX-License-Identifier: BSL-1.0.

A region is a union of subtrees that is closed under both players'
information sets. For a resolving seat (hero) the opponent's best response
depends on hero play inside a region only through the vector of local
responses indexed by opponent entry sequences, see docs/nested-composition.md.
All response maps here use global sequence indices for both rows (opponent
sequences) and columns (hero sequences), so a parent's map is the sum of its
prefix terms and its children's collapsed maps.
"""

from dataclasses import dataclass, field
import hashlib
from time import perf_counter

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix, csr_matrix

from generic_neural_tree import policy, strategic_step

TOLERANCE = 1e-13


class StaleCertificate(ValueError):
    """A message or map no longer matches the strategy it certifies."""


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- topology

@njit
def _ends(children):
    n = children.shape[0]
    end = np.empty(n, dtype=np.int64)
    for h in range(n-1, -1, -1):
        end[h] = h+1
        for c in children[h]:
            if c < 0:
                break
            end[h] = end[c]
    return end


@dataclass
class Topology:
    end: np.ndarray
    parent: np.ndarray
    members: list
    nseq: int

    @staticmethod
    def of(game):
        children, owners, info = game.data[:3]
        parent = np.full(len(owners), -1, dtype=np.int64)
        for h in range(len(owners)):
            cs = children[h]
            parent[cs[cs >= 0]] = h
        members = [[] for _ in game.counts]
        for h in np.flatnonzero(owners >= 0):
            members[info[h]].append(h)
        return Topology(_ends(children), parent, [np.array(m) for m in members],
                        1+len(game.counts)*game.data[-1])


@dataclass
class Region:
    roots: np.ndarray
    mask: np.ndarray
    infos: np.ndarray
    key: str = ''

    def __post_init__(self):
        self.key = digest(self.roots)[:16]


def close_region(game, topo, roots):
    """Smallest union of subtrees containing roots and closed under information sets."""
    owners, info = game.data[1], game.data[2]
    roots = set(int(r) for r in roots)
    while True:
        ordered = sorted(roots)
        kept, reach = [], -1
        for r in ordered:
            if r >= reach:
                kept.append(r)
                reach = topo.end[r]
        roots = set(kept)
        mask = np.zeros(len(owners), dtype=bool)
        for r in kept:
            mask[r:topo.end[r]] = True
        infos = np.unique(info[mask & (owners >= 0)])
        added = False
        for i in infos:
            for m in topo.members[i]:
                if not mask[m]:
                    roots.add(int(m))
                    added = True
        if not added:
            return Region(np.array(kept, dtype=np.int64), mask, infos)


@dataclass
class Layout:
    region: Region
    depth: int
    nodes: np.ndarray
    kinds: np.ndarray
    live: np.ndarray
    cuts: np.ndarray
    children: list = field(default_factory=list)


def region_layout(game, topo, region, depth):
    """Balanced relative-depth prefix of a region and its closed child regions."""
    children, owners, info = game.data[:3]
    index = np.flatnonzero(region.mask)
    rel = np.zeros(len(owners), dtype=np.int64)
    isroot = np.zeros(len(owners), dtype=bool)
    isroot[region.roots] = True
    for h in index:
        if not isroot[h]:
            p = topo.parent[h]
            rel[h] = rel[p] + (owners[p] >= 0)
    decision = index[owners[index] >= 0]
    full = int(rel[index].max()) if len(index) else 0
    limit = full if depth is None else min(depth, full)
    lo = np.full(len(game.counts), -1, dtype=np.int64)
    hi = np.full(len(game.counts), -1, dtype=np.int64)
    for h in decision:
        i = info[h]
        lo[i] = rel[h] if lo[i] < 0 else min(lo[i], rel[h])
        hi[i] = max(hi[i], rel[h])
    while True:
        split = lo[(lo >= 0) & (lo < limit) & (hi >= limit)]
        if not len(split):
            break
        limit = int(split.min())
    nodes, kinds, cuts = [], [], []
    skip = -1
    for h in index:
        if h < skip:
            continue
        nodes.append(h)
        if owners[h] >= 0 and rel[h] == limit:
            kinds.append(-3)
            cuts.append(h)
            skip = topo.end[h]
        else:
            kinds.append(owners[h])
    nodes, kinds = np.array(nodes, dtype=np.int64), np.array(kinds, dtype=np.int64)
    live = np.unique(info[nodes[kinds >= 0]])
    layout = Layout(region, limit, nodes, kinds, live, np.array(cuts, dtype=np.int64))
    layout.children = child_regions(game, topo, layout)
    return layout


def child_regions(game, topo, layout):
    """Partition the cutoff frontier into the finest closed child regions."""
    cuts = layout.cuts
    if not len(cuts):
        return []
    owners, info = game.data[1], game.data[2]
    parent = list(range(len(cuts)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = {}
    for k, c in enumerate(cuts):
        span = np.arange(c, topo.end[c])
        for i in np.unique(info[span[owners[span] >= 0]]):
            if i in first:
                parent[find(k)] = find(first[i])
            else:
                first[i] = k
    groups = {}
    for k in range(len(cuts)):
        groups.setdefault(find(k), []).append(cuts[k])
    result = []
    for g in sorted(groups.values(), key=min):
        region = close_region(game, topo, g)
        if not np.array_equal(np.sort(region.roots), np.sort(g)):
            raise AssertionError('cutoff frontier is not information-set closed')
        result.append(region)
    return result


# ------------------------------------------------------- sequence algebra

@njit
def realization(p, seats, parents, counts, width, seat):
    """Global sequence-form realization of one seat (index 0 is the empty sequence)."""
    x = np.zeros(1+len(counts)*width)
    x[0] = 1.
    for i in range(len(counts)):
        if seats[i] != seat:
            continue
        j, a = parents[i]
        mass = x[0] if j < 0 else x[1+j*width+a]
        for k in range(counts[i]):
            x[1+i*width+k] = mass*p[i, k]
    return x


def seq_index(pair, width):
    j, a = pair
    return 0 if j < 0 else 1+j*width+a


def entry_sequences(game, region, seat):
    """Distinct own sequences of `seat` at the region roots."""
    seq, width = game.data[5], game.data[-1]
    return np.unique([seq_index(seq[seat, h], width) for h in region.roots])


def opponent_entries(game, region, hero):
    """Opponent sequences outside the region into which region values aggregate."""
    owners, info, seq, parents, seats, width = (game.data[1], game.data[2], game.data[5],
                                                game.data[7], game.data[9], game.data[-1])
    inside = np.zeros(len(game.counts), dtype=bool)
    inside[region.infos] = True
    out = set()
    for h in np.flatnonzero(region.mask & (owners == -1)):
        j, a = seq[1-hero, h]
        if j < 0 or not inside[j]:
            out.add(seq_index((j, a), width))
    for i in region.infos:
        if seats[i] == hero:
            continue
        j, a = parents[i]
        if j < 0 or not inside[j]:
            out.add(seq_index((j, a), width))
    return np.array(sorted(out), dtype=np.int64)


@njit
def _map_entries(children, owners, info, chance, payoff, seq, nodes, kinds, isroot,
                 live_hero, p, hero, width):
    n = len(owners)
    keys = np.zeros(n, dtype=np.int64)
    factors = np.ones(n)
    row = np.empty(len(nodes), dtype=np.int64)
    col = np.empty_like(row)
    data = np.empty(len(nodes))
    size = 0
    for t in range(len(nodes)):
        h, kind = nodes[t], kinds[t]
        if isroot[h]:
            j, a = seq[hero, h]
            keys[h] = 0 if j < 0 else 1+j*width+a
            factors[h] = 1.
        if kind == -3:
            continue
        if kind == -1:
            j, a = seq[1-hero, h]
            row[size] = 0 if j < 0 else 1+j*width+a
            col[size] = keys[h]
            data[size] = (2*hero-1)*chance[h]*payoff[h]*factors[h]
            size += 1
            continue
        for a in range(children.shape[1]):
            c = children[h, a]
            if c < 0:
                break
            keys[c] = keys[h]
            factors[c] = factors[h]
            if owners[h] == hero:
                i = info[h]
                if live_hero[i]:
                    keys[c] = 1+i*width+a
                else:
                    factors[c] *= p[i, a]
    return row[:size], col[:size], data[:size]


def _sparse(game, topo, r, c, v):
    m = coo_matrix((v, (r, c)), shape=(topo.nseq, topo.nseq)).tocsr()
    m.sum_duplicates()
    m.eliminate_zeros()
    return m


def hero_rows(game, region, hero):
    return region.infos[game.seats[region.infos] == hero]


@dataclass
class ResponseMap:
    """Sparse opponent-payoff map: rows opponent sequences, columns hero sequences."""
    hero: int
    matrix: csr_matrix
    covered: np.ndarray      # hero information sets whose play is folded into coefficients
    version: str
    histories: int = 0       # explicit histories traversed to build it

    def check(self, p):
        if digest(p[self.covered]) != self.version:
            raise StaleCertificate('response map covers a changed continuation')


def explicit_map(game, topo, region, nodes, kinds, live, p, hero):
    """Reference construction by traversing the given region histories."""
    children, owners, info, chance, payoff, seq = game.data[:6]
    width = game.data[-1]
    live_hero = np.zeros(len(game.counts), dtype=bool)
    live_hero[live[game.seats[live] == hero]] = True
    isroot = np.zeros(len(owners), dtype=bool)
    isroot[region.roots] = True
    r, c, v = _map_entries(children, owners, info, chance, payoff, seq, nodes, kinds,
                           isroot, live_hero, p, hero, width)
    covered = np.setdiff1d(hero_rows(game, region, hero), np.flatnonzero(live_hero))
    return ResponseMap(hero, _sparse(game, topo, r, c, v), covered,
                       digest(p[covered]), int(np.count_nonzero(kinds != -3)))


def full_region_nodes(game, region):
    nodes = np.flatnonzero(region.mask)
    return nodes, game.data[1][nodes]


def collapse(game, topo, region, model, p):
    """Fold the region's own editable hero rows into entry-sequence columns."""
    hero = model.hero
    seats, parents, counts, width = game.data[9], game.data[7], game.data[8], game.data[-1]
    rows = np.setdiff1d(hero_rows(game, region, hero), model.covered)
    inside = np.zeros(len(game.counts), dtype=bool)
    inside[rows] = True
    owner = np.arange(topo.nseq)      # column -> entry column
    scale = np.ones(topo.nseq)
    for i in rows:                    # increasing ids: parents first
        j, a = parents[i]
        src = seq_index((j, a), width)
        for k in range(counts[i]):
            col = 1+i*width+k
            owner[col] = owner[src] if (j >= 0 and inside[j]) else src
            scale[col] = (scale[src] if (j >= 0 and inside[j]) else 1.)*p[i, k]
    m = model.matrix.tocoo()
    folded = _sparse(game, topo, m.row, owner[m.col], m.data*scale[m.col])
    covered = hero_rows(game, region, hero)
    return ResponseMap(hero, folded, covered, digest(p[covered]), 0)


def prefix_map(game, topo, layout, p, hero, kids):
    """Prefix terminals traversed explicitly plus children's collapsed maps."""
    model = explicit_map(game, topo, layout.region, layout.nodes, layout.kinds, layout.live, p, hero)
    total = model.matrix
    covered = [model.covered]
    for kid in kids:
        kid.check(p)
        total = total + kid.matrix
        covered.append(kid.covered)
    covered = np.unique(np.concatenate(covered)) if covered else covered
    return ResponseMap(hero, total.tocsr(), covered, digest(p[covered]), model.histories)


# ------------------------------------------------------- local security

@njit
def _aggregate(b, d, opp_infos, parents, counts, width):
    """Opponent best-response backup restricted to the given infosets (descending ids)."""
    v = b.copy()
    g = d.copy()
    for i in opp_infos:
        base = 1+i*width
        k = base
        for a in range(1, counts[i]):
            c = base+a
            if v[c] > v[k] or (v[c] == v[k] and g[c] > g[k]):
                k = c
        j, a = parents[i]
        dest = 0 if j < 0 else 1+j*width+a
        v[dest] += v[k]
        g[dest] += g[k]
    return v, g


@njit
def _aggregate_flat(v, g, starts, flat, dest):
    """Same backup as _aggregate on a compressed local index space."""
    v = v.copy()
    g = g.copy()
    for k in range(len(dest)):
        best = flat[starts[k]]
        for j in range(starts[k]+1, starts[k+1]):
            c = flat[j]
            if v[c] > v[best] or (v[c] == v[best] and g[c] > g[best]):
                best = c
        v[dest[k]] += v[best]
        g[dest[k]] += g[best]
    return v, g


class LocalProblem:
    """A region's certification problem restricted to its own rows and columns.

    Maps keep global sequence labels for composition; evaluation runs on the
    local support so its cost scales with the region, not the game.
    """

    def __init__(self, matrix, opp_infos, opponents, parents, counts, width):
        m = matrix.tocsr()
        need = set(np.flatnonzero(np.diff(m.indptr)).tolist()) | set(int(s) for s in opponents)
        for i in opp_infos:
            need.update(range(1+i*width, 1+i*width+counts[i]))
            need.add(seq_index(parents[i], width))
        self.rows = np.array(sorted(need), dtype=np.int64)
        local = {r: k for k, r in enumerate(self.rows)}
        self.cols = np.unique(m.indices)
        self.matrix = m[self.rows][:, self.cols].tocsr()
        starts, flat, dest = [0], [], []
        for i in opp_infos:
            flat += [local[1+i*width+a] for a in range(counts[i])]
            starts.append(len(flat))
            dest.append(local[seq_index(parents[i], width)])
        self.starts = np.array(starts, dtype=np.int64)
        self.flat = np.array(flat, dtype=np.int64)
        self.dest = np.array(dest, dtype=np.int64)
        self.opponents = np.array([local[int(s)] for s in opponents], dtype=np.int64)
        self.size = self.matrix.nnz + len(self.rows)

    def product(self, x):
        return self.matrix @ x[self.cols]

    def values(self, b, d=None):
        v, g = _aggregate_flat(b, np.zeros_like(b) if d is None else d, self.starts, self.flat, self.dest)
        return v[self.opponents], g[self.opponents]


def opponent_infos(game, region, hero):
    infos = region.infos[game.seats[region.infos] != hero]
    return np.sort(infos)[::-1].copy()


def local_values(game, region, hero, b, d=None):
    if d is None:
        d = np.zeros_like(b)
    return _aggregate(b, d, opponent_infos(game, region, hero), game.data[7], game.counts,
                      game.data[-1])


# ----------------------------------------------------------- messages

@dataclass
class Message:
    """Downward boundary message for one seat of one region."""
    region: str
    hero: int
    entries: np.ndarray       # hero entry sequences (global indices)
    reach: np.ndarray         # hero absolute realization of those sequences
    opponents: np.ndarray     # opponent entry sequences (global indices)
    window: np.ndarray        # permitted local response per opponent entry
    weight: np.ndarray        # objective weight (opponent best-response path)
    version: str = ''
    request: np.ndarray = None  # optional target per opponent entry (search priority, not safety)

    def seal(self):
        self.version = digest(self.entries, self.reach, self.opponents, self.window, self.weight)
        return self

    def check(self, game, p):
        if digest(self.entries, self.reach, self.opponents, self.window, self.weight) != self.version:
            raise StaleCertificate('boundary message was modified after issue')
        x = realization(p, game.seats, game.data[7], game.counts, game.data[-1], self.hero)
        if not np.array_equal(x[self.entries], self.reach):
            raise StaleCertificate('incoming reach changed since the message was issued')


def root_message(game, topo, region, p, hero):
    """Root window: the opponent's current best-response value (monotone invariant)."""
    x = realization(p, game.seats, game.data[7], game.counts, game.data[-1], hero)
    full = explicit_map(game, topo, region, *full_region_nodes(game, region),
                        np.empty(0, dtype=np.int64), p, hero)
    v, _ = local_values(game, region, hero, full.matrix @ x)
    opp = opponent_entries(game, region, hero)
    return Message(region.key, hero, entry_sequences(game, region, hero),
                   x[entry_sequences(game, region, hero)], opp, v[opp].copy(),
                   np.ones(len(opp))).seal()


def child_messages(game, layout, msg, p, prefix_terms, kid_maps, mode='gap'):
    """Top-down window allocation from a parent's message to its children.

    `prefix_terms` is the parent's prefix-only map and kid_maps the children's
    collapsed maps for the same hero. In `tight` mode every contributor keeps
    its current value. In `gap` mode a non-best opponent action may rise to the
    infoset maximum, and summed contributions share the slack equally.
    """
    hero = msg.hero
    width, parents, counts, seats = game.data[-1], game.data[7], game.counts, game.seats
    x = realization(p, seats, parents, counts, width, hero)
    kid_values = []
    total = prefix_terms.matrix @ x
    for region, m in zip(layout.children, kid_maps):
        v, _ = local_values(game, region, hero, m.matrix @ x)
        e = np.zeros_like(v)
        opp = opponent_entries(game, region, hero)
        e[opp] = v[opp]
        kid_values.append((opp, e))
        total += e
    pre_opp = layout.live[seats[layout.live] != hero]
    agg, _ = _aggregate(total, np.zeros_like(total), np.sort(pre_opp)[::-1].copy(),
                        parents, counts, width)
    window = np.full(len(total), np.nan)
    weight = np.zeros(len(total))
    window[msg.opponents] = msg.window
    weight[msg.opponents] = msg.weight
    if np.any(agg[msg.opponents] > msg.window + TOLERANCE*max(1., np.abs(msg.window).max())):
        raise AssertionError('incumbent violates its inherited window')
    infos_at = {}
    for i in pre_opp:
        infos_at.setdefault(seq_index(parents[i], width), []).append(i)
    kids_at = {}
    for k, (opp, _) in enumerate(kid_values):
        for s in opp:
            kids_at.setdefault(int(s), []).append(k)
    kid_window = [dict() for _ in kid_values]
    kid_weight = [dict() for _ in kid_values]
    target = np.full(len(total), np.inf)
    kid_target = [dict() for _ in kid_values]
    requested = msg.request is not None
    if requested:
        target[msg.opponents] = msg.request
    order = list(msg.opponents) + [1+i*width+a for i in np.sort(pre_opp) for a in range(counts[i])]
    for s in order:
        s = int(s)
        if np.isnan(window[s]):
            raise AssertionError('window missing for an opponent sequence')
        holders = infos_at.get(s, []), kids_at.get(s, [])
        n = len(holders[0]) + len(holders[1])
        slack = max(0., window[s] - agg[s]) if mode == 'gap' else 0.
        share = slack/n if n else 0.
        # Requests: a max node passes its target to every action; a summed
        # sequence splits its deficit equally among the holders that can move.
        deficit = max(0., agg[s] - target[s]) if requested else 0.
        cut = deficit/n if n else 0.
        for i in holders[0]:
            base = 1+i*width
            best = base + int(np.argmax(agg[base:base+counts[i]]))
            value = agg[base:base+counts[i]].max()
            for a in range(counts[i]):
                c = base+a
                window[c] = value + share if mode == 'gap' else agg[c]
                weight[c] = weight[s] if c == best else 0.
                target[c] = value - cut
        for k in holders[1]:
            kid_window[k][s] = kid_values[k][1][s] + share
            kid_weight[k][s] = weight[s]
            kid_target[k][s] = kid_values[k][1][s] - cut
    messages = []
    for k, region in enumerate(layout.children):
        opp = kid_values[k][0]
        entries = entry_sequences(game, region, hero)
        m = Message(region.key, hero, entries, x[entries], opp,
                    np.array([kid_window[k][int(s)] for s in opp]),
                    np.array([kid_weight[k][int(s)] for s in opp])).seal()
        if requested:
            m.request = np.array([kid_target[k][int(s)] for s in opp])
            m.current = np.array([kid_values[k][1][int(s)] for s in opp])
        messages.append(m)
    return messages


# ------------------------------------------------------ certification

def _behavior(p, xmix, rows, parents, counts, width):
    out = p.copy()
    for i in rows:
        base = 1+i*width
        mass = xmix[base:base+counts[i]]
        total = mass.sum()
        if total > 0.:
            out[i, :counts[i]] = mass/total
    return out


@dataclass
class Certificate:
    accepted: bool
    fraction: float
    before: np.ndarray
    after: np.ndarray
    window: np.ndarray
    evaluations: int
    scout: str = ''
    size: int = 0


def certify_region(game, region, model, msg, incumbent, candidate, rows, weight_floor=1e-2,
                   steps=30, scout=False, monotone=False, window_steps=20):
    """Choose a realization segment point that keeps every local response in its window.

    Returns the accepted behavior (incumbent on rejection). The objective is the
    weighted sum of local responses with weights from the opponent's current
    best-response path plus a small floor.
    """
    model.check(incumbent)
    msg.check(game, incumbent)
    hero = model.hero
    if not np.array_equal(candidate[model.covered], incumbent[model.covered]):
        raise StaleCertificate('candidate edits a covered continuation')
    seats, parents, counts, width = game.seats, game.data[7], game.counts, game.data[-1]
    x0 = realization(incumbent, seats, parents, counts, width, hero)
    z = realization(candidate, seats, parents, counts, width, hero)
    cols = np.zeros(len(x0), dtype=bool)
    for i in rows:
        cols[1+i*width:1+i*width+counts[i]] = True
    z = np.where(cols, z, x0)
    opp_infos = opponent_infos(game, region, hero)
    w = msg.weight + weight_floor
    local = LocalProblem(model.matrix, opp_infos, msg.opponents, parents, counts, width)
    b0 = local.product(x0)
    delta = local.product(z - x0)
    calls = [0]

    def evaluate(t):
        calls[0] += 1
        return local.values(b0 + t*delta, delta)

    scale = TOLERANCE*max(1., float(np.abs(msg.window).max()) if len(msg.window) else 1.)
    e0, g0 = evaluate(0.)
    if np.any(e0 > msg.window + scale):
        raise AssertionError('incumbent violates the inherited window')
    window = np.minimum(msg.window, e0) if monotone else msg.window
    if not len(rows):
        return incumbent, Certificate(False, 0., e0, e0, window, calls[0], '', local.size)
    e1, _ = evaluate(1.)
    if scout:
        # Convexity along the segment gives three outcomes without a line search.
        if np.all(e1 <= window) and w @ e1 < w @ e0:
            xo = realization(candidate, seats, parents, counts, width, hero)
            xo = np.where(cols, xo, x0)
            out = _behavior(incumbent, xo, rows, parents, counts, width)
            xo = realization(out, seats, parents, counts, width, hero)
            v, _ = local.values(local.product(xo))
            calls[0] += 1
            if np.all(v <= window + scale) and w @ v <= w @ e0:
                return out, Certificate(True, 1., e0, v, window, calls[0], 'accept', local.size)
        if w @ g0 >= 0.:
            return incumbent, Certificate(False, 0., e0, e0, window, calls[0], 'reject', local.size)
        tag = 'inconclusive'
    else:
        tag = ''
    tmax = 1.
    if np.any(e1 > window):
        lo, hi = 0., 1.
        for _ in range(window_steps):
            mid = .5*(lo+hi)
            em, _ = evaluate(mid)
            if np.any(em > window):
                hi = mid
            else:
                lo = mid
        tmax = lo
    best_t, best = 0., float(w @ e0)
    if tmax > 0.:
        # Convex piecewise-linear objective: intersect supporting lines and stop
        # once an evaluated point meets the tangent lower bound (cf. PR #30).
        e_lo, g_lo = e0, g0
        f_lo, s_lo, lo = float(w @ e_lo), float(w @ g_lo), 0.
        e_hi, g_hi = evaluate(tmax)
        f_hi, s_hi, hi = float(w @ e_hi), float(w @ g_hi), tmax
        if f_hi < best:
            best_t, best = tmax, f_hi
        tol = 1e-15*max(1., abs(best))
        if s_lo < 0. and s_hi > 0.:
            for _ in range(steps):
                if s_hi != s_lo:
                    t = (f_hi - s_hi*hi - f_lo + s_lo*lo)/(s_lo - s_hi)
                else:
                    t = .5*(lo+hi)
                if not lo < t < hi:
                    t = .5*(lo+hi)
                et, gt = evaluate(t)
                f, slope = float(w @ et), float(w @ gt)
                if f < best:
                    best_t, best = t, f
                if f <= max(f_lo + s_lo*(t-lo), f_hi + s_hi*(t-hi)) + tol:
                    break
                if slope < 0.:
                    lo, f_lo, s_lo = t, f, slope
                elif slope > 0.:
                    hi, f_hi, s_hi = t, f, slope
                else:
                    break
    if best_t == 0.:
        return incumbent, Certificate(False, 0., e0, e0, window, calls[0], tag, local.size)
    xmix = (1.-best_t)*x0 + best_t*z
    out = _behavior(incumbent, xmix, rows, parents, counts, width)
    xo = realization(out, seats, parents, counts, width, hero)
    after, _ = local.values(local.product(xo))
    if np.any(after > window + scale) or w @ after > w @ e0:
        return incumbent, Certificate(False, 0., e0, e0, window, calls[0]+1, tag, local.size)
    return out, Certificate(True, best_t, e0, after, window, calls[0]+1, tag, local.size)


def prune(model, floor):
    """Drop coefficients below `floor`; return the approximate map and |A - A~|."""
    kept = model.matrix.copy()
    kept.data[np.abs(kept.data) < floor] = 0.
    kept.eliminate_zeros()
    error = abs(model.matrix - kept).tocsr()
    return ResponseMap(model.hero, kept, model.covered, model.version, model.histories), error


def certify_approximate(game, region, model, error, msg, incumbent, candidate, rows, ledger_mode):
    """Accept the full candidate from an approximate map and an entrywise error envelope.

    The recursion applied to error @ x bounds the componentwise error of every
    local response. Conservative mode accepts only if the bound fits the window
    (exactly safe). Ledger mode accepts on the approximate value and returns the
    worst possible window excess, which bounds the global best-response increase.
    """
    model.check(incumbent)
    msg.check(game, incumbent)
    hero = model.hero
    seats, parents, counts, width = game.seats, game.data[7], game.counts, game.data[-1]
    infos = opponent_infos(game, region, hero)
    x0 = realization(incumbent, seats, parents, counts, width, hero)
    out = incumbent.copy()
    out[rows] = candidate[rows]
    z = realization(out, seats, parents, counts, width, hero)
    zero = np.zeros(len(z))
    approx = lambda x: _aggregate(model.matrix @ x, zero, infos, parents, counts, width)[0][msg.opponents]
    bound = lambda x: _aggregate(error @ x, zero, infos, parents, counts, width)[0][msg.opponents]
    e0, e1, eps1 = approx(x0), approx(z), bound(z)
    w = msg.weight + 1e-2
    if not len(rows) or w @ e1 >= w @ e0:
        return incumbent, False, 0.
    if ledger_mode:
        if np.any(e1 > msg.window):
            return incumbent, False, 0.
        return out, True, float(np.sum(np.maximum(0., e1 + eps1 - msg.window)))
    if np.any(e1 + eps1 > msg.window):
        return incumbent, False, 0.
    return out, True, 0.


def region_lp(game, region, model, msg, incumbent, rows, weight_floor=1e-2):
    """Diagnostic ceiling: exact window-constrained minimizer for one region's prefix rows.

    Variables are the hero's realization of the editable prefix sequences and one
    value per opponent information set in the region. Entry sequences are fixed
    at the incumbent's reach. Returns the behavior (incumbent where the LP fails
    or own reach is zero) and the LP status.
    """
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix

    hero = model.hero
    seats, parents, counts, width = game.seats, game.data[7], game.counts, game.data[-1]
    x0 = realization(incumbent, seats, parents, counts, width, hero)
    cols = [1+i*width+a for i in rows for a in range(counts[i])]
    var = {c: k for k, c in enumerate(cols)}
    foe = np.sort(region.infos[seats[region.infos] != hero])
    vj = {i: len(cols)+k for k, i in enumerate(foe)}
    size = len(cols)+len(foe)
    fixed = x0.copy()
    fixed[cols] = 0.
    base = model.matrix @ fixed          # constant part from entry sequences
    sub = model.matrix[:, cols].tocsr()  # variable part
    children = {}
    for i in foe:
        children.setdefault(seq_index(parents[i], width), []).append(i)

    def row_expr(seq):
        coef = np.zeros(size)
        r = sub[seq]
        coef[r.indices] = r.data
        for j in children.get(seq, []):
            coef[vj[j]] += 1.
        return coef, base[seq]

    eq = lil_matrix((len(rows), size))
    beq = np.zeros(len(rows))
    for k, i in enumerate(rows):
        for a in range(counts[i]):
            eq[k, var[1+i*width+a]] = 1.
        src = seq_index(parents[i], width)
        if src in var:
            eq[k, var[src]] = -1.
        else:
            beq[k] = x0[src]
    ub, bub = [], []
    for i in foe:
        for a in range(counts[i]):
            coef, const = row_expr(1+i*width+a)
            coef[vj[i]] -= 1.
            ub.append(coef)
            bub.append(-const)
    objective = np.zeros(size)
    for s, wt, cap in zip(msg.opponents, msg.weight + weight_floor, msg.window):
        coef, const = row_expr(int(s))
        objective += wt*coef
        ub.append(coef)
        bub.append(cap - const)
    bounds = [(0., None)]*len(cols) + [(None, None)]*len(foe)
    res = linprog(objective, A_ub=np.array(ub) if ub else None, b_ub=np.array(bub) if ub else None,
                  A_eq=eq.tocsr() if len(rows) else None, b_eq=beq if len(rows) else None,
                  bounds=bounds, method='highs')
    if not res.success:
        return incumbent, int(res.status)
    xmix = x0.copy()
    xmix[cols] = np.maximum(0., res.x[:len(cols)])
    return _behavior(incumbent, xmix, rows, parents, counts, width), int(res.status)


# ------------------------------------------------------ local optimizer

@njit
def local_recurse(tree, nodes, kinds, init_reach, p, fixed, seat):
    """Counterfactual values on a region prefix; init_reach presets opponent reach at roots."""
    children, actors, info, chance, payoff, _, _, _, counts, _, width = tree
    values = np.zeros(len(actors))
    reach = init_reach.copy()
    q = np.zeros((len(counts), width))
    for j in range(len(nodes)):
        h, kind = nodes[j], kinds[j]
        if kind == -1 or kind == -3:
            continue
        for a in range(children.shape[1]):
            c = children[h, a]
            if c < 0:
                break
            reach[c] = reach[h]
            if kind == 1-seat:
                reach[c] *= p[info[h], a]
    for j in range(len(nodes)-1, -1, -1):
        h, kind = nodes[j], kinds[j]
        if kind == -1:
            values[h] = payoff[h]
            continue
        if kind == -3:
            values[h] = fixed[h]
            continue
        total = 0.
        for a in range(children.shape[1]):
            c = children[h, a]
            if c < 0:
                break
            if kind == -2:
                total += chance[c]/chance[h]*values[c]
            else:
                total += p[info[h], a]*values[c]
                if kind == seat:
                    q[info[h], a] += (1-2*seat)*chance[h]*reach[h]*values[c]
        values[h] = total
    return q, values


def history_reach(game, p, seat, histories):
    """Own absolute action reach of `seat` at the given histories (sequence lookup)."""
    x = realization(p, game.seats, game.data[7], game.counts, game.data[-1], seat)
    seq, width = game.data[5], game.data[-1]
    out = np.zeros(len(game.data[1]))
    for h in histories:
        out[h] = x[seq_index(seq[seat, h], width)]
    return out


@njit
def _step_rows(regret, p, q, counts, mask, seat, discounted, rowsteps):
    """CFR+ or signed DCFR step with a per-information-set iteration index."""
    for i in range(len(p)):
        if mask[i] != seat:
            continue
        t = rowsteps[i]
        pos = t**1.5/(1.+t**1.5) if discounted else 1.
        neg = t**.5/(1.+t**.5) if discounted else 1.
        n = counts[i]
        mean = 0.
        for a in range(n):
            mean += p[i, a]*q[i, a]
        for a in range(n):
            u = regret[i, a] + q[i, a] - mean
            if discounted:
                u *= pos if u > 0. else neg
            else:
                u = max(0., u)
            regret[i, a] = u


@dataclass
class LocalState:
    """Search-local optimizer memory, stored per information set.

    Rows are disjoint across regions at any fixed depth, so one table can be
    shared by all regions and survives a change of the region partition.
    `rowsteps` is each row's own CFR iteration index.
    """
    regrets: np.ndarray
    average: np.ndarray
    weights: np.ndarray
    rowsteps: np.ndarray
    traversals: int = 0

    @staticmethod
    def empty(shape):
        return LocalState(np.zeros(shape), np.zeros(shape), np.zeros(shape[0]),
                          np.zeros(shape[0], dtype=np.int64))

    def transfer(self, rows, rule, gamma):
        """Apply a re-entry rule before a region resumes after its objective changed."""
        if rule == 'restart':
            self.regrets[rows] = 0.
            self.average[rows] = 0.
            self.weights[rows] = 0.
            self.rowsteps[rows] = 0
        elif rule == 'discount':
            self.regrets[rows] *= gamma
            self.average[rows] *= gamma
            self.weights[rows] *= gamma
        elif rule != 'keep':
            raise ValueError('transfer rule must be restart, keep or discount')


def local_optimize(game, layout, incumbent, fixed, budget, discounted, warm, state=None,
                   pseudomass=.1):
    """Alternating CFR+/DCFR on the region prefix with fixed cutoff values.

    Fresh rows (rowsteps == 0) start from the incumbent with regret pseudomass
    (warm) or uniformly with zero regret (cold). Rows with history resume from
    their stored regrets. Returns the search-local current and averaged policies.
    """
    tree = game.data
    counts, seats, parents = game.counts, game.seats, game.data[7]
    live = layout.live
    if state is None:
        state = LocalState.empty(incumbent.shape)
    p = incumbent.copy()
    fresh = live[state.rowsteps[live] == 0]
    resumed = live[state.rowsteps[live] > 0]
    if warm:
        state.regrets[fresh] = pseudomass*incumbent[fresh]
    else:
        state.regrets[fresh] = 0.
        for i in fresh:
            p[i, :counts[i]] = 1./counts[i]
    if len(resumed):
        p[resumed] = policy(state.regrets, counts)[resumed]
    mask = np.full(len(seats), -1)
    mask[live] = seats[live]
    active = [np.any(mask == 0), np.any(mask == 1)]
    roots = layout.region.roots
    reach_by_seat = [history_reach(game, incumbent, 1-s, roots) for s in (0, 1)]
    rows_by_seat = [live[seats[live] == s] for s in (0, 1)]
    inlive = np.zeros(len(seats), dtype=bool)
    inlive[live] = True
    for _ in range(budget):
        state.rowsteps[live] += 1
        mass = np.ones(len(p))
        for i in live:
            j, a = parents[i]
            mass[i] = mass[j]*p[j, a] if (j >= 0 and inlive[j]) else 1.
            wgt = float(state.rowsteps[i])**(2 if discounted else 1)*mass[i]
            state.weights[i] += wgt
            state.average[i] += wgt*p[i]
        for seat in (0, 1):
            if not active[seat]:
                continue
            q, _ = local_recurse(tree, layout.nodes, layout.kinds, reach_by_seat[seat], p, fixed, seat)
            state.traversals += 1
            _step_rows(state.regrets, p, q, counts, mask, seat, discounted, state.rowsteps)
            upd = policy(state.regrets, counts)
            p[rows_by_seat[seat]] = upd[rows_by_seat[seat]]
    avg = incumbent.copy()
    for i in live:
        if state.weights[i] > 0.:
            avg[i] = state.average[i]/state.weights[i]
    return p, avg, state


def layout_perfect(game, layout):
    """True when every editable prefix information set has a single history."""
    if not len(layout.live):
        return False
    counts = np.bincount(game.data[2][layout.nodes[layout.kinds >= 0]], minlength=len(game.counts))
    return bool(np.all(counts[layout.live] == 1))


def local_negamax(game, layout, p, fixed):
    """Backward induction on a perfect-information prefix with fixed cutoff values.

    Values are kept in seat-0 perspective. The mover picks the first action of
    maximal value in its own perspective, i.e. ordinary negamax.
    """
    children, owners, info, chance = game.data[:4]
    payoff = game.data[4]
    values = np.zeros(len(owners))
    out = p.copy()
    for h, kind in zip(layout.nodes[::-1], layout.kinds[::-1]):
        if kind == -1:
            values[h] = payoff[h]
        elif kind == -3:
            values[h] = fixed[h]
        elif kind == -2:
            cs = children[h][children[h] >= 0]
            values[h] = sum(chance[c]/chance[h]*values[c] for c in cs)
        else:
            cs = children[h][children[h] >= 0]
            sign = 1-2*kind
            best = int(np.argmax([sign*values[c] for c in cs]))
            values[h] = values[cs[best]]
            out[info[h]] = 0.
            out[info[h], best] = 1.
    return out


def region_values(game, layout, p, fixed):
    """Conditional seat-0 values at the region roots from children's root values."""
    _, values = local_recurse(game.data, layout.nodes, layout.kinds, np.ones(len(game.data[1])),
                              p, fixed, 0)
    return values


# ------------------------------------------------------- nested search

@dataclass
class Stats:
    regions: int = 0
    prefix_histories: int = 0
    explicit_map_histories: int = 0
    traversals: int = 0
    evaluations: int = 0
    accepted: int = 0
    rejected: int = 0
    scout_accept: int = 0
    scout_reject: int = 0
    scout_inconclusive: int = 0
    collapsed: int = 0
    collapsed_cache_hits: int = 0
    reductions: int = 0
    cutoffs: int = 0
    cutoff_histories: int = 0
    ledger: float = 0.
    visits_setup: int = 0
    visits_optimize: int = 0
    visits_maps: int = 0
    visits_certify: int = 0
    visits_messages: int = 0
    visits_values: int = 0
    pruned_nonzeros: int = 0
    researches: int = 0
    map_nonzeros: int = 0
    seconds: dict = field(default_factory=dict)

    def tick(self, name, started):
        self.seconds[name] = self.seconds.get(name, 0.) + perf_counter() - started

    def total(self):
        return sum(self.seconds.values())

    def visits(self):
        """History and sparse-coefficient visits by phase (implementation-independent work)."""
        return dict(setup=self.visits_setup, optimize=self.visits_optimize, maps=self.visits_maps,
                    certify=self.visits_certify, messages=self.visits_messages,
                    values=self.visits_values)


@dataclass
class Session:
    """Persistent search memory across repeated invocations with frozen networks.

    `transfer` is the optimizer-state rule on re-entering a region: restart
    (independent restarts), keep, or discount by `gamma`. The certified
    incumbent is held by the caller and is never replaced by optimizer state.
    """
    game: object
    topo: object
    depth: int
    transfer: str = 'restart'
    gamma: float = .5
    scout: bool = False
    reduced: int = None
    approximate: tuple = None
    ceiling: bool = False
    layouts: dict = field(default_factory=dict)
    collapsed: dict = field(default_factory=dict)
    state: LocalState = None
    stats: Stats = field(default_factory=Stats)

    def layout(self, region):
        key = (region.key, self.depth)
        if key not in self.layouts:
            self.layouts[key] = region_layout(self.game, self.topo, region, self.depth)
        return self.layouts[key]


@dataclass
class Returned:
    """Upward message: collapsed per-seat maps and conditional root values."""
    maps: list
    values: np.ndarray


def nested(session, region, messages, p, fixed, budget, optimizer='cfr+', warm=True,
           mode='gap', order='bottom-up', audit=None, certify=True, focus=None):
    """Depth-first nested search on `region`; returns new incumbent and upward message.

    `messages[hero]` is the inherited boundary message for each seat. `fixed`
    holds conditional root values of every history known to be current; it is
    updated in place for this region's roots. `focus`, if given, restricts the
    descent to the child region containing that history (trajectory search).
    `audit(p_old, p_new, where)` is an independent global check used only in
    experiments and tests.
    """
    game, topo, stats = session.game, session.topo, session.stats
    layout = session.layout(region)
    stats.regions += 1
    stats.prefix_histories += len(layout.nodes)
    discounted = optimizer == 'dcfr'

    def search_prefix(p):
        started = perf_counter()
        if layout_perfect(game, layout):
            stats.traversals += 1
            stats.visits_optimize += len(layout.nodes)
            out = local_negamax(game, layout, p, fixed)
            stats.tick('optimize', started)
            return out
        if session.ceiling:
            stats.tick('optimize', started)
            return None
        if session.state is None:
            session.state = LocalState.empty(p.shape)
        state = session.state
        done = state.traversals
        _, avg, state = local_optimize(game, layout, p, fixed, budget, discounted, warm, state)
        stats.traversals += state.traversals - done
        stats.visits_optimize += (state.traversals - done)*len(layout.nodes)
        stats.tick('optimize', started)
        return avg

    def certify_prefix(p, candidate, kid_returns):
        out = p.copy()
        for hero in (0, 1):
            started = perf_counter()
            kids = [r.maps[hero] for r in kid_returns]
            model = prefix_map(game, topo, layout, p, hero, kids)
            stats.explicit_map_histories += model.histories
            stats.map_nonzeros += model.matrix.nnz
            stats.visits_maps += model.histories + sum(k.matrix.nnz for k in kids)
            stats.tick('maps', started)
            rows = layout.live[game.seats[layout.live] == hero]
            if not certify:
                out[rows] = candidate[rows]
                continue
            started = perf_counter()
            if session.approximate is not None:
                floor, ledger_mode = session.approximate
                small, error = prune(model, floor)
                new, ok, excess = certify_approximate(game, region, small, error, messages[hero], p,
                                                      candidate, rows, ledger_mode)
                stats.accepted += ok
                stats.rejected += not ok and len(rows) > 0
                stats.ledger += excess
                stats.pruned_nonzeros += small.matrix.nnz
                stats.visits_certify += 3*(small.matrix.nnz + error.nnz)
                out[rows] = new[rows]
                stats.tick('certify', started)
                continue
            if candidate is None:
                started_lp = perf_counter()
                proposal, _ = region_lp(game, region, model, messages[hero], p, rows)
                stats.tick('lp', started_lp)
                new, cert = certify_region(game, region, model, messages[hero], p, proposal, rows,
                                           monotone=mode == 'tight')
            else:
                new, cert = certify_region(game, region, model, messages[hero], p, candidate, rows,
                                           scout=session.scout, monotone=mode == 'tight')
            stats.evaluations += cert.evaluations
            stats.visits_certify += cert.evaluations*cert.size
            stats.accepted += cert.accepted
            stats.rejected += not cert.accepted and len(rows) > 0
            if cert.scout == 'accept':
                stats.scout_accept += 1
            elif cert.scout == 'reject':
                stats.scout_reject += 1
            elif cert.scout == 'inconclusive':
                stats.scout_inconclusive += 1
            out[rows] = new[rows]
            stats.tick('certify', started)
        return out

    def kids_returns(p):
        return [Returned([collapsed_of(session, k, p, h) for h in (0, 1)], None)
                for k in layout.children]

    def descend(p):
        if not layout.children:
            return p, []
        started = perf_counter()
        terms = [explicit_map(game, topo, region, layout.nodes, layout.kinds, layout.live, p, h)
                 for h in (0, 1)]
        kid_maps = [[collapsed_of(session, k, p, h) for k in layout.children] for h in (0, 1)]
        kid_msgs = [child_messages(game, layout, messages[h], p, terms[h], kid_maps[h], mode)
                    for h in (0, 1)]
        stats.visits_messages += sum(t.histories + t.matrix.nnz for t in terms) + sum(
            m.matrix.nnz for ms in kid_maps for m in ms)
        stats.tick('messages', started)
        returns = []
        for k, kid in enumerate(layout.children):
            if focus is not None and not kid.mask[focus]:
                returns.append(Returned([kid_maps[0][k], kid_maps[1][k]], None))
                continue
            before = p
            msgs = [kid_msgs[0][k], kid_msgs[1][k]]
            if any(m.request is not None for m in msgs) and all(
                    m.request is None or np.all(m.current <= m.request + 1e-15*max(1., np.abs(m.request).max(initial=0.)))
                    for m in msgs):
                # Threshold cutoff: no requested seat needs this child to change.
                stats.cutoffs += 1
                stats.cutoff_histories += int(kid.mask.sum())
                returns.append(Returned([kid_maps[0][k], kid_maps[1][k]], None))
                continue
            principal = any(m.weight.max(initial=0.) > 0. for m in msgs)
            if session.reduced is not None and not principal:
                # Reduced search off the opponent's best-response path; the
                # inherited messages stay valid because entry reach is unchanged.
                accepted = stats.accepted
                p, ret = nested(session, kid, msgs, p, fixed, session.reduced, optimizer, warm,
                                mode, order, audit, certify, focus)
                if stats.accepted > accepted:
                    stats.researches += 1
                    p, ret = nested(session, kid, msgs, p, fixed, budget, optimizer, warm, mode,
                                    order, audit, certify, focus)
                else:
                    stats.reductions += 1
            else:
                p, ret = nested(session, kid, msgs, p, fixed, budget, optimizer, warm, mode, order,
                                audit, certify, focus)
            if audit is not None:
                audit(before, p, ('child', kid.key))
            returns.append(ret)
        return p, returns

    if order == 'bottom-up':
        p, kid_returns = descend(p)
        candidate = search_prefix(p)
        before = p
        p = certify_prefix(p, candidate, kid_returns)
        if audit is not None:
            audit(before, p, ('prefix', region.key))
    elif order == 'top-down':
        candidate = search_prefix(p)
        before = p
        p = certify_prefix(p, candidate, kids_returns(p))
        if audit is not None:
            audit(before, p, ('prefix', region.key))
        p, kid_returns = descend(p)
    else:
        raise ValueError('order must be bottom-up or top-down')
    started = perf_counter()
    values = region_values(game, layout, p, fixed)
    stats.visits_values += len(layout.nodes)
    fixed[region.roots] = values[region.roots]
    composed = [prefix_map(game, topo, layout, p, h, [r.maps[h] for r in kid_returns]) for h in (0, 1)]
    stats.visits_maps += sum(m.histories + 2*m.matrix.nnz for m in composed)
    maps = [collapse(game, topo, region, composed[h], p) for h in (0, 1)]
    for h in (0, 1):
        session.collapsed[(region.key, session.depth, h)] = {maps[h].version: maps[h]}
    stats.collapsed += 2
    stats.tick('upward', started)
    return p, Returned(maps, values)


def collapsed_of(session, region, p, hero):
    """Collapsed map of a region by recursive composition, cached by covered version."""
    cache = session.collapsed.setdefault((region.key, session.depth, hero), {})
    covered = hero_rows(session.game, region, hero)
    v = digest(p[covered])
    if v in cache:
        session.stats.collapsed_cache_hits += 1
        return cache[v]
    layout = session.layout(region)
    kids = [collapsed_of(session, k, p, hero) for k in layout.children]
    model = prefix_map(session.game, session.topo, layout, p, hero, kids)
    session.stats.explicit_map_histories += model.histories
    session.stats.visits_maps += model.histories + 2*model.matrix.nnz
    out = collapse(session.game, session.topo, region, model, p)
    cache.clear()
    cache[v] = out
    return out


def full_values(game, p):
    """Conditional seat-0 values of every history under profile p (setup oracle)."""
    nodes = np.arange(len(game.data[1]))
    _, v = local_recurse(game.data, nodes, game.data[1].copy(), np.ones(len(nodes)), p,
                         np.zeros(len(nodes)), 0)
    return v


def run_nested(game, blueprint, depth, budget, optimizer='cfr+', warm=True, mode='gap',
               order='bottom-up', sweeps=1, audit=None, certify=True, session=None,
               transfer='restart', gamma=.5, scout=False, focus=None, schedule=None,
               trace=None, reduced=None, approximate=None, ceiling=False, requests=None):
    """Nested search from the global root; each sweep is one depth-first pass.

    `requests[h]`, if given, is a target for seat h's opponent best response.
    It propagates as threshold requests (max passes the target, sums split the
    deficit), and children whose current values already meet their request
    are not searched. Requests steer effort only; windows keep safety.
    `reduced` gives children off the opponent's best-response path a smaller
    iteration budget first and re-searches them at full budget if anything
    in their subtree was accepted (reduction and certified re-search).
    `schedule` optionally lists one depth per sweep (iterative deepening); the
    shared per-row optimizer table is carried across depths unless the
    transfer rule is restart. `trace(sweep, p, session)` observes each sweep.
    """
    if session is None:
        session = Session(game, Topology.of(game), depth, transfer, gamma, scout)
    if reduced is not None:
        session.reduced = reduced
    if approximate is not None:
        session.approximate = approximate
    session.ceiling = ceiling
    topo = session.topo
    root = close_region(game, topo, [0])
    p = blueprint.copy()
    fixed = full_values(game, p)
    session.stats.visits_setup += len(game.data[1])
    depths = schedule if schedule is not None else [depth]*sweeps
    for sweep, d in enumerate(depths):
        session.depth = d
        if session.state is not None:
            if session.transfer == 'restart':
                session.state = None
            else:
                session.state.transfer(np.arange(len(game.counts)), session.transfer, session.gamma)
        messages = [root_message(game, topo, root, p, h) for h in (0, 1)]
        if requests is not None:
            for h in (0, 1):
                if requests[h] is not None:
                    messages[h].request = np.array([requests[h]])
                    messages[h].current = messages[h].window.copy()
        p, _ = nested(session, root, messages, p, fixed, budget, optimizer, warm, mode, order,
                      audit, certify, focus)
        if trace is not None:
            trace(sweep, p, session)
    return p, session
