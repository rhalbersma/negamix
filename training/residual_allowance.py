"""Numerical test of Proposition D1: tolerance slack as a recursive continuation allowance.

SPDX-License-Identifier: BSL-1.0.

After deploying a root policy d with complete witness x_d (F(x_d) = u) under a
limit lim = u + s, later play below d may consume the slack s. The root window
of the pinned game G_d is inflated from u to u + s and milestone-1 gap
allocation splits it down the region tree. Each leaf region is then perturbed
as far as its own entry-sequence window allows, by bisection toward a random
target strategy, and all perturbations are applied at once. Proposition D1
predicts F(perturbed) <= u + s, checked by an independent best response on
the full pinned game. Controls:

* 'targeted': tight windows everywhere, with the whole allowance given to one
  region (any allocation with total <= s is sound);
* 'unsplit': each region sharing an opponent sequence receives the full slack
  of that sequence instead of a share (expected to violate the bound).
"""

from dataclasses import dataclass

import numpy as np

from generic_neural_tree import best_responses
import negamix_nested as nn
from pinned_root import pin_game, root_rows


@dataclass
class Allocation:
    region: object
    message: object


def _entry_values(session, region, q):
    g = session.game
    m = nn.collapsed_of(session, region, q, 0)
    x = nn.realization(q, g.seats, g.data[7], g.counts, g.data[-1], 0)
    v, _ = nn.local_values(g, region, 0, m.matrix @ x)
    return v[nn.opponent_entries(g, region, 0)]


def _inflate(msg, extra):
    return nn.Message(msg.region, msg.hero, msg.entries, msg.reach, msg.opponents, msg.window + extra,
                      msg.weight).seal()


def allocate(session, region, msg, q, levels, mode='gap'):
    """Recursive window allocation; leaves are the regions at `levels` below `region`."""
    g, topo = session.game, session.topo
    lay = session.layout(region)
    if levels == 0 or not lay.children:
        return [Allocation(region, msg)]
    terms = nn.explicit_map(g, topo, region, lay.nodes, lay.kinds, lay.live, q, 0)
    kids = [nn.collapsed_of(session, k, q, 0) for k in lay.children]
    out = []
    for k, m in zip(lay.children, nn.child_messages(g, lay, msg, q, terms, kids, mode)):
        out += allocate(session, k, m, q, levels-1, mode)
    return out


def unsplit(session, region, msg, q):
    """Depth-one allocation in which every holder of a shared sequence gets its whole slack."""
    allocs = allocate(session, region, msg, q, 1, 'gap')
    holders = {}
    for k, a in enumerate(allocs):
        for s in a.message.opponents:
            holders.setdefault(int(s), []).append(k)
    out = []
    for a in allocs:
        cur = _entry_values(session, a.region, q)
        n = np.array([len(holders[int(s)]) for s in a.message.opponents])
        out.append(Allocation(a.region, _inflate(a.message, (n-1)*(a.message.window - cur))))
    return out


def saturate(session, alloc, q, rng, steps=20):
    """Largest step toward a random target whose entry values stay within the leaf's window."""
    g = session.game
    rows = nn.hero_rows(g, alloc.region, 0)
    if not len(rows):
        return q[rows].copy(), 0.
    target = np.zeros((len(rows), q.shape[1]))
    for j, i in enumerate(rows):
        c = g.counts[i]
        target[j, :c] = np.eye(c)[rng.integers(c)] if rng.random() < .5 else rng.dirichlet(np.ones(c))
    window = alloc.message.window + 1e-12*max(1., np.abs(alloc.message.window).max())
    lo, hi, best = 0., 1., q[rows].copy()
    trial = q.copy()
    for t in [1.] + [None]*steps:
        t = hi if t == 1. else (lo + hi)/2
        trial[rows] = (1.-t)*q[rows] + t*target
        if np.all(_entry_values(session, alloc.region, trial) <= window):
            lo, best = t, trial[rows].copy()
            if t == 1.:
                break
        else:
            hi = t
    return best, lo


def probe(game, witness, slack, levels=1, samples=10, mode='gap', seed=0):
    """F(perturbed) - u for `samples` joint saturating perturbations under an allowance `slack`."""
    rng = np.random.default_rng(seed)
    rows = root_rows(game, 0)
    pin = pin_game(game, 0, rows, witness)
    g, q = pin.game, pin.lower(witness)
    topo = nn.Topology.of(g)
    session = nn.Session(g, topo, 1)
    root = nn.close_region(g, topo, [0])
    msg = nn.root_message(g, topo, root, q, 0)
    u = float(best_responses(q, g.data)[1])
    if mode == 'gap':
        allocs = allocate(session, root, _inflate(msg, slack/len(msg.opponents)), q, levels, 'gap')
    elif mode == 'targeted':
        allocs = allocate(session, root, msg, q, levels, 'tight')
        weight = [float(a.message.weight.max(initial=0.)) for a in allocs]
        k = int(np.argmax(weight))
        a = allocs[k]
        allocs[k] = Allocation(a.region, _inflate(a.message, slack/len(a.message.opponents)))
    elif mode == 'unsplit':
        allocs = unsplit(session, root, _inflate(msg, slack/len(msg.opponents)), q)
    else:
        raise ValueError(mode)
    out = []
    for _ in range(samples):
        p = q.copy()
        steps = []
        for a in allocs:
            rows_a = nn.hero_rows(g, a.region, 0)
            new, t = saturate(session, a, q, rng)
            p[rows_a] = new
            steps.append(t)
        out.append(dict(excess=float(best_responses(p, g.data)[1]) - u, mean_step=float(np.mean(steps))))
    return dict(u=u, slack=slack, leaves=len(allocs), mode=mode, levels=levels, samples=out)
