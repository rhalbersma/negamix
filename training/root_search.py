"""Root-directed anytime search for pinned root-policy security.

SPDX-License-Identifier: BSL-1.0.

The decision objective is Delta(p) = phi(p) - phi* for the root policy p of
the resolving seat. Four witnesses bound it (pinned_root.Bounds):

* seat witness in G_p      -> u_p  (upper on phi(p))
* opponent witness in G    -> l*   (lower on phi*)
* opponent witness in G_p  -> l_p  (lower on phi(p))
* seat witness in G        -> u*   (upper on phi*)

so max(0, l_p - u*) <= Delta(p) <= u_p - l*. Every witness is improved only by
certified non-worsening replacements or by a full-depth CFR stream, and every
bound is the best value ever certified, so the bounds are monotone. A
full-depth CFR stream with a nonvanishing share of the work guarantees that
the certified upper bound of the selected root policy converges to zero
(docs/pinned-root.md, Proposition R4).
"""

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np
from numba import njit

from generic_neural_tree import best_responses
import negamix_nested as nn
from pinned_root import Bounds, pin_game, root_rows, security_lp


# --------------------------------------------------- restricted best response

@njit
def restricted_best_responses(p, tree, fixed):
    """Best responses where each seat must follow p at its `fixed` rows (Theorem 6.2's B^F)."""
    children, owners, info, chance, payoff, seq, _, parent, counts, seats, width = tree
    n = len(owners)
    reach = np.empty((n, 2))
    reach[0] = 1.
    for h in range(n):
        actor = owners[h]
        for a in range(children.shape[1]):
            c = children[h, a]
            if c < 0:
                break
            reach[c, 0] = reach[h, 0]
            reach[c, 1] = reach[h, 1]
            if actor >= 0:
                reach[c, actor] *= p[info[h], a]
    results = np.zeros(2)
    for seat in range(2):
        weighted = np.zeros((len(counts), width))
        for h in range(n):
            if owners[h] != -1:
                continue
            i, a = seq[seat, h]
            val = (1-2*seat)*chance[h]*reach[h, 1-seat]*payoff[h]
            if i < 0:
                results[seat] += val
            else:
                weighted[i, a] += val
        for i in range(len(counts)-1, -1, -1):
            if seats[i] != seat:
                continue
            if fixed[i]:
                v = 0.
                for a in range(counts[i]):
                    v += p[i, a]*weighted[i, a]
            else:
                v = weighted[i, 0]
                for a in range(1, counts[i]):
                    v = max(v, weighted[i, a])
            j, a = parent[i]
            if j < 0:
                results[seat] += v
            else:
                weighted[j, a] += v
    return results


def split_error(game, profile, depth):
    """Exact spatial/strategic split of a fixed profile's NashConv at a frontier.

    E_s = sum_i (B_i - B_i^F) and E_c = sum_i (B_i^F - u_i), Theorem 6.2.
    """
    topo = nn.Topology.of(game)
    lay = nn.region_layout(game, topo, nn.close_region(game, topo, [0]), depth)
    fixed = np.ones(len(game.counts), dtype=np.bool_)
    fixed[lay.live] = False
    full = best_responses(profile, game.data)
    restricted = restricted_best_responses(profile, game.data, fixed)
    played = np.zeros(2)
    played[0] = nn.full_values(game, profile)[0]
    played[1] = -played[0]
    return dict(spatial=float((full - restricted).sum()), strategic=float((restricted - played).sum()),
                nashconv=float(full.sum()))


# --------------------------------------------------------------- the search

@dataclass
class Ledger:
    """Charged work in history and sparse-coefficient visits, by activity."""
    uniform: int = 0
    sweep_full: int = 0
    sweep_pinned: int = 0
    bounds: int = 0
    pin: int = 0

    def total(self):
        return self.uniform + self.sweep_full + self.sweep_pinned + self.bounds + self.pin


@dataclass
class Checkpoint:
    work: int
    seconds: float
    upper: float
    lower: float
    decision: str
    candidate: np.ndarray
    activity: str
    cutoffs: int = 0


class RootSearch:
    """Anytime certified search for the root policy of `seat`.

    Activities, each charged to the work ledger:

    * ``uniform(n)``: n alternating full-depth CFR+/DCFR iterations on G from
      the blueprint (persistent); its realization average is a witness for both
      seats and proposes root candidates. This is the convergence fallback.
    * ``sweep(game='full'|'pinned', depth, budget)``: one certified nested sweep
      (PR #37) with persistent search-local state; improves both seats'
      witnesses in that game. With ``directed`` the sweep carries threshold
      requests derived from the current bounds and skips satisfied regions.
    * ``propose()``: re-select the root candidate minimizing the certified
      upper bound; re-pins G_p and transfers optimizer state by key.
    """

    def __init__(self, game, blueprint, seat=0, optimizer='cfr+', epsilon=0., mode='gap',
                 directed=True, transfer='keep'):
        self.game, self.seat, self.optimizer = game, seat, optimizer
        self.epsilon, self.mode, self.directed, self.transfer = epsilon, mode, directed, transfer
        self.n = len(game.data[1])
        self.rows = root_rows(game, seat)
        self.blueprint = blueprint.copy()
        self.full = blueprint.copy()              # certified profile of G (both seats)
        self.topo = nn.Topology.of(game)
        self.ledger = Ledger()
        self.started = perf_counter()
        self.checkpoints = []
        root = nn.close_region(game, self.topo, [0])
        self.uniform_layout = nn.region_layout(game, self.topo, root, None)
        self.uniform_state = None
        self.uniform_avg = blueprint.copy()
        self.sessions = {}
        self.best = None
        self._pin(blueprint[self.rows].copy() if len(self.rows) else blueprint[:0].copy(),
                  blueprint.copy())

    # ------------------------------------------------------------ helpers
    def _charge_br(self, k=1):
        self.ledger.bounds += 2*self.n*k

    def _probs(self, root_policy):
        probs = self.blueprint.copy()
        probs[self.rows] = root_policy
        return probs

    def _pin(self, root_policy, witness):
        """Pin the candidate and transfer the pinned profile and optimizer state."""
        old = getattr(self, 'pinned', None)
        self.candidate = root_policy.copy()
        self.pinned = pin_game(self.game, self.seat, self.rows, self._probs(root_policy))
        self.ledger.pin += self.n
        self.pinned_profile = self.pinned.lower(witness)
        session = nn.Session(self.pinned.game, nn.Topology.of(self.pinned.game), 1, self.transfer)
        if old is not None and self.transfer != 'restart':
            prev = self.sessions.get('pinned')
            if prev is not None and prev.state is not None:
                state = nn.LocalState.empty(self.pinned_profile.shape)
                src = old.from_source[self.pinned.to_source]
                ok = src >= 0
                for name in ('regrets', 'average', 'weights', 'rowsteps'):
                    getattr(state, name)[ok] = getattr(prev.state, name)[src[ok]]
                session.state = state
        self.sessions['pinned'] = session
        self.pinned_values = None

    def _session(self, which, depth):
        game = self.game if which == 'full' else self.pinned.game
        s = self.sessions.get(which)
        if s is None:
            s = nn.Session(game, self.topo if which == 'full' else nn.Topology.of(game), depth, self.transfer)
            self.sessions[which] = s
        return s

    # ------------------------------------------------------------- bounds
    def _br(self, game_data, profile, tag):
        """Both seats' best-response values for one witness, cached by content (charged once)."""
        key = (tag, nn.digest(profile))
        cache = self.__dict__.setdefault('_brcache', {})
        if key not in cache:
            cache[key] = best_responses(profile, game_data)
            self._charge_br()
        return cache[key]

    def bounds(self):
        """Certified bounds of the current candidate from all available witnesses."""
        g, seat, pin = self.game, self.seat, self.pinned
        witnesses_full = [self.full, self.uniform_avg]
        brs = [self._br(g.data, w, 'G') for w in witnesses_full]
        u_star = min(float(r[1-seat]) for r in brs)
        l_star = max(-float(r[seat]) for r in brs)
        tag = ('P', self.candidate.tobytes())
        lifted = [pin.lower(w) for w in witnesses_full] + [self.pinned_profile]
        brp = [self._br(pin.game.data, w, tag) for w in lifted]
        u_p = min(float(r[1-seat]) for r in brp)
        l_p = max(-float(r[seat]) for r in brp)
        b = Bounds(min(u_star, u_p), l_star, u_p, l_p)
        key = self.candidate.tobytes()
        if self.best is not None and self.best[0] == key:
            b = self.best[1].tighten(b)
        # l* and u* do not depend on the candidate; keep their best values.
        if getattr(self, 'global_bounds', None) is not None:
            u0, l0 = self.global_bounds
            b = Bounds(min(b.u_star, u0), max(b.l_star, l0), b.u_p, b.l_p)
        self.global_bounds = (b.u_star, b.l_star)
        self.best = (key, b)
        return b

    def record(self, activity, cutoffs=0):
        b = self.bounds()
        cp = Checkpoint(self.ledger.total(), perf_counter()-self.started, b.upper, b.lower,
                        b.decide(self.epsilon), self.candidate.copy(), activity, cutoffs)
        self.checkpoints.append(cp)
        return cp

    # --------------------------------------------------------- activities
    def uniform(self, iterations):
        state = self.uniform_state
        fixed = np.zeros(self.n)
        cur, avg, state = nn.local_optimize(self.game, self.uniform_layout, self.blueprint, fixed,
                                            iterations, self.optimizer == 'dcfr', True, state)
        self.uniform_state = state
        self.uniform_avg = avg
        self.ledger.uniform += 2*iterations*self.n
        return self.record('uniform')

    def requests(self, which):
        """Threshold targets for each seat's opponent best response, from the current bounds."""
        if not self.directed:
            return None
        b = self.best[1] if self.best is not None else self.bounds()
        eps = self.epsilon
        seat, opp = self.seat, 1-self.seat
        req = [None, None]
        if which == 'pinned':
            req[seat] = b.l_star + eps            # accept: u_p <= l* + eps
            req[opp] = -(b.u_star + eps)          # reject: l_p > u* + eps
        else:
            req[opp] = eps - b.u_p                # accept: l* >= u_p - eps
            req[seat] = b.l_p - eps               # reject: u* < l_p - eps
        return req

    def sweep(self, which, depth, budget):
        s = self._session(which, depth)
        s.depth = depth
        before = sum(s.stats.visits().values())
        cut0 = s.stats.cutoffs
        if which == 'full':
            out, s = nn.run_nested(self.game, self.full, depth, budget, self.optimizer, True, self.mode,
                                   'bottom-up', session=s, transfer=self.transfer,
                                   requests=self.requests('full'))
            self.full = out
            self.ledger.sweep_full += sum(s.stats.visits().values()) - before
        else:
            out, s = nn.run_nested(self.pinned.game, self.pinned_profile, depth, budget, self.optimizer,
                                   True, self.mode, 'bottom-up', session=s, transfer=self.transfer,
                                   requests=self.requests('pinned'))
            self.pinned_profile = out
            self.ledger.sweep_pinned += sum(s.stats.visits().values()) - before
        return self.record(f'sweep-{which}-d{depth}-b{budget}', s.stats.cutoffs - cut0)

    def propose(self):
        """Switch to the root candidate with the smallest certified upper bound."""
        options = [(self.full[self.rows], self.full), (self.uniform_avg[self.rows], self.uniform_avg)]
        current = self.best[1].upper if self.best is not None else np.inf
        chosen = None
        for root_policy, witness in options:
            if np.allclose(root_policy, self.candidate, atol=1e-15):
                continue
            probe = pin_game(self.game, self.seat, self.rows, self._probs(root_policy))
            self.ledger.pin += self.n
            u = float(self._br(probe.game.data, probe.lower(witness), ('P', root_policy.tobytes()))[1-self.seat])
            upper = u - self.global_bounds[1]
            if upper < current - 1e-15:
                current, chosen = upper, (root_policy, witness)
        if chosen is not None:
            self._pin(chosen[0].copy(), chosen[1])
            self.best = None
        return self.record('propose')


# --------------------------------------------------------------- controllers

def run_controller(search, budget, policy, **kw):
    """Spend up to `budget` work units; returns the checkpoints.

    policy:
      'uniform'      only the full-depth CFR stream (the matched baseline)
      'directed'     certified sweeps in G_p and G with threshold requests,
                     candidate proposals, and the CFR stream at share `fraction`
      'balanced'     like 'directed', but chooses spatial deepening vs more
                     local iterations from the exact E_s/E_c split (heuristic)
    """
    depth, local = kw.get('depth', 1), kw.get('local', 4)
    fraction, chunk = kw.get('fraction', .25), kw.get('chunk', 16)
    stop = kw.get('stop_on_decision', False)
    search.record('start')
    turn = 0
    while search.ledger.total() < budget:
        if policy == 'uniform':
            search.uniform(chunk)
            continue
        if search.ledger.uniform < fraction*search.ledger.total():
            search.uniform(chunk)
            search.propose()
            continue
        if policy == 'balanced' and turn % 2 == 0:
            err = split_error(search.pinned.game, search.pinned_profile, depth)
            search.ledger.bounds += 4*search.n
            full_depth = nn.region_layout(search.pinned.game, nn.Topology.of(search.pinned.game),
                                          nn.close_region(search.pinned.game,
                                                          nn.Topology.of(search.pinned.game), [0]),
                                          None).depth
            if err['spatial'] > err['strategic'] and depth < full_depth:
                depth = min(full_depth, 2*depth)
            elif err['strategic'] > err['spatial']:
                local = min(64, 2*local)
        which = 'pinned' if turn % 2 == 0 else 'full'
        search.sweep(which, depth, local)
        if which == 'full':
            search.propose()
        turn += 1
        if stop and search.checkpoints[-1].decision != 'unresolved':
            break
    return search.checkpoints
