# SPDX-License-Identifier: BSL-1.0
"""Experimental unilateral, native-unit certificates on a perfect-recall graph."""

from dataclasses import dataclass
import heapq
import math

import numpy as np


@dataclass(frozen=True)
class CertificateRequest:
    game: str
    seat: int
    anchor_id: str
    candidate_id: str
    threshold: float
    anchor_interval: tuple[float, float] | None = None

    # A missing anchor interval selects a relative threshold. The anchor
    # interval applies to the opponent's seat BR, in native payoff units.
    def decide(self, lower, upper, tolerance=0.):
        a,b = self.anchor_interval or (0.,0.)
        if upper + b + tolerance <= self.threshold:
            return 'admit'
        if lower + a - tolerance > self.threshold:
            return 'reject'
        return 'unresolved'


@dataclass(frozen=True)
class FrontierInterval:
    """An independently justified enclosure of the same pooled seat quantity.

    The caller validates provenance and its arithmetic. Intersecting with an
    independently valid interval does not make an invalid interval sound.
    """
    lower: float
    upper: float
    source: str

    def __post_init__(self):
        if not (math.isfinite(self.lower) and self.lower <= self.upper
                and math.isfinite(self.upper)):
            raise ValueError('invalid per-infoset interval')

    def intersect(self, other):
        return FrontierInterval(max(self.lower, other.lower),
                                min(self.upper, other.upper),
                                self.source + ' & ' + other.source)


@dataclass(frozen=True)
class CertificateResult:
    lower: float
    upper: float
    decision: str
    influence: dict[int, int]
    priority: dict[int, float]


class Endpoint:
    """Cache one endpoint. A frontier row is fixed, an expanded row takes a max.

    Optional face intersection clamps the row's maximum to its retained
    endpoint. A strict clamp is locally constant in its descendants.
    """
    def __init__(self, graph, gaps, upper, intersection=True, last_tie=False):
        self.graph = graph
        self.gaps = gaps
        self.upper = upper
        self.intersection = intersection
        self.last_tie = last_tie
        self.values = np.zeros(len(graph.owner))
        self.aggregates = np.zeros(len(graph.rows))
        self.choice = np.full(len(graph.rows), -1, dtype=int)
        self.frontier = {}
        self.expanded = set()
        self.influences = {}
        self.work = len(self.values) + 2 * len(self.choice)
        self.switches = 0
        self.action_switches = 0
        self.invalidations = 0

    def update(self, coefficients, children, expanded=None):
        dirty = set()
        pending = []
        def mark(i):
            if i >= 0 and i not in dirty:
                dirty.add(i)
                heapq.heappush(pending,-i)
        if expanded is not None:
            self.expanded.add(expanded)
            mark(expanded)
        for i,b in children.items():
            self.frontier[i] = b.upper if self.upper else b.lower
            mark(i)
            self.work += 1
        for seq,delta in coefficients.items():
            self.work += 1
            if delta:
                self.values[seq] += delta
                mark(self.graph.owner[seq])
        changed_choice = False
        while pending:
            i = -heapq.heappop(pending)
            parent,lo,hi = self.graph.rows[i]
            value = self.frontier[i]
            use = -1
            self.work += 1
            if i in self.expanded:
                scored = self.values[lo:hi] - self.gaps[lo:hi]
                if self.last_tie:
                    use = hi - 1 - int(np.argmax(scored[::-1]))
                else:
                    use = lo + int(np.argmax(scored))
                trial = float(scored[use-lo])
                self.work += len(scored)
                if self.intersection and ((self.upper and value < trial) or
                                          (not self.upper and value > trial)):
                    use = -1
                else:
                    value = trial
            if use != self.choice[i]:
                changed_choice = True
                self.switches += 1
                self.action_switches += int(use >= 0 and self.choice[i] >= 0)
                self.choice[i] = use
            if value != self.aggregates[i]:
                self.values[parent] += value - self.aggregates[i]
                self.aggregates[i] = value
                self.work += 1
                mark(self.graph.owner[parent])
        if changed_choice:
            self.invalidations += len(self.influences)
            self.work += len(self.influences)
            self.influences.clear()

    def influence(self, i):
        if i not in self.influences:
            parent = self.graph.rows[i,0]
            owner = self.graph.owner[parent]
            self.work += 1
            self.influences[i] = int(owner < 0 or
                                     (self.choice[owner] == parent and self.influence(owner)))
        return self.influences[i]


def evaluate(request, lower, upper, frontier, cost, tolerance=0.):
    """Snapshot requested explicitly so diagnostics never run on the timed path."""
    influence = {i: upper.influence(i) for i in frontier}
    priority = {i: influence[i]*(b.upper-b.lower)/cost[i] for i,b in frontier.items()}
    lo,hi = float(lower.values[0]),float(upper.values[0])
    return CertificateResult(lo,hi,request.decide(lo,hi,tolerance),influence,priority)
