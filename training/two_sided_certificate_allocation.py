# SPDX-License-Identifier: BSL-1.0
"""Parameter-free allocation controls for a unilateral interval certificate."""

from dataclasses import dataclass

from benchmark_directional_certificate import FrontierSearch
from verify_strategic_proposals import TOL

RULES = ('width','influence-width','lower','sum','union','decision','hybrid')


@dataclass(frozen=True)
class Choice:
    row: int
    direction: str
    upper_distance: float
    lower_distance: float


def choose(rows, upper_distance, lower_distance, rule):
    """Rows hold (id, width, upper sensitivity, lower sensitivity)."""
    if rule == 'decision':
        up = sum(w*u for _,w,u,_ in rows)
        down = sum(w*l for _,w,_,l in rows)
        # Compare guidance as a fraction of the unresolved threshold gap.
        # This is a local proxy; neither score rules out eventual resolution.
        up_fraction = up/upper_distance
        down_fraction = down/lower_distance
        direction = 'accept' if up_fraction >= down_fraction else 'reject'
    else:
        direction = {'influence-width':'accept','lower':'reject'}.get(rule,'both')
    agreement = 0.
    if rule == 'hybrid':
        overlap = sum(w for _,w,u,l in rows if u and l)
        union = sum(w for _,w,u,l in rows if u or l)
        agreement = overlap/union if union else 0.
    def key(row):
        i,w,u,l = row
        if rule == 'width':
            score = w
        elif rule == 'influence-width':
            score = w*u
        elif rule == 'lower':
            score = w*l
        elif rule == 'sum':
            score = w*(u+l)
        elif rule == 'union':
            score = w*max(u,l)
        elif rule == 'decision':
            score = min(w,upper_distance)*u if direction == 'accept' else min(w,lower_distance)*l
        else:
            score = w*((1-agreement)+agreement*max(u,l))
        return score,w,-i
    return Choice(max(rows,key=key)[0],direction,upper_distance,lower_distance)


class TwoSidedSearch(FrontierSearch):
    def __init__(self,*args,**kwargs):
        self.scan_work = 0
        self.selection_influence_work = 0
        self.threshold = 0.
        self.last_choice = None
        super().__init__(*args,**kwargs)

    def advance(self):
        rows = []
        use_upper = self.allocation not in ('width','lower')
        use_lower = self.allocation not in ('width','influence-width')
        before = self.upper.work+self.lower.work
        for i,b in self.frontier.items():
            w = round(b.upper-b.lower,14)
            up = self.upper.influence(i) if use_upper else 0
            down = self.lower.influence(i) if use_lower else 0
            rows.append((i,w,up,down))
        # One scan to collect scores plus another to select. Decision and
        # hybrid take one additional pass over both weighted plan totals.
        self.scan_work += len(rows)*(4 if self.allocation in ('decision','hybrid') else 2)
        self.selection_influence_work += self.upper.work+self.lower.work-before
        lo,hi = self.interval(0.)
        choice = choose(rows,max(hi-self.threshold+TOL,TOL),
                        max(self.threshold-lo+TOL,TOL),self.allocation)
        self.last_choice = choice
        self.expand_row(choice.row)

    @property
    def total(self):
        return super().total+self.scan_work


def active(endpoint, frontier):
    """Read-only observer, independent of the counted priority memo."""
    seen = {}
    def reaches(i):
        if i not in seen:
            parent = endpoint.graph.rows[i,0]
            owner = endpoint.graph.owner[parent]
            seen[i] = owner < 0 or (endpoint.choice[owner] == parent and reaches(owner))
        return seen[i]
    return {i for i in frontier if reaches(i)}
