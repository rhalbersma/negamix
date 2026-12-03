# SPDX-License-Identifier: BSL-1.0
"""Lifecycle accounting for the matched-cost harness (design 5.0, 5.1, 5.3).

Levels:
* L1, one resolve call: one search invocation at one public decision (bounded by `decision_budget.move_budget_ns`);
* L2, one complete-profile construction: every L1 call that defines the deployed strategy at every public decision;
* L3, a realized sequence of repeated decisions in one deployment lifetime.

Every charged nanosecond and work unit belongs to exactly one component of one L1 call:

  inference, optimization, allocation, certification.{construction, evaluation, invalidation}, correction,
  stitching, dispatch, other

Certificate events are charged in full to the L1 call in which they happen (never pre-amortized); the amortized view is
derived per L3 lifetime over the decisions each certificate actually served. Wall-time components that the pinned
engine cannot time separately are split in proportion to measured work and flagged `estimated` (exact work stays
exact). Totals of one level are never presented as another's.
"""

from dataclasses import dataclass, field

COMPONENTS = ('inference', 'optimization', 'allocation', 'certification.construction', 'certification.evaluation',
              'certification.invalidation', 'correction', 'stitching', 'dispatch', 'other')


class LifecycleError(ValueError):
    pass


@dataclass
class Call:
    """One L1 resolve call."""
    kind: str                                   # 'root' | 'decision' | 'resolve'
    observation: int
    ns: dict = field(default_factory=lambda: {c: 0 for c in COMPONENTS})
    work: dict = field(default_factory=dict)   # exact work counters of this call (history visits by component, ...)
    estimated: set = field(default_factory=set)  # wall components split by work share, not timed
    total_ns: int = 0
    memory: dict | None = None
    certificates: list = field(default_factory=list)   # (event, certificate id, visits)
    closed: bool = False

    def charge(self, component, ns, estimated=False):
        if component not in COMPONENTS:
            raise LifecycleError(f'unknown component {component}')
        if ns < 0:
            raise LifecycleError(f'negative charge to {component}')
        self.ns[component] += int(ns)
        if estimated:
            self.estimated.add(component)

    def split_by_work(self, ns, shares):
        """Charge `ns` (timed only as a whole by the engine) to components in proportion to their work shares;
        flagged estimated. shares: {component: work units}; a zero total charges `other`."""
        total = sum(shares.values())
        if total <= 0:
            self.charge('other', ns)
            return
        assigned = 0
        items = sorted(shares.items())
        for k, (component, w) in enumerate(items):
            part = ns - assigned if k == len(items) - 1 else int(ns*w/total)
            self.charge(component, part, estimated=True)
            assigned += part

    def certificate(self, event, ident, visits):
        """A certificate event in this call: 'build' or 'invalidate', with its visits (charged in full here)."""
        if event not in ('build', 'invalidate', 'use'):
            raise LifecycleError(f'unknown certificate event {event}')
        self.certificates.append((event, ident, int(visits)))

    def close(self, total_ns):
        """Fix the call's measured total; the remainder goes to `other`. The components must not exceed it."""
        charged = sum(self.ns.values())
        if charged > total_ns:
            raise LifecycleError(f'components ({charged} ns) exceed the measured call ({total_ns} ns)')
        self.ns['other'] += int(total_ns) - charged
        self.total_ns = int(total_ns)
        self.closed = True

    def summary(self):
        return dict(kind=self.kind, observation=self.observation, total_ns=self.total_ns, ns=dict(self.ns),
                    estimated=sorted(self.estimated), work=dict(self.work), memory=self.memory,
                    certificates=[dict(event=e, id=i, visits=v) for e, i, v in self.certificates])


@dataclass
class Profile:
    """One L2 complete-profile construction: the L1 calls that define the deployed strategy."""
    calls: list = field(default_factory=list)

    def add(self, call):
        if not call.closed:
            raise LifecycleError('close an L1 call before adding it to a profile')
        self.calls.append(call)
        return call

    def totals(self):
        ns = {c: sum(k.ns[c] for k in self.calls) for c in COMPONENTS}
        work = {}
        for k in self.calls:
            for key, v in k.work.items():
                work[key] = work.get(key, 0) + v
        return dict(calls=len(self.calls), total_ns=sum(k.total_ns for k in self.calls), ns=ns, work=work,
                    max_call_ns=max((k.total_ns for k in self.calls), default=0),
                    estimated=sorted(set().union(*(k.estimated for k in self.calls))) if self.calls else [])


@dataclass
class Sequence:
    """One L3 lifetime: realized decisions in order, with state carried between them."""
    calls: list = field(default_factory=list)
    live_after: list = field(default_factory=list)

    def add(self, call, live_bytes=None):
        if not call.closed:
            raise LifecycleError('close an L1 call before adding it to a sequence')
        self.calls.append(call)
        self.live_after.append(live_bytes)
        return call

    def amortized_certification(self, full_visits=None):
        """Derived view (design 5.3): per decision, its own cap work plus each used certificate's construction and
        invalidation divided by the decisions that certificate actually served in this lifetime."""
        built, invalidated, served = {}, {}, {}
        for call in self.calls:
            for event, ident, visits in call.certificates:
                if event == 'build':
                    built[ident] = built.get(ident, 0) + visits
                elif event == 'invalidate':
                    invalidated[ident] = invalidated.get(ident, 0) + visits
                else:
                    served[ident] = served.get(ident, 0) + 1
        per = []
        for call in self.calls:
            own = sum(v for e, _, v in call.certificates if e == 'use')
            shared = sum((built.get(i, 0) + invalidated.get(i, 0))/served[i]
                         for e, i, _ in call.certificates if e == 'use' and served.get(i))
            per.append(own + shared)
        n = {i: served.get(i, 0) for i in set(built) | set(served)}
        out = dict(per_decision=per, decisions_served=n, construction=built, invalidation=invalidated)
        if full_visits is not None and self.calls:
            saved = full_visits - sum(v for c in self.calls for e, _, v in c.certificates if e == 'use')/len(self.calls)
            out['break_even_decisions'] = (sum(built.values())/saved) if saved > 0 else None
        return out
