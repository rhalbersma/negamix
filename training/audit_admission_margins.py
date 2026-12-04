# SPDX-License-Identifier: BSL-1.0
"""Read-only W1 and margin comparisons on the #149 analytical fixture."""
import json
from fractions import Fraction as F

import numpy as np

from audit_unified_admission import initial, limit, proposal, reach, score
from unified_calibration import classify_merit, proposal_scale

THRESHOLD = .001
U = 1.


def compare(occupancy):
    """Offer the same policy sequence to each independently evolving incumbent."""
    incumbent = {arm:initial.copy() for arm in ('occupancy','w1','oracle')}
    offered = initial.copy()
    rows = []
    baseline = score(initial)
    # Either branch is a feasible BR plan. Opponent values are unsafe probabilities.
    # Both responder infosets have own reach and chance equal to one, since only
    # the opponent acts before them. No opponent realization enters W1.
    margins = initial[:,1].max()-initial[:,1]
    for fit in range(1,33):
        previous = offered
        alpha = proposal_scale(previous,proposal,limit)
        offered = (1-alpha)*previous+alpha*proposal
        candidate_delta = offered[:,1]-initial[:,1]
        # Joint forced-plan residual, evaluated against the fixed anchor.
        # This max over mutually exclusive plans handles signed changes as well.
        oracle_delta = float(np.max(candidate_delta-margins))/2
        np.testing.assert_allclose(oracle_delta,score(offered)-baseline,atol=2e-16,rtol=0.)
        local = {}
        for arm,before in incumbent.items():
            tv = .5*np.abs(offered-before).sum(1)
            anchor_tv = .5*np.abs(offered-initial).sum(1)
            w1 = 2*U*float(anchor_tv.sum())/2
            span_bound = float(anchor_tv.sum())/2
            assert score(offered)-baseline <= span_bound+1e-15
            merit = classify_merit(float(occupancy@before[:,1]),float(occupancy@offered[:,1]))
            accepted = {'occupancy':merit!='increased','w1':baseline+w1<THRESHOLD,
                        'oracle':baseline+oracle_delta<THRESHOLD}[arm]
            after = offered.copy() if accepted else before
            movement = .5*np.abs(after-before).sum(1)
            local[arm]=dict(accepted=accepted,merit=merit,offered_tv=tv.tolist(),
                movement=movement.tolist(),reached_movement=float(occupancy@movement),
                reached_error=float(occupancy@after[:,1]),rare_error=float(after[1,1]),
                exact_before=score(before),exact_after=score(after),
                committed_deterioration=score(after)-score(before),
                anchor_w1_bound=w1,anchor_tight_span_bound=span_bound,
                w1_with_zero_baseline_pass=w1<THRESHOLD,
                span_with_anchor_pass=baseline+span_bound<THRESHOLD)
            incumbent[arm]=after
        rows.append(dict(fit=fit,alpha=alpha,candidate=offered.tolist(),
            offered_one_step_deterioration=score(offered)-score(previous),
            offered_anchor_deterioration=oracle_delta,arms=local))
    summary={}
    for arm in incumbent:
        data=[row['arms'][arm] for row in rows]
        summary[arm]=dict(accepted=[row['fit'] for row,d in zip(rows,data) if d['accepted']],
            endpoint=data[-1]['exact_after'],signed_deterioration=data[-1]['exact_after']-baseline,
            cumulative_positive_deterioration=sum(max(0.,d['committed_deterioration']) for d in data),
            worst_one_step_deterioration=max(d['committed_deterioration'] for d in data),
            total_max_row_tv=sum(max(d['movement']) for d in data),
            total_reached_movement=sum(d['reached_movement'] for d in data),
            endpoint_reached_error=data[-1]['reached_error'],endpoint_rare_error=data[-1]['rare_error'])
    return dict(occupancy=occupancy.tolist(),baseline=baseline,branch_margins=margins.tolist(),
                summary=summary,rows=rows)


def shared_margin():
    """Opponent opts out for .2, or enters a fair chance split into two subtrees."""
    outside=F(1,5)
    before=(F(0),F(0))
    after=(F(3,10),F(3,10))
    def br(pair):
        return max(outside,sum(pair)/2)
    gains=[(a-b)/2 for a,b in zip(after,before)]
    margin=br(before)-sum(before)/2
    alone=[br((after[0],before[1]))-br(before),br((before[0],after[1]))-br(before)]
    together=br(after)-br(before)
    assert alone==[0,0] and together==F(1,10)
    assert all(g<margin for g in gains) and sum(gains)>margin
    # A separate opponent can choose only one of these two continuations.
    exclusive=max(outside,*gains)-outside
    assert exclusive==0
    return dict(shared_margin=str(margin),chance_scaled_gains=list(map(str,gains)),
        standalone_br_increases=list(map(str,alone)),joint_br_increase=str(together),
        competing_alternatives_br_increase=str(exclusive),
        equal_allocation_each=str(margin/2))


if __name__=='__main__':
    print(json.dumps(dict(pinned=compare(reach),epsilon_probe=compare(np.array([.999,.001])),
                          shared=shared_margin()),indent=2))
