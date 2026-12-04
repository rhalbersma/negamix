# SPDX-License-Identifier: BSL-1.0
"""Exact two-branch analytical probe of admission proxies under rare reach."""
import json
import numpy as np
from unified_calibration import classify_merit, proposal_scale

# The opponent chooses a public branch. The responder selects safe (0)
# or unsafe (-1 to itself). The opponent usually plays the first branch
# in the observed profile, but its best response is unconstrained.
initial=np.array([[.9982,.0018],[1.,0.]])
proposal=np.array([[1.,0.],[0.,1.]])
reach=np.array([1.,0.])
limit=1/4096

def score(policy):
    return float(policy[:,1].max()/2)

def run(arm):
    current=initial.copy()
    rows=[]
    for fit in range(1,33):
        alpha=limit if arm=='tiny' else proposal_scale(current,proposal,limit)
        candidate=(1-alpha)*current+alpha*proposal
        before=score(current)
        verdict=classify_merit(float(reach@current[:,1]),float(reach@candidate[:,1]))
        accepted=(arm!='merit' or verdict!='increased')
        offline_veto=(score(candidate)>=.001)
        moved=.5*np.abs(candidate-current).sum(1) if accepted else np.zeros(2)
        current=candidate if accepted else current
        rows.append(dict(fit=fit,alpha=alpha,accepted=accepted,merit=verdict,
                         max_row_tv=float(moved.max()),reached_movement=float(reach@moved),
                         rare_movement=float(moved[1]),reached_error=float(reach@current[:,1]),
                         rare_error=float(current[1,1]),exact_half_nashconv=score(current),
                         signed_deterioration=score(current)-before,offline_submilli_veto=offline_veto))
    return dict(rows=rows,endpoint=rows[-1],
                cumulative_positive_deterioration=sum(max(0.,r['signed_deterioration']) for r in rows),
                cumulative_signed_deterioration=sum(r['signed_deterioration'] for r in rows))

if __name__=='__main__':
    print(json.dumps({arm:run(arm) for arm in ('tiny','max-tv','merit')},indent=2))
