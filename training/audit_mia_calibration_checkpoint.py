# SPDX-License-Identifier: BSL-1.0
"""Audit one frozen Mia calibration checkpoint with the independent evaluator."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from audit_mia_calibration import read_checkpoint
from mia import best_response_interval, profile_values
from mia_nnue import Encoder, deployment_outputs, read_profile
from mia_nnue_audit import exploit, groups
from mia_units import MBB_PER_CASH_UNIT
from mia_value_phase_a import network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('teacher', type=Path)
    parser.add_argument('--blob', required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--bounds-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    state = read_checkpoint(None, args.blob, args.sha256)
    with args.teacher.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==state['teacher_sha256']
    teacher = read_profile(args.teacher)
    encoder = Encoder()
    target = encoder.targets(teacher, profile_values(teacher))
    model = network(encoder, state['width'], state['seed'])
    model.load_state_dict(state['model'])
    learned = state['arm'] in ('dual_bpv', 'dual_bpv_detached')
    outcomes = deployment_outputs(encoder, model, target, include_learned=learned)
    record = dict(seed=state['seed'], arm=state['arm'], step=state['step'], checkpoint_sha256=args.sha256)
    for context, output in outcomes.items():
        profile = encoder.decode(output['policy'])
        lower, upper = best_response_interval(profile, exact=True)
        precision = 10**12
        scale = MBB_PER_CASH_UNIT * precision
        lo = lower * scale
        hi = upper * scale
        gap = (hi-lo)/2
        interval = [gap.numerator // gap.denominator, -(-gap.numerator // gap.denominator)]
        print(json.dumps(dict(record, context=context, integer_units_per_mbb=precision,
                              security_bounds=[lo.numerator // lo.denominator, -(-hi.numerator // hi.denominator)],
                              rational_exploitability_interval=interval,
                              rational_exploitability_mbb=float(gap / precision))))
        if args.bounds_only:
            continue
        baseline = exploit(encoder, output['policy'])
        row_tv = .5 * (output['policy'] - target.policy).abs().sum(-1)
        for axis, group, mask, _, _ in groups(encoder):
            eligible = mask & (target.pw > 0)
            if not eligible.any():
                continue
            replaced = torch.where(eligible[..., None], target.policy, output['policy'])
            print(json.dumps(dict(record, context=context, axis=axis, group=group,
                                  policy_rows=int(eligible.sum()), mean_tv=float(row_tv[eligible].mean()),
                                  maximum_tv=float(row_tv[eligible].max()),
                                  replacement_gain_mbb=baseline-exploit(encoder, replaced)),
                             allow_nan=False))


if __name__ == '__main__':
    main()
