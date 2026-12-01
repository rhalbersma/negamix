# SPDX-License-Identifier: BSL-1.0
"""Phase-E factorial (proposal source x target snapshot), forked from the converged D1 checkpoints (fit 512).

Cells: X = exact proposal (the optimizer keeps its own iterate; no neural feedback), D = separate policy-only
proposal network, E = the three-headed playing network's policy head; target = realization average or post-batch
current iterate. E-average is omitted: feeding sigma-bar back as behaviour is not PDCFR+ (see docs).

Per cell and seed, over the fits after the fork: final and worst-of-last-32 exploitability in the three belief
contexts; exact current-iterate and realization-average exploitability (final, and max over the last 32 fits);
neural tracking error (policy TV between the learned-context deployment and the target); inter-fit target drift;
proposal error against the optimizer's own iterate; deployed-policy drift."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

CELLS = ('X-average', 'X-current', 'D-average', 'D-current', 'E-current')


def summarize(rows, fork_fit=512):
    rows = [r for r in rows if r['fit'] > fork_fit]
    last = rows[-1]
    window = [r for r in rows if r['fit'] > last['fit'] - 32]
    out = dict(fit=last['fit'], rounds=last['rounds'], fits_after_fork=len(rows))
    for label, key in (('teacher_conditioned', 'deployed_snapshot'), ('autonomous_own', 'deployed_own'),
                       ('autonomous_learned', 'deployed_learned'), ('exact_current', 'exact_current'),
                       ('exact_average', 'exact_average'), ('target_trembled', 'teacher_average')):
        out[label] = last[key]
        out[label + '_worst32'] = max(r[key] for r in window)
        series = np.array([r[key] for r in rows])
        out[label + '_median_after_fork'] = float(np.median(series))
    for key in ('policy_tv_mean_learned', 'policy_tv_max_learned', 'target_drift_tv_mean', 'target_drift_tv_max',
                'proposal_tv_mean', 'proposal_tv_max', 'deployed_drift_tv_mean', 'deployed_drift_tv_max'):
        vals = [r[key] for r in window if key in r]
        if vals:
            out[key + '_mean32'] = float(np.mean(vals))
            out[key + '_max32'] = float(np.max(vals))
    return out


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = {}
    for seed in (0, 42):
        for cell in CELLS:
            path = args.root/f'F-{cell}'/f'leduc-{seed}'/'trace.jsonl'
            if not path.exists():
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            report[f'{cell}/leduc-{seed}'] = summarize(rows)
    args.output.write_text(json.dumps(report, indent=1))
    print('%-22s %4s | %-17s %-17s %-17s | %-15s %-15s | %-9s %-9s %-9s' % (
        'cell', 'fit', 'TC (worst32)', 'own (worst32)', 'learned (worst32)', 'cur (max32)', 'avg (max32)',
        'trackTV', 'drift', 'propTV'))
    for name, s in report.items():
        print('%-22s %4d | %6.3f (%6.3f)  %6.3f (%6.3f)  %6.3f (%6.3f)  | %6.3f (%6.3f) %6.3f (%6.3f) | %.2e  %.2e  %.2e' % (
            name, s['fit'], *(1e3*s[k] for c in ('teacher_conditioned', 'autonomous_own', 'autonomous_learned',
                                                 'exact_current', 'exact_average') for k in (c, c + '_worst32')),
            s.get('policy_tv_max_learned_mean32', np.nan), s.get('target_drift_tv_max_mean32', np.nan),
            s.get('proposal_tv_max_mean32', np.nan)))


if __name__ == '__main__':
    main()
