# SPDX-License-Identifier: BSL-1.0
"""Matched-work comparison of the G5-EQ arms. Node-visit work per round is identical across arms (same frontier, one
completed selection per round), so matched node work = matched round. LP wall time differs; matched LP time is
approximated by assuming uniform LP time per round (label: approximation)."""
import json, sys
from pathlib import Path
here = Path(__file__).resolve().parent
ctrl = {'LD4': json.load(open(here.parent / 'g5' / 'g5_traces_LD4.json'))['LD4|exact|balanced-shallow']['trace']}
for g in ('LD4', 'LP3'):
    R = {o['mode']: o for o in json.load(open(here / f'g5eq_arms_{g}.json'))}; T = R['orig']['T']; base = R['orig']['lp_secs']
    print(f'{g}: accepted bound / NC at matched rounds (node work) and at matched LP wall time (orig LP {base:.1f} s)')
    for m, o in R.items():
        rows = o['rows']; at = lambda k: (rows[k - 1][6], rows[k - 1][3])
        k = max(1, min(T, int(T * base / o['lp_secs'])))
        print(f'  {m:9s} round 40: {at(40)[0]:.3e}/{at(40)[1]:.2e}  round 80: {at(80)[0]:.3e}/{at(80)[1]:.2e}  round {T}: {at(T)[0]:.3e}/{at(T)[1]:.2e};'
              f'  matched LP time -> round {k}: {at(k)[0]:.3e}/{at(k)[1]:.2e}; node work per round {rows[0][1] / 1e3:.1f}k, LP time per round {o["lp_secs"] / T:.3f} s')
    if g in ctrl:
        tr = ctrl[g]
        print(f'  K8 control (#133) round 40: {tr[39][4]:.3e}/{tr[39][5]:.2e}  round 80: {tr[79][4]:.3e}/{tr[79][5]:.2e}  round {T}: {tr[-1][4]:.3e}/{tr[-1][5]:.2e};'
              f' node work per round {tr[0][1] / 1e3:.1f}k (actual, incl. K8 re-solve), CF {tr[0][2] / 1e3:.1f}k')
