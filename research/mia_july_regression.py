# SPDX-License-Identifier: BSL-1.0
"""Reproduce the July Mia value without changing the cash-game benchmark."""

from fractions import Fraction
import json

import numpy as np

from mia import (MULTIPLICITIES, START, TOP, Turn, as_exact, best_receiver,
                 best_sender, local_lp, states)


JULY_LP = Fraction('0.395850086080')
JULY_CFR = Fraction('0.395829099997')
JULY_WIN_PROBABILITY = Fraction('0.697925043')


class UniformTurn(Turn):
    def challenge(self):
        actual = np.arange(len(MULTIPLICITIES))[:, None]
        claim = np.arange(self.first, TOP+1)
        return np.where(actual >= claim, 1., -1.)


def solve(turn_factory):
    values, profiles = {}, {}
    residual = 0.
    for key in states():
        turn = turn_factory(*key)
        value, profile, work = local_lp(turn, turn.continuation(values))
        values[key], profiles[key] = value, profile
        residual = max(residual, work['max_primal_residual'])

    # Certify the assembled policy with the independent best-response
    # Bellman and signal-mass recursions. Accepted claims swap roles.
    dice = tuple(Fraction(m, 36) for m in MULTIPLICITIES)
    lower, upper = {}, {}
    for key in states():
        turn = turn_factory(*key)
        sender, receiver = profiles[key]
        lower[key] = best_receiver(turn, as_exact(sender, True), turn.continuation(upper), dice)
        upper[key] = best_sender(turn, as_exact(receiver, False), turn.continuation(lower), dice)
    lo, hi = lower[START], upper[START]
    if not isinstance(lo, Fraction) or not isinstance(hi, Fraction):
        raise AssertionError("best responses must remain rational")
    if not lo <= hi or hi-lo >= Fraction(1, 10**12):
        raise AssertionError("the global policy did not certify the LP value")
    return values[START], lo, hi, residual


def enclosure(lo, hi):
    scale = 10**18
    return dict(lower=str((lo*scale).__floor__()), upper=str((hi*scale).__ceil__()),
                denominator=str(scale), width=float(hi-lo))


def check_rounding(lo, hi, reference, places):
    half_step = Fraction(1, 2*10**places)
    if not reference-half_step <= lo <= hi <= reference+half_step:
        raise AssertionError((float(lo), float(hi), float(reference), places))


def main():
    report = {}
    for label, factory in [('cash', Turn), ('uniform', UniformTurn)]:
        value, lo, hi, residual = solve(factory)
        row = dict(opening_lp_value=value, equilibrium_bracket=enclosure(lo, hi),
                   max_local_primal_residual=residual)
        if label == 'cash':
            if not lo <= Fraction('0.2224503725673593') <= hi:
                raise AssertionError('cash value disagrees with the G1 reference')
        else:
            check_rounding(lo, hi, JULY_LP, 12)
            win_lo, win_hi = (1+lo)/2, (1+hi)/2
            check_rounding(win_lo, win_hi, JULY_WIN_PROBABILITY, 9)
            row.update(july_lp_reference=float(JULY_LP), july_cfr_reference=float(JULY_CFR),
                       july_win_probability_reference=float(JULY_WIN_PROBABILITY),
                       deviation_from_july_lp=float(Fraction(value)-JULY_LP),
                       deviation_from_july_cfr=float(Fraction(value)-JULY_CFR),
                       win_probability_bracket=enclosure(win_lo, win_hi))
        report[label] = row
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
