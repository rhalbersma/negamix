"""Controlled errors for recursive neural self-play. SPDX-License-Identifier: BSL-1.0."""

from numba import njit
import numpy as np


MODES = ('exact', 'absolute', 'relative', 'direction', 'magnitude', 'zero-bias',
         'negative-margin', 'average')


@njit
def perturb(target, rows, seat, mode, amplitude):
    for row in range(len(rows)):
        owner, _, _, count = rows[row]
        if seat >= 0 and owner != seat:
            continue
        vector = target[row, :count]
        if mode == 1:
            vector += amplitude * np.random.standard_normal(count)
        elif mode == 2:
            vector *= max(0., 1. + amplitude * np.random.standard_normal())
        elif mode in (3, 4):
            norm = np.linalg.norm(vector)
            if norm == 0.:
                continue
            if mode == 3:
                normal = vector / norm
                error = np.random.standard_normal(count)
                orthogonal = error - np.dot(error, normal) * normal
                length = np.linalg.norm(orthogonal)
                if length > 0.:
                    vector[:] = norm * (normal + amplitude * orthogonal / length)
                    vector /= np.sqrt(1. + amplitude ** 2)
            else:
                vector[:] = (max(0., norm + amplitude * np.random.standard_normal()) / norm) * vector
        elif mode == 5:
            for a in range(count):
                if vector[a] == 0.:
                    vector[a] += amplitude
        elif mode == 6:
            for a in range(count):
                if vector[a] < 0.:
                    vector[a] *= max(0., 1. + amplitude * np.random.standard_normal())
        elif mode == 7:
            # Error relative to local realization mass, including unplayed actions.
            vector[:] = np.maximum(0., vector + amplitude * vector.sum() *
                                   np.random.standard_normal(count))
