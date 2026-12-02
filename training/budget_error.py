# SPDX-License-Identifier: BSL-1.0
"""Weighted, non-intervening diagnostics for two NNUE improvement estimators."""

import numpy as np


MOVEMENT_EDGES = (1e-8, 1e-5, 1e-3)
RARITY_NAMES = ('rare_private', 'zero_private', 'rare_public', 'zero_public')


class BudgetErrors:
    def __init__(self, public, private, start):
        self.public = np.asarray(public)
        self.private = np.asarray(private)
        self.window = 0.
        self.full = (sum(t**5 for t in range(1, start+1))/start**5) if start else 0.
        self.steps = 0
        self.signed = np.zeros(2)
        self.absolute = np.zeros(2)
        self.row_signed = np.zeros((2, len(public)))
        self.row_absolute = np.zeros_like(self.row_signed)
        self.rarity = np.zeros((4, 2, 2))
        self.bin_count = np.zeros(4, dtype=int)
        self.bin_weight = np.zeros(4)
        self.bin_signed = np.zeros((4, 2))
        self.bin_absolute = np.zeros((4, 2))
        self.flips = np.zeros((2, 2), dtype=int)       # estimator × false accept/reject
        self.material = np.zeros_like(self.flips)
        self.flip_margin = np.zeros((2, 2, 2))         # exact and estimated magnitudes
        self.flip_max = np.zeros_like(self.flip_margin)
        self.material_margin = np.zeros_like(self.flip_margin)

    def update(self, fade, errors, old, candidate, weight, joint, exact_preferred, estimated_preferred):
        self.window = fade*self.window+1
        self.full = fade*self.full+1
        self.steps += 1
        delta = errors.sum(axis=1)
        self.signed = fade*self.signed+delta
        self.absolute = fade*self.absolute+np.abs(delta)
        self.row_signed = fade*self.row_signed+errors
        self.row_absolute = fade*self.row_absolute+np.abs(errors)
        totals = np.bincount(self.public, weights=joint)[self.public]
        type_fraction = np.divide(joint, totals, out=np.zeros_like(joint), where=totals > 0)
        masks = ((type_fraction > 0) & (type_fraction < .01),
                 (joint == 0) & (totals > 0),
                 (totals > 0) & (totals < 1e-6),
                 totals == 0)
        self.rarity *= fade
        for i, mask in enumerate(masks):
            part = errors[:, mask]
            self.rarity[i, 0] += part.sum(axis=1)
            self.rarity[i, 1] += np.abs(part).sum(axis=1)

        reach = weight.sum(axis=1)
        tv = .5*np.abs(candidate-old).sum(axis=1)
        movement = float(reach@tv / reach.sum()) if reach.any() else 0.
        bucket = int(np.searchsorted(MOVEMENT_EDGES, movement))
        self.bin_count[bucket] += 1
        self.bin_weight *= fade
        self.bin_signed *= fade
        self.bin_absolute *= fade
        self.bin_weight[bucket] += 1.
        self.bin_signed[bucket] += delta
        self.bin_absolute[bucket] += np.abs(delta)

        self.flip_margin *= fade
        self.material_margin *= fade
        for i, estimate in enumerate(estimated_preferred):
            false_accept = exact_preferred < 0 <= estimate
            false_reject = estimate < 0 <= exact_preferred
            if false_accept or false_reject:
                column = int(false_reject)
                magnitude = np.array([abs(exact_preferred), abs(estimate)])
                self.flips[i, column] += 1
                self.flip_margin[i, column] += magnitude
                self.flip_max[i, column] = np.maximum(self.flip_max[i, column], magnitude/self.window)
                # Same directional threshold as the original shadow summary.
                substantial = (false_accept and exact_preferred < -1e-12 and estimate >= 1e-12
                               or false_reject and estimate < -1e-12)
                if substantial:
                    self.material[i, column] += 1
                    self.material_margin[i, column] += magnitude
        return movement

    def summary(self):
        w = max(self.window, 1.)
        np.testing.assert_allclose(self.row_signed.sum(axis=1)/w, self.signed/w, atol=2e-15, rtol=2e-12)
        denom = np.maximum(self.bin_weight[:, None], np.finfo(float).tiny)
        return dict(observed_updates=self.steps, weighted_signed_error=(self.signed/w).tolist(),
                    weighted_absolute_error=(self.absolute/w).tolist(),
                    weighted_row_absolute_error=(self.row_absolute.sum(axis=1)/w).tolist(),
                    preferred_strict_flips=self.flips.tolist(),
                    preferred_material_flips=self.material.tolist(),
                    preferred_strict_flip_fraction=(self.flips/max(self.steps, 1)).tolist(),
                    preferred_weighted_flip_margins=(self.flip_margin/w).tolist(),
                    preferred_weighted_material_margins=(self.material_margin/w).tolist(),
                    preferred_max_window_normalized_flip_margins=self.flip_max.tolist(),
                    movement_bin_counts=self.bin_count.tolist(),
                    movement_bin_weight=(self.bin_weight/w).tolist(),
                    movement_bin_signed_error=(self.bin_signed/denom).tolist(),
                    movement_bin_absolute_error=(self.bin_absolute/denom).tolist(),
                    rarity_names=RARITY_NAMES, rarity_weighted_errors=(self.rarity/w).tolist())

    def attribution(self):
        w = max(self.window, 1.)
        return dict(observation=self.public.tolist(), private_type=self.private.tolist(),
                    weighted_signed_error=(self.row_signed/w).T.tolist(),
                    weighted_absolute_error=(self.row_absolute/w).T.tolist())
