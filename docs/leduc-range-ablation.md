# Range-independent strategic memory in Leduc

Cumulative regrets and realization-average numerators are indexed by information set in tabular CFR. The exact predictive DCFR+ update still depends on the ranges implied by current play. This ablation tests whether conditioning the neural storage and blueprint readout on the live ranges is necessary for the recurrent instability observed in PR #56.

## Controlled comparison

Both arms use the same FP64 W64 parallel-head network, Gaussian initialization, public features, root/root codec, targets, Adam schedule and exact-game implementation. The range-conditioned control evaluates the trunk once with live ranges. The range-independent arm reuses the public accumulators and the same two dense layers twice. Belief, value and CFV read the result at live ranges. Blueprint policy, regret and average read the result at fixed uniform reference ranges. The second pass adds compute and shares every trainable parameter. The reference ranges are constants in the neural readout. Exact counterfactual and realization updates continue to use the current game reaches.

With identical public observations and private-rank indices, the invariant arm returned bitwise-identical strategic scores and decoded regret and average arrays under skewed, one-hot and seat-swapped perturbations of both ranges. This passed on both seeds. Belief, value and CFV responded to those perturbations, and their outputs were identical between the two readout modes for a given input and shared parameters.

The frozen-target comparison uses the same archived 0.117 mBB exact-regret diagnostic target and initial weights. It changes the range routing only after freezing the policy, regrets and realization numerator. This ensures both arms fit the same targets, starting from the same weights. The cold-start comparison uses two paired Gaussian seeds, 128 Adam steps per fit, K=17 exact strategic rounds per fit, and the same clock-based annealing and within-fit cosine schedule. Both runs keep the observer detached. The fixed-reference storage factorial uses the original seed-0 constant schedule of 16 Adam steps per fit, allowing direct comparison with the archived storage controls.

## Reproduction

Run from the repository root with the Python environment used for PR #56.

```bash
PYTHON=python bash training/run_leduc_range_ablation.sh /tmp/negamix-range-ablation
python training/summarize_leduc_ranges.py /tmp/negamix-range-ablation /tmp/negamix-range-summary.json
```

The two annealed arms run serially, reversing order on seed 42. Matched-work comparisons use 2,176 exact rounds and 16,384 Adam steps per arm. The wall-time comparison takes the latest evaluation at or below the shorter endpoint wall time for each seed. It therefore includes the extra dense pass and any rollout and evaluator overhead. Timings are observed on one CPU thread.
