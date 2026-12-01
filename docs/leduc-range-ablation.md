# Range-independent strategic memory in Leduc

Cumulative regrets and realization-average numerators are indexed by information set in tabular CFR. The exact predictive DCFR+ update still depends on the ranges implied by current play. This ablation tests whether conditioning the neural storage and blueprint readout on the live ranges is necessary for the recurrent instability observed in PR #56.

## Controlled comparison

Both arms use the same FP64 W64 parallel-head network, Gaussian initialization, public features, root/root codec, targets, Adam schedule and exact-game implementation. The range-conditioned control evaluates the trunk once with live ranges. The range-independent arm reuses the public accumulators and the same two dense layers twice. Belief, value and CFV read the result at live ranges. Blueprint policy, regret and average read the result at fixed uniform reference ranges. The second pass adds compute and shares every trainable parameter. Both arms have 107,206 parameters, 96 public observations and 288 acting-rank information sets. The reference ranges are constants in the neural readout. Exact counterfactual and realization updates continue to use the current game reaches.

With identical public observations and private-rank indices, the invariant arm returned bitwise-identical strategic scores and decoded regret and average arrays under skewed, one-hot and seat-swapped perturbations of both ranges. This passed on both seeds. Belief, value and CFV responded to those perturbations, and their outputs were identical between the two readout modes for a given input and shared parameters.

The frozen-target comparison uses the same archived 0.117 mBB exact-regret diagnostic target and initial weights. It changes the range routing only after freezing the policy, regrets and realization numerator. This ensures both arms fit the same targets, starting from the same weights. The cold-start comparison uses two paired Gaussian seeds, 128 Adam steps per fit, K=17 exact strategic rounds per fit, and the same clock-based annealing and within-fit cosine schedule. Both runs keep the observer detached. The fixed-reference storage factorial uses the original seed-0 constant schedule of 16 Adam steps per fit, allowing direct comparison with the archived storage controls.

## Frozen targets

The target files had identical hashes across all four fits. Average exploitability below is from a deployed rollout after 2,048 Adam steps, in mBB/hand. The regret column reports relative decoded error against the frozen regret tensor at training ranges.

| Trunk and objective | Live deployed average | Fixed deployed average | Live regret error | Fixed regret error |
|---|---:|---:|---:|---:|
| Frozen, average only | 77.41 | 75.13 | 4.16% | 13.30% |
| Frozen, joint | 77.41 | 75.13 | 3.15% | 6.41% |
| Trainable, average only | 7.353 | 4.149 | 29.38% | 33.40% |
| Trainable, joint | 26.48 | 3.766 | 0.582% | 0.719% |
| Trainable, regret only | 118.80 | 104.10 | 0.0199% | 0.512% |

The trainable fixed-reference average-only fit matched the 0.117145635 mBB target to about 0.0000027 mBB at step 1,024, with relative decoded average error of 1.77e-8. By step 2,048 its relative error was 1.16%. Constant-step Adam drift persists even when changing ranges has zero effect. The training-range, target-average-range and deployed exploitabilities agree within floating-point tolerance in every fixed-reference stationary fit. The live range-conditioned average-only fit finished at 0.289 mBB under training ranges and 7.353 mBB in deployment. Training that live arm at both sets of ranges reduced its final deployed value to 1.103 mBB. Adding both range contexts to the fixed arm gives the same objective and reproduced its trajectory.

## Cold-start self-play

After 2,176 exact rounds, both fixed-reference seeds finished with lower deployed exploitability. The difference between decoding the average at current ranges and rolling out the deployed average shrank to floating-point noise. Exploitability values are in mBB/hand.

| Seed | Ranges | Current | Deployed average | Detached average | Worst deployed in final 32 fits |
|---|---|---:|---:|---:|---:|
| 0 | Live | 29.59 | 79.20 | 4.027 | 84.38 |
| 0 | Fixed | 16.33 | 53.17 | 3.821 | 67.19 |
| 42 | Live | 13.97 | 79.04 | 6.100 | 93.53 |
| 42 | Fixed | 14.56 | 65.84 | 3.621 | 67.86 |

The recurrent failure persists with invariant reads, so live range dependence is unnecessary for the failure to occur. The frozen-target result shows the fixed-reference model can represent the successful realization average and that optimizer drift can occur even on one stationary target. The test removes conditioning from all three strategic outputs together and preserves range-conditioned auxiliary losses on the shared trunk. These results cannot isolate the individual effects of the policy, regret and average routing changes. The five smaller-game reruns remain gated on a sustained Leduc pass.

### Matched wall time and projection error

| Seed | Common wall budget (s) | Live exact rounds | Fixed exact rounds | Live deployed (mBB) | Fixed deployed (mBB) | Live / fixed full-run time (s) |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 80.56 | 2,176 | 2,074 | 79.20 | 56.91 | 80.56 / 84.40 |
| 42 | 66.35 | 2,176 | 1,564 | 79.04 | 61.30 | 66.35 / 86.30 |

The full runs use the same Adam step count. The additional dense pass costs wall time. The reported seed-0 live timing comes from an isolated repeat because the first run overlapped the regression suite. The repeat reproduced every non-timing trajectory value. The seed-42 fixed current policy was worse at matched wall time (36.72 versus 13.97 mBB), despite the improvement in deployed average.

Median regret and average decoded projection errors, divided by the exact target change, were 1.96 and 1.92 for seed 0 live and 1.50 and 1.08 for seed 0 fixed. For seed 42 the ratios went from 1.29 and 1.16 to 1.29 and 1.06. The remaining projection errors are still on the scale of whole strategic updates. See the [matched trace and wall-time plot](../results/leduc-range-ablation/convergence.png) and the [machine-readable comparison](../results/leduc-range-ablation/matched-comparison.json).

## Exact-storage controls

These seed-0 arms use 2,176 exact rounds and 2,048 Adam steps, with the original live-range controls from PR #56 as the matched-strategy reference. All arms retain a neural blueprint policy. Entries are in mBB/hand.

| Regret and average storage | Live current | Fixed current | Live deployed | Fixed deployed | Live detached | Fixed detached |
|---|---:|---:|---:|---:|---:|---:|
| Neural and neural | 47.38 | 33.67 | 145.84 | 128.91 | 6.848 | 7.401 |
| Exact and neural | 11.00 | 9.012 | 117.01 | 102.29 | 0.117 | 0.136 |
| Neural and exact | 42.98 | 40.33 | 27.76 | 23.36 | 5.704 | 5.248 |
| Exact and exact | 9.731 | 7.697 | 18.25 | 7.125 | 0.156 | 0.205 |

In the exact-average arms the stored exact average and detached observer agree to machine precision. With strategy routing fixed, exact regret storage still drops the detached metric below 1 mBB. Exact average storage still improves the neural readout substantially. The neural average remained at 7.125 mBB even when its recurrent inputs included both exact memories. These controls localize distinct regret-trajectory and average-projection errors after removing live range inputs.

## Reproduction

Run from the repository root with the Python environment used for PR #56.

```bash
PYTHON=python bash training/run_leduc_range_ablation.sh /tmp/negamix-range-ablation
python training/summarize_leduc_ranges.py /tmp/negamix-range-ablation /tmp/negamix-range-summary.json --plot /tmp/negamix-range-curves.png
```

The two annealed arms run serially, reversing order on seed 42. Matched-work comparisons use 2,176 exact rounds and 16,384 Adam steps per arm. The wall-time comparison takes the latest evaluation at or below the shorter endpoint wall time for each seed. It therefore includes the extra dense pass and any rollout and evaluator overhead. Timings are observed on one CPU thread.
