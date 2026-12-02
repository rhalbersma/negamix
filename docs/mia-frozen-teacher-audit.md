# Mia frozen-teacher diagnostic

This diagnostic holds the FP64 W64 network, feature map, three head losses, initialization, seeds, minibatches and 2,048-step Adam schedule fixed. The changed input is the frozen teacher. The LP teacher uses the equilibrium policy and continuation values. The autonomous teacher uses the bottom-up BH realization average, after 8,192 local rounds without LP feedback, and uses the exact continuation values of that fixed profile. The autonomous policy file SHA-256 is 8398687554112fdbd9d785a8fd42220929fa946769d06514973cc4aa255e66d5.

Both teacher profiles use the canonical cash game. The independently certified opening value is 0.4449007451 BB. The bottom-up teacher's two-seat rational exploitability is 0.000770489 mBB/hand. The LP teacher is within 2e-12 mBB/hand of equilibrium. Evaluators allow deviations throughout all 61 reduced turn-entry states. They do not use LP values or the teacher's continuation handoff when scoring a deployed policy.

## Matched frozen fits

All values in this table are independently evaluated exploitability in mBB/hand at 2,048 Adam steps.

| Teacher | Seed | Teacher-conditioned | Own-strategy beliefs | Learned beliefs |
| --- | ---: | ---: | ---: | ---: |
| LP | 0 | 72.46 | 76.47 | 75.63 |
| LP | 42 | 105.63 | 103.41 | 100.47 |
| Autonomous BH | 0 | 50.78 | 45.56 | 47.49 |
| Autonomous BH | 42 | 47.44 | 45.54 | 47.05 |

Autonomous-teacher deployment is below 100 mBB/hand on both seeds at checkpoints 1,024 and 2,048. Neither teacher reaches 10 or 1 mBB/hand. The autonomous target has substantially lower policy and belief error. In teacher context, its mean row policy TV is 0.028 and 0.039, versus 0.180 and 0.185 under the LP teacher. This measures the fit to these particular equilibrium and near-equilibrium profiles. It does not show that autonomous teachers in general are easier to learn. None of the three belief contexts closes the remaining gap.

## Which rows affect play

The grouped audit measures mean and maximum policy TV, typed value RMSE in BB, posterior TV contributions and independent global exploitability. A policy substitution replaces a single group of deployed rows with its teacher rows, then evaluates the resulting fixed policy in the original game. Other groups and their decisions stay fixed. Gains overlap across groupings and cannot be summed.

Across both teachers and seeds, the largest one-group gain within each of the public-coordinate axes is the opening previous claim, budget three and the first throw. For the autonomous fits, repairing budget-three rows reduces learned-belief exploitability by 35.76 and 34.89 mBB/hand. The opening group alone gives gains of 24.31 and 21.33 mBB/hand. Rollers have the higher typed value RMSE at decision states, yet the most valuable role to repair is the receiver on autonomous seed 0 and the roller on seed 42. Private ranks contribute differently to value and policy error. For example, the largest value RMSE among private-rank buckets is the double four for LP and autonomous seed 0, and 63 for autonomous seed 42. Receiver actions have no observed dice type and are recorded as their own bucket.

## Perspective, reach and continuation audit

The regression test traverses all entries. The dice-weighted first-throw typed values equal the local profile value to the new roller. The receiver value has the opposite sign. When a receiver accepts, the old roller receives minus the value of the shared child keyed by the accepted claim and the throws used. Each new die pair is independent. The sum of a type's action masses on throw j equals its dice probability times the carry from preceding rerolls. All final signals together have mass one. For a reached claim the posterior divides the claim's typed flow by its total mass. A zero-mass claim leaves its receiver belief and conditional receiver value undefined. Both are masked. Its roller deviation values stay defined.

The shared child stores a value conditional on entry. Parent reach enters only when a parent weights its accepting branch. The code never adds reaches from alternative parents into the child's local game. The absolute receiver action values in the optimizer include incoming signal mass. The network targets instead contain on-policy typed values, with reach applied separately. The independent best-response evaluator recomputes unilateral continuations. All contracts use internal cash units. Reports alone convert by 2 to BB and 2,000 to mBB.

[Convergence plot](../results/mia-autonomous/convergence.png) · [Autonomous fit trace](../results/mia-autonomous/frozen-autonomous-nnue.jsonl) · [LP group audit](../results/mia-autonomous/group-audit-lp.jsonl) · [Autonomous group audit](../results/mia-autonomous/group-audit-autonomous.jsonl)

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=results/mia-autonomous/bottom-up-bh.npz
python training/mia_nnue.py --profile "$p" --save /tmp/mia-frozen-autonomous
python training/mia_nnue_audit.py results/mia-autonomous/mia-{0,42}-2048.pt
python training/mia_nnue_audit.py --profile "$p" /tmp/mia-frozen-autonomous/mia-{0,42}-2048.pt
python training/mia_nnue_components.py --profile "$p" /tmp/mia-frozen-autonomous/mia-{0,42}-2048.pt
python -m unittest discover -s training -p 'test_mia_nnue.py'
```

## Matched policy and boundary ablation

The factorial reuses the 128-round offline BH probe from the LP-teacher study. The tabular policy is now the frozen autonomous average. The exact boundary arm still uses the LP entry values, and the neural boundary arm integrates the fitted value head over the known dice distribution. Both are held fixed during each solve. Global evaluation uses independent rational best responses in the original game. All entries are exploitability in mBB/hand.

| Initial policy | Continuation | Seed 0 | Seed 42 |
| --- | --- | ---: | ---: |
| Autonomous BH | Exact | 3.36 | 3.36 |
| Autonomous BH | Neural | 49.35 | 71.32 |
| Neural | Exact | 3.67 | 3.25 |
| Neural | Neural | 50.23 | 70.35 |

The same neural policies cross the 10 mBB/hand gate with exact continuation values. Their learned boundaries erase that gain on both seeds. The exact-boundary update also worsens the much stronger tabular starting policy. These finite table updates start with new accumulators and give no equilibrium-preservation guarantee. Mean entry-value error is 0.068 and 0.117 BB. The largest errors are 0.274 and 0.373 BB. This reproduces the main value-head finding from the LP-teacher case after changing the teacher.

The moving-teacher experiment was stopped during Phase B. The two-seed frozen results establish the 100 mBB/hand gate for autonomous teachers. No frozen deployed policy passed 10 mBB/hand, and learned continuation values remain the main limitation in the offline factorial. Moving-teacher and closed-loop experiments remain paused while this is isolated. GT1 follows the Mia baseline.

[Autonomous component trace](../results/mia-autonomous/component-audit-autonomous.jsonl)
