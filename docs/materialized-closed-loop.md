# Materialized closed-loop CFR

This Q3-C benchmark stacks on the archived Q1/Q3-A/B benchmark in [PR #60](https://github.com/rhalbersma/negamix/pull/60). The game rules, legal actions, absolute chance reach, information-set coordinates and exact two-seat best responses are shared throughout. Every update enumerates the full game, including chance and off-path histories.

## Recurrence

The primary runs keep two copies of the public-only W64 policy network. Both are initialized to the same Gaussian model for each seed. The current network supplies behavior and learns the batch's final predictive proposal. The second network learns the normalized realization average for deployment. Neither network accepts range inputs or has a regret, average-mass, value, CFV or belief head.

Maintain FP64 tabular regret and realization-average numerators as exact scaffolding. At the start of each K=17 batch, replace only the current behavioral policy with the first network's legal probabilities. The first round therefore computes reach, counterfactual values and the own-reach-weighted averaging contribution under the injected behavior, subject to the usual alternating seat updates. The remaining rounds begin with the exact preceding predictive proposals. Cumulative regret, raw average mass and both clocks carry over between batches.

Fit each policy network to its separate exact target after the 17th round. The deployment network never supplies the behavior for the recurrence. The exact teacher starts with the same Gaussian-model policy and zero tables, discards the initialization model, and continues the tabular recurrence without further projections. The state and deployed trajectories can differ after the first projection. This is a controlled feedback experiment and makes no CFR convergence claim beyond the measured window.

Both fitting recipes reset Adam moments per target. Each uses 128 steps per network and the same clock-based decay. Joint fitting uses one cosine schedule across all weights. Sparse refinement allocates 64 steps to all weights and 64 to the history-specific sparse rows, at 0.3 times the initial joint learning rate with a fresh cosine and fresh Adam moments for that leg. This is a comparison of the two fitting recipes at equal step counts. The two policy networks cost twice the model storage and two fits per batch.

The [PR #56](https://github.com/rhalbersma/negamix/pull/56) public-only recurrence already uses the compiled materialized history arrays. This control restores its separate policy, regret and average-memory readouts and two normalization scalars. Replay the 32 fits after the archived 10,880-round gate for each seed. This tests the materialized recurrence directly and preserves its neural-memory path as an independent comparison. Its warm replay numbers are distinct from the cold-start Q3-C work.

## Leduc at 2,176 exact rounds

A pass requires the deployed policy to remain below 1 mBB/hand at all 32 final evaluations on both seeds. The current policy uses the exact same global evaluator and is reported independently. A score of 1 mBB equals 0.001 BB/hand.

| Policy update | Seed | Deployed mBB | Worst deployed in final 32 | Adam steps |
|---|---:|---:|---:|---:|
| Joint | 0 | 0.312 | 0.544 | 32,768 |
| Joint | 42 | 0.249 | 0.395 | 32,768 |
| Sparse refinement | 0 | 0.145 | 0.266 | 32,768 |
| Sparse refinement | 42 | 0.226 | 0.289 | 32,768 |

The raw traces record the exact on-trajectory average and predictive proposal alongside the two neural readouts. Mean and maximum row TV use those exact targets. The exact teacher's outputs are a separate control. Strategic history passes and exact best-response evaluation passes are counted separately.

## Topology-only comparison

The sparse gate checkpoints are the common anchors. The procedural arm consumes a public chart exported from the materialized adapter. It contains token bags, shape information, legal-action masks and information-set coordinates. It contains no history edges, terminal utilities or full hidden-state topology. The procedural arm regenerates successors through the existing rules. The two arms share neural batch size, weights, fitter, strategic arrays and clock at the fork.

The materialized solver performs two forward and two backward sweeps per round. The procedural solver performs one exhaustive recursive reach/value traversal per updating seat. Materialized best responses use three history scans per query and the procedural reference uses one recursive visit accumulating both seats' terminal coefficients. Both methods pool by the same information-set and sequence coordinates.
