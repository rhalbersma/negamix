# Mia frozen-teacher calibration

The immutable starting point is Negamix #105 at `42fe014`. The W64 three-head network has 141,040 trainable parameters. The matched screen forks both seeds from the common 2,560-step exact-range PV checkpoint, including Adam and minibatch RNG. A separate transfer restores the later 4,096-step PV pair from the same commit. The frozen target is the autonomous BH realization-average profile, with independent whole-game exploitability of 0.000770489 mBB/hand. One BB is 0.5 internal cash units.

The matched screen adds 1,024 Adam steps per arm from identical checkpoint state for each seed. The role-balanced minibatch, learning rate, teacher, widths and payoff units are common. The policy and value coefficients are 0.05 and 1, with the belief coefficient set to 1 only in the BPV control. The mean Huber value reduction is inherited.

The realization-weighted arm uses the roller's own reroll reach times private-dice probability. The receiver has no prior decision in the local turn, so all legal receiver rows are retained. The weights use the same local entry measure in all 61 turn-entry games. Weighted policy and belief losses use fixed denominators. Public-mass belief weighting uses the unnormalized probability of a claim or arrival at a throw under this measure, with zero mass on unsupported posteriors. Dual inputs combine equally weighted teacher-conditioned and explicitly reconstructed own-strategy Bayesian contexts. The latter is refreshed every 128 steps and detached before fitting.

| Arm | Seed 0 teacher / own | Seed 42 teacher / own |
|---|---:|---:|
| Existing exact-range PV | 14.618 / 15.051 | 10.374 / 10.244 |
| Own-realization-weighted PV | 13.469 / 13.817 | 10.278 / 8.721 |
| Dual-input weighted PV | 11.595 / 11.869 | 9.328 / 7.955 |
| Dual-input weighted BPV | 50.291 / 47.549 | 61.124 / 59.586 |
| Dual-input weighted policy alone | 8.011 / 8.603 | 6.135 / 6.369 |

Exploitability is in mBB/hand. The BPV arm's learned-belief endpoints are 100.416 and 75.311. The PV arms deploy with explicit beliefs. The policy-only arm is a diagnostic control, with its stored value head held at the 2,560-step checkpoint. Raw traces contain the replay metrics, matching conditions, per-context errors, per-head gradients and immutable model/Adam/RNG identifiers.

At the matched screen's final sampled update, policy/value trunk gradient cosines were −0.458 and −0.677 in dual PV. The weighted value gradient norm was 2.35 and 1.20 times the policy gradient norm. In the BPV arm, belief gradients opposed policy on both seeds (cosines −0.311 and −0.245) and had larger weighted norms. Policy-only fitting at the same width improved direct strategy accuracy. These controls demonstrate optimization interference for the tested joint losses. They leave the minimum achievable approximation error at W64 open.

The paired fixed-width continuation starts from the dual-input policy-only checkpoints at step 3,584 and fits the value head with its trunk input detached. The policy and value heads remain part of the same architecture. This diagnostic separates value approximation from changes to the shared strategy representation. Fit evaluations occur every 128 Adam steps using the independent whole-game best-response evaluator. Sub-gate rows must agree with the independent rational evaluator. The certification record checks the last 32 consecutive evaluated fits for each seed in all applicable contexts and retains maxima and medians.

The 4,096-step checkpoints reproduced their archived teacher/own scores exactly. Seed 0 went from 11.198 / 11.562 to 5.803 / 7.372 after a 1,024-step transfer with detached value gradients. Seed 42 went from 10.896 / 10.065 to 4.916 / 4.798. The earlier fork at 8,192 steps reached worst-context endpoints of 4.452 and 5.081, with 32-fit maxima of 6.800 and 6.725 and medians of 5.254 and 4.589. Typed value RMSE at these endpoints remained above 80 mBB. The loss trade-off therefore persists even when policy exploitability improves.

The initial variance control forks seed 0 at step 6,144 for 512 Adam steps with 384 minibatch rows per role versus 96. This processed the same number of sampled examples as 2,048 standard steps. The control scored 3.411 mBB/hand versus 5.916 at equal Adam steps and 4.452 at equal sampled examples. This motivated a paired larger-batch test from the 8,192-step checkpoints, with the same width, learning rate, teacher, and deterministic evaluation protocol.

At 10,240 steps, the larger-batch test reached 2.870 and 3.068 mBB/hand in the worse of the two exact-range contexts. The independent rational evaluator confirmed both scores. Replacing only the teacher's policy rows for three-throw turn entries reduced own-Bayesian exploitability by 2.491 mBB on seed 0. The overlapping opening and first-throw replacements also materially improved the deployed policy. These substitutions localize the residual; their gains are measured one at a time.

A separate occupancy-weighted control uses forward enumeration of accepted claims on the frozen teacher's Markov DAG to compute each entry's visitation mass. It mixes the resulting visitation-weighted policy objective equally with the full-coverage objective. Both parts preserve the same total optimization weight per role. This is separate from the unchanged larger-batch continuation and keeps a positive share of the original weight on rows outside the teacher's self-play support.

The base **own-realization** weighting is local to a turn. In the roller loss it multiplies previous reroll reach by current dice chance. Every legal receiver row keeps its own-reach weight because the receiver has made no earlier within-turn decision. **Ordinary occupancy** incorporates both players' actions and chance. The control applies ordinary occupancy at the public turn-entry boundary, with the original own-realization weights inside the turn. It does not further downweight receiver rows by their within-turn claim probability. **Counterfactual reach** keeps chance and opponent action factors while excluding the acting player's own action factors along the relevant history. Neither Phase A control uses a counterfactual-reach weighting of the policy loss. The low-reach audit stratifies by full teacher occupancy, including receiver claim mass, and separately measures each stratum's strategic effect by exact best-response substitution.

## Completed fixed-width run

The final 32 evaluations span steps 10,368–14,336 inclusive. A shared best checkpoint minimizes the worse of the two context scores, over the complete large-batch run. The table uses teacher-conditioned / own-Bayesian order throughout.

| Seed | Best shared checkpoint | Endpoint at 14,336 | 32-fit maximum | 32-fit median | Peak-to-peak |
|---|---|---:|---:|---:|---:|
| 0 | step 12,544, 2.235 / 2.074 | 2.036 / 2.352 | 3.532 / 4.002 | 2.606 / 2.382 | 1.495 / 1.955 |
| 42 | step 11,264, 2.385 / 2.251 | 2.938 / 2.058 | 4.284 / 4.106 | 3.066 / 2.400 | 1.899 / 2.142 |

Seed 0's 16-fit medians moved from 2.743 / 2.557 to 2.426 / 2.335. Seed 42's moved from 2.820 / 2.385 to 3.368 / 2.503. Thus the late window has materially different trends across seeds despite lower supervised KL. The teacher/own context KL fell from 0.001028 / 0.001025 to 0.000354 / 0.000354 on seed 0, and from 0.000724 / 0.000723 to 0.000245 / 0.000245 on seed 42. Within the final window, Pearson correlations of context KL with exact exploitability were 0.19 / 0.04 and −0.38 / 0.09. Context KL tracks an unweighted policy-row evaluation; the reach audit separately computes the exact weighted training criterion for the matched endpoints.

The large-batch run added 6,144 Adam steps and 4,718,592 sampled examples per seed after step 8,192. Each example contributes a teacher/own prediction pair for policy fitting. Per-seed fit-loop wall times were 900.3 and 896.5 seconds, including evaluation and archive work. Both seeds share the frozen teacher, with no new strategic rounds or proposal fits. The seed 0 shared best was restored by replaying from step 12,288 and reproducing both archived scores.

## Completed matched entry-occupancy control

Both branches start from each seed's same 10,240-step checkpoint. They add 1,024 Adam steps, process 786,432 sampled examples per seed, and use the same persistent Adam state, role-balanced minibatches, learning-rate schedule and initial RNG. Occupancy changes only the policy objective. The eight-fit control has no 32-fit window.

| Seed | Matched base endpoint | Occupancy best and endpoint | Occupancy 8-fit maximum | Occupancy 8-fit median | Occupancy peak-to-peak |
|---|---:|---:|---:|---:|---:|
| 0 | 2.791 / 2.155 | 1.320 / 1.306 | 4.181 / 3.990 | 2.118 / 2.107 | 2.861 / 2.684 |
| 42 | 2.385 / 2.251 | 1.430 / 1.414 | 3.659 / 3.728 | 2.008 / 1.939 | 2.229 / 2.314 |

Occupancy's first-to-last four-fit median moved from 2.275 / 2.243 to 1.771 / 1.742 on seed 0 and from 2.926 / 2.180 to 1.528 / 1.500 on seed 42. The matched base passed through smaller peaks of 2.916 and 3.078 in the worst deployment context. The occupancy excursion preceded a lower endpoint on both seeds. The occupancy runs took 153.9 and 154.5 seconds per seed. The same 1,024 steps of the base run took 184.6 and 175.0 seconds under concurrent experiments.

The occupancy control on seed 0 lowered exact exploitability while ordinary context KL went from about 0.000655 to 0.000672. On seed 42 context KL stayed around 0.00048 as exact exploitability fell. At the matched endpoint, the own-Bayesian KL under each branch's trained weights was 0.000647 and 0.000480 for base, 0.000563 and 0.000393 for occupancy. The objective weights differ, so use the common unweighted KL and exact best responses for between-branch comparisons.

### Gradients and low-reach decisions

At the matched endpoints, 12 seeded minibatch draws estimate the ratio of policy gradient variance to squared mean gradient norm. Increasing the role batch from 96 to 384 lowered the ratio from 0.435 to 0.113 and from 0.283 to 0.080 on the two base checkpoints. The occupancy checkpoints went from 0.455 to 0.101 and from 0.469 to 0.180. These diagnostics use the corresponding strategically weighted policy loss and do not update the networks. At batch 384, a counterfactual value gradient through the shared trunk had median cosine with policy of +0.018 / −0.054 for base and −0.100 / −0.024 for occupancy. The actual value trunk gradient is zero in both arms because that path is detached. Belief has zero supervision weight.

In the own-Bayesian context, substituting teacher policies for all rows with teacher occupancy from 10⁻⁶ to 10⁻³ reduced exploitability by 0.033 / 0.016 mBB at the base endpoints and by 0.077 / 0.247 mBB at the occupancy endpoints. Seed 42 shows the largest additional strategically relevant low-reach error despite the stronger deployed policy overall. In the 0 to 10⁻⁶ positive-occupancy tier, mean row TV rose on both seeds while the measured substitution gains stayed below 0.00001 mBB. These are grouped substitutions with the rest of each policy fixed. They do not assign an additive error to each individual row.

Phase A remains above the 1 mBB/hand acceptance threshold. The 8-fit control supplies neither a passing endpoint nor a 32-fit window. Both checkpoint lineages and Adam states are preserved at the same width. The findings demonstrate sensitivity to sample weighting and optimization at fixed capacity. They do not establish a representational limit.

## Reproduction

Use the autonomous BH profile archived in the Mia G2 work, and the original Phase A `autonomous-pv-p0.05-mean-64-SEED-2560.pt` files. Their hashes appear in the restore trace. Run on a single thread per seed from the repository root.

```bash
python training/audit_mia_calibration.py AUTONOMOUS_BH_NPZ START_PT \
  --seed SEED --arms pv realization dual dual_bpv dual_policy --end 3584

python training/audit_mia_calibration.py AUTONOMOUS_BH_NPZ START_PT \
  --seed SEED --arms dual_value_detached --fork-arm \
  --blob POLICY_3584_BLOB --blob-sha POLICY_3584_SHA256 \
  --end 8192 --interval 128
```

The blob and SHA-256 are in the seed's matched-screen trace. The optional `--archive --save-every 2048` flags store resumable milestones via the repository's authenticated artifact route.

Use the 8,192-step blob for `--arms dual_value_detached_large_batch --role-batch 384 --fork-arm --end 10240 --interval 128 --save-every 512`. Resume that recipe from 10,240 to 14,336, or fork the same 10,240-step blob with `--arms dual_value_detached_occupancy --role-batch 384 --fork-arm --end 11264 --interval 128 --save-every 512`. The latter reproduces the matched control. Use `python training/report_mia_calibration.py --traces results/calibration/dice/mia/A` to regenerate the endpoint summaries, and `training/audit_mia_calibration_reach.py` with the two checkpoint pairs for the reach and gradient comparisons.
