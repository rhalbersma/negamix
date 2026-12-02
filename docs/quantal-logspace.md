# Quantal perturbation and log-space Bayesian consistency

Stacked on rhalbersma/negamix#64. The strategic optimizer is predictive DCFR+ throughout; the network is the three-headed belief–value–policy NNUE with persistent Adam, the equal loss weights and the 128-step fitting recipe. Benchmark: Leduc, seeds 0 and 42, in mBB/hand. Every exploitability is exact and measured in the original, unperturbed game. "worst32" is the worst value over the last 32 fits.

## Results in brief

**1. Quantal perturbation improves strategic robustness at the same measured perturbation cost, despite larger log-reach errors.**

On the frozen teacher, at matched intrinsic cost (0.161 mBB for both perturbations):

| | Uniform tremble (ε = 1e-4) | Quantal (τ = 0.1, ε = 2.324e-4) |
| --- | --- | --- |
| Max log-reach error, own context | about 2 nats | **4–6 nats** |
| Max own-context posterior TV | 0.35–0.36 | **0.60–0.75** |
| Own-strategy exploitability, worst32 | 0.61 / 0.36 mBB | **0.29 / 0.30 mBB** |
| Largest single off-path state | obs 50/53/87 among the top states | ≤ 2.5e-6 BB; obs 50/53/87 out of the top 12 |

**Interpretation: the effect is strategic, not numerical.** The Bayesian errors grow, yet the strategy improves. The logit response puts the tremble on the cheapest mistakes, so off-path posteriors weight the types for which a deviation is nearly optimal. Those are exactly the types that a deterrent response must hold indifferent. A belief error then shifts mass among types the response already deters, and does not erode a thin deterrence margin.

This matches the phase E deterrence-margin diagnosis in #64 (`docs/negamix-nnue.md`): there, similar approximation errors gave very different exploitability depending on the local strategic margin. It contradicts a purely numerical account in which smaller log-reach errors would be required.

**2. Quantal E passes for the perturbed Leduc game, on both seeds.** Configuration 4 is adopted as the reference three-headed learning configuration for Leduc:

- quantal τ = 0.1 with ε = 2.324e-4 (matched cost);
- log-space inference;
- policy KL (no relative-logit term);
- self-evaluated action values for the autonomous contexts.

**3. Log-space arithmetic alone changes nothing in Leduc.** The smallest reaches are about 1e-21, far above float64 underflow, so the off-path problem is approximation error, not underflow. Log-space propagation is still needed for long histories and repeated rare actions (synthetic tests).

**4. Negative result: relative-logit supervision at weight 1 fails** (about 200–340 mBB). Archived, not tuned.

## Milestone: Quantal E passed (perturbed Leduc game)

Phase E: the playing network's own policy head supplies PDCFR+'s proposals; random initialization; 1,024 fits. Results are in `results/quantal-logspace/E-quantal-log-1024`; the summary is in `summary.json` and `milestones/quantalE.json`.

| Seed | Teacher-conditioned, worst32 | Autonomous own, worst32 | Autonomous learned, worst32 | Exact current iterate | Unperturbed head, own / learned |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.23 | **0.25** | 0.22 | 0.013 | 0.13 / 0.11 |
| 42 | 0.19 | **0.21** | 0.19 | 0.010 | 0.12 / 0.08 |

**Controls.**
- The uniform tremble on the same seed 0, continued to 1,024 fits, still has own 1.18 mBB worst32 (`controls/E-t1e-4-1024`).
- The 512-fit quantal runs are archived. At 512 fits seed 0 had not converged: the current iterate it tracks was still about 1 mBB, and it converged around fit 620. Seed 42 passed already at 512 fits.

**Scope.**
- This is convergence in a **perturbed game**: every deployed policy carries the quantal ε-perturbation, at an intrinsic cost of about 0.16 mBB.
- With the perturbation removed from the played actions, the head scores 0.08–0.13 mBB. Those contexts are still built from the perturbed propagation, so this is not an untrembled autonomous deployment.
- **Convergence of the unrestricted, untrembled game remains open.** Further Leduc tuning is not a prerequisite for LD6.

## Oracle dependency of the action values (must eventually be eliminated)

The quantal component softmax(Q/τ) needs conditional action values Q(I, a) for every row: each acting type at each public state. In this PR they come from **exhaustive exact evaluation of the game tree** (`perturbation.action_values`, `Benchmark.targets`).

| Where | Action values used | Information required |
| --- | --- | --- |
| **Training targets** (beliefs, values, contexts of the perturbed snapshot) | the teacher's own exact Q: of σ̄ in phases A–D, of the post-batch current iterate in E | exhaustive evaluation of the teacher strategy. This is part of the exact training scaffolding, like the exact belief and value targets themselves. |
| **Teacher-conditioned evaluation** | the teacher's exact Q (`oracleQ`) | teacher strategy plus exhaustive evaluator. This context is teacher-conditioned anyway. |
| **Autonomous own and learned deployment, as run** (`q_source = 'self'`) | exact Q of the network's own untrembled learned-belief policy | no teacher information, but an **exhaustive game-tree evaluator at deployment** |
| **Autonomous deployment, oracle variant** (`*_oracleQ`, reported only) | the teacher's exact Q | hidden teacher information: oracle-assisted, never counted as autonomous |
| **PDCFR+ proposals in phase E** | none: the behaviour is the untrembled policy head | the network only |

The two autonomous variants give identical exploitability to three digits:

| Run | Self-evaluated own / learned | Oracle own / learned |
| --- | --- | --- |
| A4 seed 0 | 0.266 / 0.271 | 0.266 / 0.271 |
| E seed 0 | 0.235 / 0.209 | 0.236 / 0.210 |
| E seed 42 | 0.206 / 0.183 | 0.207 / 0.184 |

So no teacher information leaks into the autonomous result. **Deployment still depends on an exhaustive evaluator, however, and that dependence must be removed.**

The own-strategy belief context also uses exhaustive exact posterior propagation. It is an evaluation context, not a deployment mechanism; the learned-belief context needs neither.

Routes that need no exhaustive oracle at deployment, none of them implemented here:

1. **Derive Q(I, a) from the existing value head at the child public states.** Feed it the child's learned ranges, and use the public rules at terminal children. This needs no fourth head.
2. **A local re-solve** of the subgame below the decision.
3. **A dedicated action-value head**, only if routes 1–2 are shown to be insufficient.

Training targets may keep using the exact scaffolding.

## Phase A matrix

Frozen exact Q1 teacher (1.0 µBB). 512 fits; matched initialization (seed 30000 + s), budgets and recipe. Configuration 1 is #64's `A-equal-t1e-4`.

| Config | Seed | Teacher-conditioned (worst32) | Own (worst32) | Learned (worst32) | Unperturbed head, own / learned | Fit seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 1 uniform + KL | 0 | 0.31 (0.33) | 0.49 (0.59) | 0.31 (0.33) | 0.35 / 0.17 | – |
| 1 uniform + KL | 42 | 0.32 (0.34) | 0.32 (0.34) | 0.32 (0.34) | 0.19 / 0.18 | – |
| 2 uniform + log | 0 | 0.32 (0.33) | 0.49 (0.61) | 0.32 (0.33) | 0.35 / 0.17 | 360 |
| 2 uniform + log | 42 | 0.31 (0.34) | 0.31 (0.36) | 0.31 (0.34) | 0.18 / 0.18 | 881 |
| 3 uniform + log + relative-logit | 0 | 248 (251) | 325 (342) | 248 (251) | – | – |
| 3 uniform + log + relative-logit | 42 | 197 (231) | 242 (276) | 200 (234) | – | – |
| **4 quantal + log + KL** | 0 | **0.27 (0.29)** | **0.27 (0.29)** | **0.27 (0.29)** | 0.18 / 0.18 | 350 |
| **4 quantal + log + KL** | 42 | **0.29 (0.31)** | **0.29 (0.30)** | **0.29 (0.31)** | 0.20 / 0.19 | 871 |
| 5 quantal + log + relative-logit | 0 | 182 (188) | 226 (233) | 183 (194) | – | – |
| 5 quantal + log + relative-logit | 42 | 197 (209) | 211 (212) | 197 (210) | – | – |

Seed 42's fit seconds include contention with the concurrent seed-0 runs on four cores.

**Matched cost.** Both perturbations cost 0.161–0.162 mBB on the frozen teacher. At that cost the quantal ε is 2.3× the uniform ε: it spends more tremble mass, concentrated on cheap mistakes. The calibration for τ ∈ {1, 0.3, 0.1, 0.03, 0.01} gives ε = 1.36, 1.85, 2.32, 2.64, 2.83 (×1e-4); only τ = 0.1 was run.

**Choice of τ = 0.1** (in units of the maximum payoff). It is the scale on which the teacher's action disadvantages separate:
- the 90th percentile of disadvantages is 0.46, so such actions get about 1% of the tremble;
- the worst actions (1.69) get about 4e-8;
- strongly dominated actions fall to about 1e-11, below the network's leakage, which makes this a deliberately hard test.

## Diagnostics (`summary.json`)

**Belief and value accuracy are unchanged by the perturbation.** Max belief TV against the teacher is 5–7e-4 for configurations 2 and 4. Value MAE is about 1.1e-4 and CFV MAE about 3e-6, the same as #64's phase A.

**Policy errors (untrembled head against σ̄).** The maximum absolute probability error is 0.035–0.064. The relative log-probability errors are large: max about 30 nats, mean about 10 nats in configurations 2 and 4. σ̄ has 1e-11 to 1e-20 probabilities, which the KL-trained head represents as about 1e-5.

**Log-reach error by public depth** (max over states, own context; depths 0–7):

| Config | Seed 0 | Seed 42 |
| --- | --- | --- |
| uniform | 0, 0, 0, 0.77, 1.96, 1.49, 1.40, 1.69 | 0, 0, 0, 0.82, 1.92, 1.50, 1.10, 1.46 |
| quantal | 0, 0, 0, 0.57, 4.14, 3.67, 6.24, 2.19 | 0, 0, 0, 0.94, 4.41, 3.99, 6.22, 1.66 |
| quantal, phase E, 1,024 fits | 0, 0, 0, 1.10, 4.10, 3.70, 2.43, 1.93 | 0, 0, 0, 0.43, 4.11, 2.32, 0.99, 1.42 |

The errors are zero through depth 2, the on-path region. They rise where the first rare action enters (depth 3–4). They do not grow monotonically with depth: later actions mostly carry common probabilities, and the errors do not compound.

**Posterior ratio bound.** For strictly positive reaches, a history log-reach error δ implies exp(−2δ) ≤ predicted/exact ≤ exp(2δ). This is proven, and checked in `test_logspace` including tightness. Per public state, the observed maximum joint log-ratio never exceeded 2δ_h: **zero violations in every run**. The observed ratio reached 70–100% of the history error δ_h, so the bound is close to attained. The empirical log-reach errors therefore predict the posterior discrepancies well.

As the table in result 1 shows, the posterior discrepancy is not what predicts exploitability; the strategic margin is.

**Action-value amplification by the quantal logits** (`action-value-amplification.json`). The log-probability shift of the quantal component is at most 2·max|ΔQ|/τ; measured shift ≤ bound in every row:

| Run | max \|ΔQ\| (p99, mean) | Shift at τ = 1 / 0.3 / 0.1 / 0.03 / 0.01 (nats) |
| --- | --- | --- |
| A4 seed 0 (self-evaluated vs teacher Q) | 1.50 (0.70, 0.019) | 0.90 / 3.5 / 11.3 / 37.7 / 113 |
| E seed 0 (rows defined under both) | 1.3e-3 (3.1e-4, 2.3e-5) | 0.00 / 0.00 / 0.01 / 0.02 / 0.07 |

- **Phase A:** large ΔQ at off-path rows, where the network's and the teacher's conditional action values differ through the same posterior effect. At τ = 0.1 the quantal log-probabilities differ by up to 11 nats, yet exploitability is identical to three digits.
- **Phase E:** 36 of 288 rows are defined under one policy but not the other, because the target has exact zeros and therefore zero counterfactual mass; q falls back to uniform there.
- **Low temperatures amplify action-value errors as 1/τ.** This is a reason not to go below τ = 0.1 without autonomous action values of known accuracy.

**Underflow, approximation error and strategic inconsistency at obs 50/53/87.**
- *Underflow:* none. All reaches are ≥ 1e-21 in float64, and log space reproduces probability space exactly (configuration 2 = configuration 1).
- *Approximation error:* present in every configuration, as 1–6 nat log-reach errors at depth 3–6 from head leakage of about 1e-5 to 1e-4.
- *Strategic inconsistency:* only under the uniform tremble on seed 0, where the induced response shift removes a thin deterrence margin. Under the quantal perturbation those states drop out of the top 12 off-path contributions (`offpath/A4-E-quantal.json`).

**Gradients and the relative-logit failure.** Trunk gradient norms of belief, value and policy are each about 2e-5 at convergence in configurations 2 and 4 (cosines −0.3 to −0.7, as in #64). With the relative-logit term at weight 1:

| | Configs 3 and 5 |
| --- | --- |
| Relative-logit loss | stays at about 2.1–2.2, versus about 2e-5 for policy KL at convergence in configurations 2 and 4 |
| Trunk gradient norm, relative-logit | 0.09–0.17 |
| Trunk gradient norm, policy KL | 0.09–0.17 (the KL itself grows to 1e-2 to 4e-2) |
| Cosine(policy, relative) | **−0.91 to −0.99** |
| Belief and value gradients | 6e-3 to 1.5e-2 |

The two policy losses fight. The relative term chases 20–40 nat log-ratios of σ̄'s vanishing actions, which a strategic target does not meaningfully specify. The policy head ends far from σ̄ on common actions (max absolute probability error 0.3–0.8). This is archived as a negative result, and the weight is not tuned.

A principled variant would restrict relative supervision to the resolution the perturbation can see, roughly log ratios above log ε. It is recorded as a possibility, not run.

**Interpretation of the policy target.** The network always predicts the **unperturbed** CFR strategy (σ̄, or the current iterate in phase E). The perturbation is applied once, externally, in the belief and value targets, the contexts and every deployment. There is no training on a perturbed policy followed by a second perturbation. This is a quantal perturbation of a CFR strategy, not a quantal response equilibrium.

## Files

- `training/logspace.py`, `training/test_logspace.py`: log-space propagation, parity tests, extreme-probability tests, ratio-bound tests.
- `training/perturbation.py`: uniform and quantal perturbations in log space; exhaustive action values.
- `training/negamix_nnue.py`: `relative_logit_loss`.
- `training/nnue_loop.py`: options `--perturbation`, `--tau`, `--logspace`, `--relative-logit`, `--q-source`; diagnostics `measure_perturbed`, `consistency`, `centered_log_errors`. The defaults keep #64's path bitwise.
- `training/nnue_offpath.py`: substitution diagnostic for perturbed setups.
- `results/quantal-logspace/`: traces and checkpoints of all runs, including the negative ones; `summary.json`; `offpath/`; `action-value-amplification.json`.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
T=results/four-quadrant-convergence/q1/leduc/first-micro.pt.gz; O=results/quantal-logspace
for s in 0 42; do
  python training/nnue_loop.py --game leduc --seed $s --phase A --fits 512 --teacher $T --tremble 1e-4 --logspace --output $O/A2-uniform-log/leduc-$s
  python training/nnue_loop.py --game leduc --seed $s --phase A --fits 512 --teacher $T --tremble 1e-4 --logspace --relative-logit 1 --output $O/A3-uniform-log-rel/leduc-$s
  python training/nnue_loop.py --game leduc --seed $s --phase A --fits 512 --teacher $T --tremble 2.324e-4 --perturbation quantal --tau 0.1 --logspace --output $O/A4-quantal-log/leduc-$s
  python training/nnue_loop.py --game leduc --seed $s --phase A --fits 512 --teacher $T --tremble 2.324e-4 --perturbation quantal --tau 0.1 --logspace --relative-logit 1 --output $O/A5-quantal-log-rel/leduc-$s
  python training/nnue_loop.py --game leduc --seed $s --phase E --fits 1024 --tremble 2.324e-4 --perturbation quantal --tau 0.1 --logspace --output $O/E-quantal-log-1024/leduc-$s
done
python training/nnue_offpath.py $O/A4-quantal-log/leduc-0/checkpoint.pt.gz $O/E-quantal-log-1024/leduc-0/checkpoint.pt.gz --output $O/offpath/A4-E-quantal.json
python -m unittest test_logspace test_negamix_nnue test_nnue_fork            # from training/
```

Boost Software License 1.0.
