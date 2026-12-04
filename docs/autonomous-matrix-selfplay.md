<!-- SPDX-License-Identifier: BSL-1.0 -->

# Autonomous zero-search self-play on matrix games

This milestone uses the existing MP, RPS and perturbed RPS* payoff definitions in `matrix_ladder.py`, and the repository's half-NashConv convention. Every number below is one thousand times native half-NashConv. In particular RPS* retains its existing affine normalization and its asymmetric seat payoffs. We used seeds 0 and 42, shared hyperparameters across games, and one fixed final budget. The evaluation gate was under 1 milli-native at each of the last 32 scheduled observations for both seeds.

## Sample-only update

The simulator draws two independent moves from the current policies. It indexes the existing payoff fixture once per resulting joint action and delivers each learner its own action and signed terminal reward. Neither learner receives its opponent's action, the payoff matrix, exact action values, or any continuation lookahead. Played policies are the actor softmax plus a 2% uniform exploration component. All games within a batch use the same policy. Both seats update simultaneously after the batch.

For seat action a, each realized sample contributes (reward − b)·1[action=a]/p(a), where b is that seat's previous batch mean and p is the actual sampling distribution. The batch mean is an importance-weighted reward estimator up to a common baseline, which disappears on centering. The recipe is optimistic Hedge, the entropic version of optimistic mirror descent with the previous batch as the prediction. At step t the played natural parameters change by η(2g_t−g_(t−1)), with η=0.4. One predictor vector per seat is retained. There are no extra predictive games. The averaging accumulator is the uniform arithmetic mean of the actual played distributions. In these one-decision games this is the realization average. See [Rakhlin and Sridharan, Online Learning with Predictable Sequences](https://proceedings.mlr.press/v30/rakhlin13.html).

We screened this against sampled KL-proximal updates to a fixed uniform magnet with decaying regularization and step size. The pilot used 2,048 rounds and 1,024 samples per round. On RPS* the annealed control ended at 44.34 and 47.09 milli-native, versus 0.854 and 0.877 for optimistic Hedge. This motivated the single shared follow-up; it is not a verdict on all annealing schedules. We considered fictitious self-play. Comparing it fairly would require a separate sampled best-response learner and history replay or a policy population, so it remains outside this small baseline.

Exact matrix exploitability is a fixed-schedule observer. The update loop ignores its return and passes copies. Tests give an observer that mutates its copies and verify identical learner state. Another test checks the importance weights by enumerating a toy action distribution. Independent tree best responses cross-check the deployed checkpoints after reload. The observer never generates training labels, chooses moves, adjusts any hyperparameter during a run, or triggers early stopping.

## NNUE implementation

The actor is the existing two-accumulator FP64 NNUE at 256/64 with Gaussian initialization and two fixed root perspective tokens. One legal action row per seat and one deterministic private type make the output bias a complete natural-coordinate parameterization of the policy. Each update acts directly on that neural bias. The trunk and auxiliary heads are frozen. Belief and value heads supply no feedback. Initial network logits are aligned to the same randomized non-equilibrium logits as tabular, so the comparison isolates the representation. During training **network forward passes produce the sampled policies**; there is no separate tabular actor or tabular teacher.

For deployment the running average is encoded in the bias of a copy of the same network. Reloading this average network and taking one forward pass reproduces its zero-search policy. It needs no history buffer or averaging outside the saved model. The saved current network holds the policy after the final update, while the current curve scores the policies that actually generated each sampled batch. This is a neural-policy implementation for single-information-set games. The experiment leaves shared-feature learning and approximate projection across multiple information sets open.

## Final results

All 12 final runs passed the 32-observation average-policy gate, evaluated every 128 rounds. Each run used 8,192 updates × 4,096 sampled games = **33,554,432 sampled games**. The first through last observations in the final window were rounds 4,224–8,192. Each seed below is listed as endpoint / window maximum, in milli-native. Tabular and NNUE agree to displayed precision.

| Game | Representation | Seed 0 | Seed 42 |
|---|---|---:|---:|
| MP | Tabular | 0.076 / 0.185 | 0.163 / 0.328 |
| MP | NNUE | 0.076 / 0.185 | 0.163 / 0.328 |
| RPS | Tabular | 0.237 / 0.463 | 0.199 / 0.385 |
| RPS | NNUE | 0.237 / 0.463 | 0.199 / 0.385 |
| RPS* | Tabular | 0.126 / 0.244 | 0.286 / 0.572 |
| RPS* | NNUE | 0.126 / 0.244 | 0.286 / 0.572 |

The RPS* seed-0 NNUE row for seat 0 was approximately (0.14301, 0.42833, 0.42866), near the independently known nonuniform equilibrium (1/7, 3/7, 3/7). Uniform has exploitability about 111.1 milli-native. The worst observer-measured projection discrepancy across all six final NNUE runs was about 1.3e-15 in action probability. Current policies remained noisy: final-window median exploitability ranged from 8.09 to 21.66 milli-native across the six matched seeds/games. This is sustained averaged-policy convergence at a finite budget, without a last-iterate or asymptotic claim. The training loop timings were about 0.9–2.6 s per tabular run and 3.2–4.8 s per PyTorch run on one CPU thread in this particular vectorized simulator. The work figures count each sampled game even though the simulator batches array indexing. These timings do not predict large-game CPU search performance.

![Sample-only convergence](../results/calibration/autonomous-matrix-selfplay/convergence.png)

## Reproduction

The PR stacks directly on the existing NNUE capacity-ladder implementation at `10eac0a`. It changes no calibration recipes. From the repository root, with the established training dependencies:

```sh
export PYTHONPATH=training
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python training/test_autonomous_matrix_selfplay.py
python training/autonomous_matrix_selfplay.py /tmp/zero-pilot --forms tabular --rounds 2048 --batch 1024 --report 64 --methods optimistic annealed
python training/autonomous_matrix_selfplay.py /tmp/zero-final --forms tabular
python training/autonomous_matrix_selfplay.py /tmp/zero-final --forms nnue
python training/report_autonomous_matrix_selfplay.py /tmp/zero-final --plot /tmp/zero-convergence.png
```

The archive contains both pilot arms, final curves, the twelve final deployment checkpoints, and the independent post-reload audit. The saved checkpoints support read-only evaluation. Continuing the optimizer would also require its running reward baseline, previous force, average accumulator and random state, which are outside this bounded milestone.
