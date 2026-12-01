# Four-head supervised metareasoning pilot

Status: preliminary, 2026-12-01. SPDX-License-Identifier: BSL-1.0.
Companion to PR #45 and the pinned-root studies (#37, #42–44).
This is a supervised learnability test, not yet recursive search amplification, NNUE deployment, or self-play RL.

## Research question

Can a shared neural representation learn LP-derived decision values, policies, sensitivities and the value of further computation? Can it use those predictions to avoid destructive refinement?
Russell and Wefald's rational metareasoning (1989–1991) supplies the decision-theoretic motivation: buy computational information only when its expected decision benefit exceeds its opportunity cost. LP slack and dual multipliers are candidate relevance signals, not themselves the price of CPU time.

## Teacher and protocol

The standalone sequence-form adapter enumerates MP, RPS, perturbed RPS, Kuhn and standard two-round Leduc (two raises per round, bets 2 and 4 chips). It uses the repository matrix payoffs, including the affine-normalized asymmetric RPS matrix. Hero is seat 0 throughout. The LP maximizes hero security with the first own decision rows pinned to p and all later decisions free. HiGHS returns the value v(p), a feasible realization plan, equality marginals and inequality residuals. The unrestricted v* is 0, 0, 0.5, -1/18 and -0.0856064240780003 respectively in native payoff units (Leduc chips, not BB). The targets are exact to solver tolerance; this pilot does not independently cross-check every solve against the existing repository oracle.

For each game generate 400 hero behavior profiles from a selected LP equilibrium completion and independent Dirichlet draws, with mixture strengths {0.001, 0.01, 0.05, 0.2, 0.6, 1}. Every third sample perturbs one root private-type row only; other samples perturb the full completion. Seed 42; randomly split into 300 training and 100 held-out profiles. No trajectory- or game-level holdout. Normalize inputs and targets using training statistics with floors 0.01 and 0.001 respectively.

Given a current completion, construct q by a deterministic opponent best response and a hero fixed-continuation backup, centered within each root row. The three candidate operations project p + eta*q back onto each root simplex for eta in {0.03, 0.15, 0.6}. Candidate continuations remain unchanged as behavior profiles. Their intrinsic pinned values are then evaluated by LP, which is free to optimize later play; actual completion security is not the measured objective.

Input is the entire hero behavior vector (excluding empty sequence) concatenated with q. Four affine heads predict:
1. scalar pinned security v(p);
2. one selected unrestricted LP-optimal root policy (constant within game);
3. row-centered pin equality duals (supergradients of v), concatenated with all opponent dual-feasibility inequality slacks;
4. three signed gains v(p_eta)-v(p).

No cost prediction, quantile prediction, or reduced-cost target was trained here. LP duals and slack labels can be nonunique or discontinuous at active-set changes. They are not certified merely by predicting them.

Architecture comparison:
- MLP64: two ReLU hidden layers of width 64, four affine heads.
- WidthNet64: layer structure from training/standard_neural_capacity.py: shared 256-wide clipped transformer with binary perspective flag, concatenated outputs, two clipped width-64 hidden layers, four affine heads. Fresh weights, not restored checkpoints. Full strategic-context vector replaces original game features. No incremental updates, quantization or original policy readout.
- FixedReLU64: fixed random ReLU features and least-squares affine heads, inspired by the existing SharedFeatureNet. Not the exact archived feature transform.

AdamW (lr 0.002), 120 epochs, ten shuffled batches per epoch, sum of normalized per-head MSEs, float32, one CPU thread. FixedReLU uses seed-0 transform and float64 least squares with rcond 1e-10, then casts coefficients to float32. All models see the same split per game. The policy output is not used to select proposals; only the control head is used at inference. No comparison to an isolated control-only model yet.

## Stopping decision

Set scalar price c=max(1e-6, median training max(0, gains)). All three corrections have equal illustrative cost c, stop has cost zero. Choose argmax of predicted gain minus c, including stop. Compare with fixed correction maximizing mean training gain (always apply) and retrospective oracle maximizing actual net gain. No LP is used online by the learned controller. The best-response-derived input is paid for even if the controller stops. Net gain is a synthetic utility, not gain per second. A better no-search baseline is trivial here: the selected LP policy is constant for each game and known offline. Therefore this experiment isolates the control prediction task and does not demonstrate improvement over an optimal learned playing policy.

## Recorded results

Held-out MAE reduction (percent) versus training-mean constant predictor for WidthNet64:

| Game | Value | Dual | Slack | Control |
|---|---:|---:|---:|---:|
| MP | 97.0 | 98.9 | 96.1 | 96.7 |
| RPS | 95.3 | 97.7 | 93.2 | 92.7 |
| RPS* | 95.0 | 98.1 | 93.3 | 93.6 |
| KP | 89.2 | 89.1 | 85.4 | 86.9 |
| LP | 49.2 | 24.4 | 32.8 | 45.9 |

Percent of retrospective oracle **net** gain (not raw gain), same operation set and illustrative price:

| Game | MLP64 | FixedReLU64 | WidthNet64 |
|---|---:|---:|---:|
| MP | 100.0 | 90.8 | 99.6 |
| RPS | 98.3 | 97.7 | 98.0 |
| RPS* | 98.6 | 98.0 | 99.2 |
| KP | 96.3 | 93.2 | 99.0 |
| LP | 90.5 | 46.1 | 70.6 |

WidthNet64 deployment diagnostic (not a certified policy):

| Game | Fixed worsens | Learned worsens | Learned stops | Fixed us | Learned us |
|---|---:|---:|---:|---:|---:|
| MP | 41% | 1% | 40% | 57.1 | 242.4 |
| RPS | 49% | 1% | 50% | 53.0 | 239.4 |
| RPS* | 53% | 1% | 49% | 54.3 | 270.1 |
| KP | 34% | 0% | 46% | 83.1 | 251.7 |
| LP | 52% | 10% | 61% | 90.7 | 303.2 |

Worsens means gross gain below -1e-8, not necessarily a meaningful blunder. Timings are 100 single-profile Python/PyTorch calls, including the common q computation and chosen correction, excluding offline teacher LPs. They are noisy diagnostic timings, not matched-time search comparisons. The learned path costs more in all games. FixedReLU MP control MAE was worse than constant by 551.3%; the net-gain score remains 90.8%. Keep this numerical failure, do not discard it. FixedReLU LP dual/slack predictions were also worse than constant. See accompanying numerical summary.

## Interpretation and limitations

There is preliminary evidence that finite-block strategic improvement can be predicted on held-out perturbations, and that choosing among a few corrections or returning reduces deterioration frequency. WidthNet64 is adequate for the toy matrix/Kuhn interpolation task but less effective than the simple MLP in Leduc. None of the architectures establishes a wall-clock advantage. The original NNUE checkpoints were not restored; no claim about the existing trained representation is justified. The policy head can memorize a constant target and is omitted from comparative MAE tables. The value head predicts a pinned security scalar, not the full counterfactual vector required at a recursive frontier. The sensitivity head is evaluated against solver-selected duals, not directional accuracy or robust safe slack. The input vector and output slack dimension grow with the full sequence form, contrary to the intended scalable implicit architecture. No evidence that auxiliary heads help the control head, that recursive stopping compounds, that actual continuation security improves, or that learning generalizes to new belief contexts. One seed, 100 held-out examples per game, no statistical confidence intervals. Existing regression suites were not rerun.

## Relation to concurrent work

Codex PR #46 reports a cheap exact-witness matched-time win on a controlled rare-type blunder, but all 20 Leduc raw bundle proposals worsened pinned loss. PR #47 reports 50/54 raw short Krylov improvements and only 12 strict acceptances. PR #48 reports equal pinned loss in ten held-out live comparisons with better deadline adherence (2 versus 5 misses) and weak transfer of sensitivity/severe-loss predictors. These are separate experiments, not part of this pilot. Their results reinforce the need for realistic defect distributions, actual cost labels, and cheap local witnesses rather than whole-game LP features. No general Leduc advantage is established.

## Next milestone

Integrate in the existing generic neural/tree harness with frozen archived readouts, rather than maintaining a second implementation. Separate static incremental game features from compact local search-context inputs (requests, reach, residual, verified bounds, slack ledger and recent costs). Generate multi-operation finite-block gains and measured costs at recursive invocations. Compare position-only, context-only, combined, control-only and four-head models; freeze vs joint fit; widths 32/64/128/256 and more data/seeds. Hold out entire trajectories, belief contexts and game variants. Include no-search, uniform, root-only stopping, recursive heuristic/neural stopping and an offline retrospective oracle. Charge inference, certification and all online work. Measure pinned and realized continuation security, meaningful blunders/tail loss, deadlines, memory, and time to target. Preserve independent convergent fallback and distinguish learned returns from sound cutoffs. Only after useful recursive search scaling is established should the joint search/self-play loop become the priority.

## Reproduction

The original chat scripts are archived alongside this report, with their original experiment logic and output paths; run from the directory containing both scripts with Python, numpy, scipy, torch, numba and threadpoolctl installed. The scripts write JSON files under /mnt/data (create that directory or edit the output path); the retry appends records to its existing JSON, so remove that file before a fresh run. The two runs use the same deterministic split.

    python negamix_four_head_pilot.py
    python negamix_original_nnue_retry.py

Reference: Russell & Wefald, Principles of Metareasoning (1991), https://doi.org/10.1016/0004-3702(91)90015-C.
