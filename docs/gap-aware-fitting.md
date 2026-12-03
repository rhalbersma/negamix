# Gap-aware fitting: a 2 × 2 factorial on the S7 contexts

This branch, `claude/gap-aware-fitting`, starts from the #106 head (a892dda). It has no LD6 training and makes no change to the A–E calibration recipe.

**Code and data.**
- Code: `training/gap_aware.py`.
- Tests: `training/test_gap_aware.py`.
- Results: `results/gap-aware/`.

**The question.** When a learner fails the exact acceptance test, which of three separate causes is responsible?
- **Representation:** parameter sharing in the three-headed NNUE.
- **Objective mismatch:** imitating the selected target instead of minimizing the exact gap.
- **Optimization failure:** the optimizer does not reach what its objective and representation allow.

## Design

| | imitation loss | strategic gap loss |
| --- | --- | --- |
| **free logits** (one vector per context and continuation row) | arm 1 | arm 2: exact and smoothed variants |
| **shared network** (the existing three-headed NegamixNNUE, Leduc seed-0 E-quantal base) | arm 3 | arm 4: exact and smoothed variants |

**Losses.**
- **Imitation.** The mean over continuation rows of KL(target ‖ policy), S7b's policy loss, averaged over contexts. It is identical for both representations.
- **Exact gap.** The exact conditional saddle gap (BR₀ + BR₁) / joint mass of each context's continuation game, by its subgradient. `ContinuationGame` equals the native check to 1e-15 (#106, F3).
- **Smoothed gap**, a differentiable surrogate. Every best-response max is replaced by t·log Σ exp(Q/t), with t = ρ·Z (Z the context's joint mass, so ρ is in conditional units). ρ is annealed geometrically from 0.05 to 1e-4.
  - It is an upper bound on the exact gap at every t, monotone in t, and converges to it (tested).
  - It is reported as a separate variant from the exact subgradient.
- **Shared network inputs.** The network's policy head is read at every public state of the context's subtree, with the teacher-propagated ranges, which are the S7b training-row inputs (float32, 2e-8 from float64). Only the policy enters either loss.

**Same start, same contexts, matched compute.**
- **Start.** Every arm starts from the base network's policy at the fitted contexts; the free logits are its log-probabilities.
- **Compute.** Every arm runs **1,000 full-batch Adam steps**, with cosine-decayed learning rates: free 0.1 → 0.001, shared 1e-3 → 1e-5.
- **Matching rule:** equal optimizer steps, and therefore equal gradient evaluations (steps × contexts).
- **Extra cost of the gap arms:** 2 best-response passes per context per step, reported. Wall time excludes the exact evaluations.

**Contexts.**
- S7b's 40-context memorization fixture: the first 40 train-split contexts of Leduc d2.
- A larger set: the first 160.
- The shared fits are also evaluated on 40 held-out contexts, which are not fitted.

**One oracle.** Every arm and variant is evaluated by the native exact check (`Local.check`) at τ = 1e-2:
- free logits: the fitted policy;
- shared network: the fitted, teacher-propagated candidate and the **deployed** candidate (`FrozenNetwork.reconstruct`, own-policy propagation, as the search queries it).

## 1. Factorial results (`results/gap-aware/factorial.json`)

The base network at the start accepts 1/40 (median gap 1.03, worst 4.90, KL 2.29) on the fixture, and 5/160 on the larger set.

| Contexts | Arm | Accepted (fitted) | Gap median | Gap worst | KL to targets | Deployed: accepted, median | Held-out deployed (median) | Gradient evaluations | BR passes | Wall time |
| ---: | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 40 | free × imitation | **39/40** | 0.00098 | 0.0154 | 0.00049 | – | – | 40,000 | 0 | 5 s |
| 40 | free × gap (exact) | 36/40 | 0.00066 | 1.19 | 1.66 | – | – | 40,000 | 80,000 | 37 s |
| 40 | free × gap (smoothed) | 37/40 | 0.00085 | 0.047 | 1.45 | – | – | 40,000 | 80,000 | 43 s |
| 40 | shared × imitation | 0/40 | 0.26 | 1.10 | 0.10 | 0/40, 0.28 | 0/40 (0.42) | 40,000 | 0 | 11 s |
| 40 | shared × gap (exact) | 13/40 | 0.087 | 1.93 | 1.90 | 10/40, 0.19 | 5/40 (0.49) | 40,000 | 80,000 | 48 s |
| 40 | shared × gap (smoothed) | **16/40** | 0.060 | 1.79 | 1.71 | 11/40, 0.10 | 2/40 (0.57) | 40,000 | 80,000 | 53 s |
| 160 | free × imitation | **159/160** | 0.00035 | 0.0154 | 0.00027 | – | – | 160,000 | 0 | 21 s |
| 160 | free × gap (exact) | 140/160 | 0.00056 | 1.19 | 1.00 | – | – | 160,000 | 320,000 | 172 s |
| 160 | free × gap (smoothed) | 145/160 | 0.00060 | 1.19 | 0.92 | – | – | 160,000 | 320,000 | 192 s |
| 160 | shared × imitation | 0/160 | 0.22 | 1.25 | 0.14 | 0/160, 0.21 | 0/40 (0.45) | 160,000 | 0 | 49 s |
| 160 | shared × gap (exact) | 18/160 | 0.15 | 1.94 | 1.09 | 18/160, 0.21 | 1/40 (0.31) | 160,000 | 320,000 | 194 s |
| 160 | shared × gap (smoothed) | 17/160 | 0.16 | 1.74 | 1.05 | 17/160, 0.27 | 1/40 (0.32) | 160,000 | 320,000 | 215 s |

The mechanism checks and the separate analysis of the three causes follow in section 2.

## 2. Mechanism checks (`results/gap-aware/diagnostics.json`, `gap_aware.py --diagnose`)

**D3: the base network**, the common start. On the fixture it accepts 1/40 in both the fitted and the deployed candidate (median gap 1.03 and 1.02). On the held-out contexts it deploys 1/40 (median 0.70, worst 6.78).

**D1: the free gap arms' failures are optimization failures (saturation).**
- **Which contexts.** The exact-gap arm leaves 4 fixture contexts above τ (S7a indices 880, 882, 883, 905; final gaps 0.011, 0.050, 0.013, 1.19). Each has a certified feasible point: a fresh exact solve reaches a gap of at most 1e-9 there (#106 F3b certifies all 40).
- **What they have in common.** The base start gives the actions that solution needs a probability of only 6e-8 to 1.4e-5, and they stay at 5e-9 to 1e-7 after 1,000 steps.
- **Mechanism.**
  - The subgradient of the gap with respect to a logit is the action's probability times its advantage (softmax Jacobian), so it vanishes on saturated actions.
  - The KL gradient for an action with target mass t is about −t, whatever its probability. This is why free imitation escapes the same start (39/40).
- **Control.** The same exact-gap arm from a desaturated start (the base policy mixed with 1% uniform) accepts **39/40** (median 6.7e-4, worst 0.047). The failure lies in the start under the softmax parameterization, not in the objective or the representation. The replay used to read the final policies matches the factorial exactly.

**D2: the shared arms at 4× the steps** (4,000 steps each; matched to each other, not to the 1× factorial). Each cell reads fitted / deployed accepted, with the median of the fitted candidate:

| Shared arm | 1,000 steps (of the 4,000 schedule) | 2,000 | 4,000 | KL at 4,000 | Deployed worst at 4,000 | Held-out deployed at 4,000 |
| --- | --- | --- | --- | ---: | ---: | --- |
| imitation | 1 / 1 (0.149) | 3 / 3 (0.065) | **10 / 10** (0.041) | 0.019 | 1.62 | 1/40 (0.44) |
| gap (exact) | 14 / 10 (0.079) | 12 / 10 (0.052) | **19 / 14** (0.015) | 1.83 | 3.65 | 1/40 (0.63) |
| gap (smoothed) | 13 / 12 (0.045) | 17 / 16 (0.014) | **25 / 19** (0.0062) | 1.46 | 2.12 | 1/40 (0.76) |

Wall time at 4,000 steps: imitation 44 s, exact 182 s, smoothed 243 s.

## 3. The three causes, kept separate

**Objective mismatch** (same representation, imitation against gap):
- **Free logits: none binds.** Imitation is the *better* objective here: 39/40 and 159/160 accepted at KL 3–5e-4, against 36–37/40 and 140–145/160 for the gap.
  - Its optimum, the target, is certified acceptable (#106 F3c), and free logits get close enough.
  - The gap arms' shortfall is the optimization failure of D1.
  - The objectives do reach different points: the gap arms end at KL 0.9–1.7 from the targets, i.e. at other acceptable ε-equilibria.
- **Shared network: the mismatch materializes, through the limited fit.** At equal steps, the gap objective accepts far more than imitation:
  - 13–16/40 against 0/40 at 1×;
  - 19–25 against 10 fitted, and 14–19 against 10 deployed, at 4×.

  A shared network cannot fit every row of every context. Imitation spreads its error uniformly over rows, while acceptance weights rows by reach and best-response sensitivity. The gap objective spends the capacity where acceptance needs it.
- **What the gap objective costs.**
  - **Target fidelity:** KL 1.4–1.9 against 0.02.
  - **Tails:** the deployed worst gap is 2.1–3.7 against 1.6.
  - **Generalization:** none. Every shared arm deploys 1/40 on the held-out contexts at 4×, the base network's own rate. At 1× the gap arms deploy 5/40 and 2/40, and imitation 0/40.

  The gap-trained network finds acceptable points per context; it does not learn a transferable rule.
- **Surrogate versus exact subgradient.**
  - The entropic surrogate is better for the shared network: 25 against 19 accepted, 0.0062 against 0.015 median, and a smaller deployed worst (2.1 against 3.7), at 4×.
  - For free logits the two are equivalent on 160 contexts (145 against 140); on 40 the surrogate has the better worst case (0.047 against 1.19).

**Representation** (same objective, free against shared):
- Under every objective, sharing costs most of the acceptance at these budgets. Within the representation comparison, 1× is matched compute; the 4× shared runs exceed the free arms' budget:
  - imitation: 39 (free) against 0 (shared, 1×) and 10 (shared, 4×);
  - exact gap: 36 against 13 and 19;
  - smoothed gap: 37 against 16 and 25.
- **This is not a certified representation limit.** No shared optimum is certified, and the shared arms are still improving at 4× (D2). Part of the shortfall is shared-network optimization: the measured quantity is "shared at this budget".
- **What is certified:** the free representation reaches 39–40/40 with either objective, from a non-saturated start. The targets are consistent: every context is certified feasible, and no two contexts collide on a network input (#106 F3, F3b).

**Optimization failure:**
- **Free gap arms:** saturation (D1). It is closed by a 1% uniform floor at the start, with the objective and the representation unchanged.
- **Shared arms:** the acceptance still rises from 1× to 4× in every arm, so 1,000 steps is under-optimized for all three. The comparison above is therefore at matched budgets, not at optima.
- **A train/deploy input mismatch, separate from all three.** The shared network is fitted on teacher-propagated ranges and deployed with its own propagation. For imitation-trained networks the difference is small (#106 F2; here 10 against 10). For gap-trained networks it costs a quarter of the acceptances (19 → 14, 25 → 19), because gap training moves the policy, and with it the propagated ranges, away from the teacher's.

## 4. Relevance to Phase C (#105)

**Codex's observation** (#108): a 1/64 proposal blend moved LD6 seed 0 by only 0.0059 reach-weighted TV, yet drove current-policy exploitability above 9 milli-native.

The findings here are on Leduc contexts, not LD6, so this is a mechanism comparison, not a reproduction.
- **Average distances do not control the exact gap.**
  - Small KL suffices only when it is very small: free logits need KL ≲ 5e-4 here (F3 measured gap ≈ 5 × KL on one path).
  - A shared network at KL 0.10 is accepted nowhere (median gap 0.26).
  - Conversely, accepted points exist at KL 1.4–1.9 from the targets.

  Distance and acceptance level sets are far apart. A tiny reach-weighted TV moving exploitability by milli-units is the same phenomenon: the gap weights rows by best-response sensitivity, which an average distance ignores.
- **Admission by distance budgets is therefore unsafe**, and an exact or certified gate is needed. This supports holding production acceptance rules until the full deployment gate survives admission.
- **Gap-aware fitting is not a drop-in for proposal targets.**
  - It raised the fitted acceptance of a shared network at a fixed budget.
  - It also lost target fidelity, fattened the worst case, did not generalize, and degraded under the deployment's own belief propagation.
  - Any use for proposals would still need the exact deployment gate on every admitted change.
- **Saturation stalls gap-directed corrections.** A gap-reducing correction that moves along the gap's (sub)gradient stalls on near-pure strategies, because the gradient is proportional to the action's probability. Proposals near pure strategies, as blended proposals can be, would need a probability floor or a non-softmax parameterization for such corrections to make progress. Here a 1% uniform floor took the free gap arm from 36/40 to 39/40.

Boost Software License 1.0.
