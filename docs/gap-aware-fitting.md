# Gap-aware fitting: a 2 × 2 factorial on the S7 contexts

This branch, `claude/gap-aware-fitting`, starts from the #106 head (a892dda). It has no LD6 training (section 5 is a pre-fit probe and a design) and makes no change to the A–E calibration recipe.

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

## 5. The LD6 counterpart: control, pre-fit probe, design and predictions

No LD6 fit was run on this branch. Codex owns the LD6 supervision-conditioning experiments; the fits below are a proposal for coordination (section 6).

### 5.1 The original-recipe control (Codex, 3591bd5 and 6138d25; not rerun)

**Start.** The certified Phase B checkpoints of `results/calibration/ld6-b-window-96` (stage B `Certified`, gate 1 milli-native in every context, window 32):
- seed 0: fit 47, `resume.pt.gz` sha256 `28947039b565…`;
- seed 42: fit 75, sha256 `3935650ea1f1…`.

**Recipe** (held fixed by every arm below):
- `negamix`/`equal` objective: belief, policy and value weights (1, 1, 1); row-mean policy KL over every row, including zero own reach; conditional-value Huber (δ = 1); factorized belief KL.
- Phase C setup: explicit ranges in the forward pass, quantal perturbation (ε = 2.324e-4, τ = 0.1), log space.
- One fit: 128 persistent-Adam steps, 64 full and 64 sparse (transform only), cosine within each half, lr = 1e-3 · (1 + rounds/16)^−½. The restored Adam moments, clocks and RNG states are shared by every cell.
- Targets: the 17-round B continuation (exact) and the Played C teacher at admission α = 1/4096.

**Which cell is the control.**
- **Original recipe:** all heads on C targets with C explicit ranges. This is the archived Played fit, reproduced bitwise by the factorial. Deployment 51.211 / 49.041 / 50.093 (seed 0) and 15.939 / 15.976 / 16.007 (seed 42).
- **No-admission reference:** all B targets with B ranges, the B continuation (bitwise). Deployment 0.491 / 0.488 / 0.439 and 0.568 / 0.575 / 0.568.

**Units and contexts.** Exact deployed exploitability in milli-native, as teacher-conditioned / autonomous Bayesian (own) / autonomous learned beliefs. Every cell is scored at the C strategic snapshot (C ranges and C action values for the teacher-conditioned context). The counterpart must use the same scoring.

**Comparable without rerunning.**
- All 16 cells per seed of the target factorial (P × B × V × input ranges), in the three contexts, plus the teacher-conditioned readout under B ranges.
- Pre-fit diagnostics: per-head losses, trunk and strategic gradient norms and cosines; post-fit parameter displacement by group; gradient strata by B reach, counterfactual mass and importance.
- The 6138d25 arms (original, mass-weighted, isolated, combined and norm-matched belief losses). Their single-fit results with B ranges and B policy/value labels; the full reintroduction with B and C ranges (original 51.944 / 51.211 and 16.338 / 16.007 worst context; mass 7.267 / 7.250 and 5.530 / 5.563; mass and isolated 9.029 / 8.634 and 5.551 / 7.033); and the three-fit moving-teacher replay (mass 7.250 / 2.201 / 6.218 and 5.563 / 4.308 / 3.511).

**What the control already says.**
- The single-fit regression is driven by the belief targets: belief main effect +39.79 / +12.86, policy +9.49 / +3.51 (learned context, B ranges).
- The belief targets act through gradient scale on the shared trunk. Mass weighting removes the belief effect (C belief labels 0.720 / 0.603 worst context).
- A residual remains with all C labels and ranges: 7.250 / 5.563 worst context under mass weighting. This residual is where a policy-objective change can act.

### 5.2 Pre-fit probe at the control (`training/gap_aware_ld6_probe.py`, `results/gap-aware/ld6-probe.json`)

**Setup.** The probe restores the same checkpoints and rebuilds the B and Played C targets exactly as the factorial does. It runs against the 3591bd5 `training/` tree via `git archive`, with no checkout. It fits nothing.

**Gap definition.** The gap is the exact deployed exploitability of the teacher-conditioned context, (BR₀ + BR₁)/2 on the materialized tree (352,945 histories, 3,240 rows). It is evaluated on the quantal-perturbed policy head with the cell's explicit ranges and action values. Gradients use the Danskin subgradient, with best responses fixed at their argmax plans.

**Provenance.**
- The gap equals the controller's `exploit` to ≤ 2.2e-16. The plan values equal native `best_responses`. The probe's deployed rows equal `deployed_policy_log` to ≤ 2.2e-16.
- The factorial's own `interference` diagnostics reproduce the archived rows, e.g. seed 0 policy loss 1.3174e-4, trunk norms 4.730e-4 (policy) and 0.8959 (C belief); seed 42 4.710e-5, 1.216e-4 and 0.4442.
- Pre-fit teacher-conditioned scores are 0.490 / 0.572, as archived.
- **Caveat:** of the four teacher-state digests, three match the archive bitwise. The realization average does not, on either seed. Its exploitability and every derived loss agree to all printed digits, so the difference is at rounding level (Numba platform). It is not a bitwise reproduction.

**Gradient norms at the start.** Trunk = transform and shared layer. Values are seed 0 / seed 42. "Precond." is ‖g / (√v̂ + ε)‖ with the restored full-Adam second moments.

| Gradient (cell) | Trunk norm | Precond. trunk | Policy-head norm |
| --- | ---: | ---: | ---: |
| imitation, B labels (B continuation) | 4.73e-4 / 1.22e-4 | 26 / 21 | 1.36e-4 / 4.9e-5 |
| imitation, C labels (Played) | 4.07e-2 / 4.43e-2 | 3.5e3 / 5.4e3 | 4.1e-2 / 4.1e-2 |
| belief, C labels, original loss (the shock) | 0.896 / 0.444 | 2.4e4 / 3.1e4 | – |
| belief, C labels, mass-weighted (6138d25) | 6.48e-4 / 2.64e-4 | – | – |
| **exact gap, λ = 1** | **1.146 / 0.468** | **2.2e5 / 2.8e5** | **0.319 / 0.284** |

**Cosines.** gap–belief(C) +0.12 / +0.06; gap–imitation within ±0.12.

**Smoothed gap (entropic best responses, temperature ρ in native units).**

| ρ | Bias, milli-native (seed 0 / 42) | Trunk norm (seed 0 / 42) | cos with exact (seed 0 / 42) |
| ---: | ---: | ---: | ---: |
| 1e-3 | 94.4 / 96.2 | 0.547 / 0.484 | +0.03 / +0.99 |
| 1e-4 | 5.77 / 5.75 | 1.02 / 0.455 | +0.98 / +0.99 |
| 1e-5 | 0.449 / 0.284 | 1.146 / 0.469 | +1.00 / +1.00 |
| 1e-6 | 0.016 / 0.011 | 1.146 / 0.468 | +1.00 / +1.00 |

**Saturation** (the Leduc D1 mechanism): the share of the first-order gap reduction available at rows whose most gap-reducing action has policy-head probability below a threshold.
- Below 1e-4: 7e-6 (seed 0), 0.28 (seed 42).
- Below 1e-2: 0.08 (seed 0), 0.44 (seed 42).
- Below 1e-6: 0 on both seeds.

**Floor cost.** Exploitability of the B teacher with a uniform floor φ: 5.88 / 5.85 milli-native at φ = 1e-2, 0.588 / 0.585 at 1e-3, 0.059 / 0.059 at 1e-4.

**Findings (E, two seeds, one start each; no asymptotic claim):**
1. **The Leduc expectation of a weak gap gradient is wrong here: this is a counterexample to transferring D1 as-is.**
   - At a certified start, 0.49 / 0.57 milli-native above the optimum, the exact gap's subgradient is large: its trunk norm equals or exceeds the original-recipe belief shock.
   - Adam-preconditioned, it is ten times the shock.
   - Cause: the gap is non-smooth at a near-optimum, and its subgradient does not shrink with the gap.
   - With these second moments, Adam would move almost every trunk coordinate by about 3·lr per step (sign-like), the same disturbance class Codex measured for the belief shock.
2. **Smoothing gives no usable middle ground at LD6 gate scale.**
   - Above ρ = 1e-5 the surrogate's own bias already exceeds the gap (≥ 0.28 milli). At ρ = 1e-4 it is above the 1-milli gate.
   - At ρ ≤ 1e-5 the surrogate is the exact subgradient (cosine 1.000).
   - The Leduc schedule (ρ from 0.05 to 1e-4, conditional units) is unusable here. The smoothed and exact variants are not separate arms on LD6.
3. **Saturation is seed-dependent.** It is negligible on seed 0 and binds 28% of the first-order potential on seed 42.
4. **A Leduc-sized floor is ruled out.** A 1% floor costs 5.9 milli-native (6× the gate). A floor that keeps its own cost at 1/17 of the gate is φ = 1e-4, which lifts head probabilities only to about 2e-5, below the 1e-4 threshold where seed 42's saturated potential lies.

### 5.3 Design: the smallest faithful subset

**Held fixed.** Only the policy term changes. Starting checkpoints, targets, ranges, belief and value terms, weights, Adam state, 128-step schedule, RNG states and scoring stay as in the control.

**Blocking.** The belief recipe is a blocking factor whose cells already exist as Codex controls:
- **O** = original belief loss (3591bd5);
- **M** = mass-weighted (6138d25).

This keeps the loss-form effect separate from belief-gradient scale.

**Policy objectives.**
- **gap(λ):** the exact teacher-conditioned gap above, replacing imitation.
- **λ_B** matches the gap's initial joint (trunk + strategic + policy-head) gradient norm to the B-label imitation norm, the size the policy term had while the fit was certified: 3.54e-4 (seed 0) and 2.06e-4 (seed 42). **λ_C** matches the C-label imitation norm: 4.25e-2 and 9.53e-2. Both are fixed per seed from this probe, before any fit.
- **hybrid:** imitation + gap(λ_B).
- **floor:** KL((1 − φ)·target + φ·uniform ‖ π), with φ = 1e-4, the largest decade whose floored B teacher costs ≤ 0.1 milli-native.

**Cells per seed** (inputs as written; P labels are irrelevant to gap arms):

| Cell | Belief | Labels (P, B, V) | Ranges | Objective | Control (worst context, seed 0 / 42) |
| --- | --- | --- | --- | --- | --- |
| O1 | original | B, B, B | B | gap(λ_B) | 0.491 / 0.575 |
| O2 | original | –, C, B | B | gap(λ_B) | 37.448 / 15.663 (P = B cell) |
| O3 | original | –, C, C | C | gap(λ_B) | 51.211 / 16.007 (Played) |
| O4 | original | B, B, B | B | gap(λ = 1) | 0.491 / 0.575 |
| M1 | mass | –, C, C | C | gap(λ_B) | 7.250 / 5.563 |
| M2 | mass | C, C, C | C | hybrid | 7.250 / 5.563 |
| M3 | mass | –, C, C | C | gap(λ_C) | 7.250 / 5.563 |
| M4 | mass | C, C, C | C | floor | 7.250 / 5.563 |
| M5 | mass + isolated | –, C, C | C | gap(λ_B) | 8.634 / 7.033 |

**Cost.** 18 single fits (9 per seed).

**Contrasts.**
- **Loss form** at fixed belief recipe and matched scale: O3 against Played; M1 against mass.
- **Policy-gradient scale:** O1 against O4 (raw against matched, from the certified start); M1 against M3.
- **Belief-gradient scale × loss form:** (O3 − Played) − (M1 − mass).
- **Feedback:** M5 against M1 in the learned context (belief-to-trunk path detached).
- **Anchoring:** M2 against M1.

**Reporting.** Report every cell in Codex's contexts and units. Also report:
- the teacher-conditioned score under B ranges;
- policy KL to the C labels, and TV on rows of zero own reach;
- parameter displacement and Adam first-moment change by group;
- the obs-2 opening margin (6138d25 witness);
- best-response passes and wall time.

**Bookkeeping.** Each gap step costs two exact best responses (about 0.6 s together on one thread here) plus the torch reach pass. Estimate about 1–3 min per gap fit.

### 5.4 Predictions, recorded before any fit

**P1 (structural, certain).** Gap arms read no policy labels. Their P main effect and every P interaction are exactly zero. O2 and O3 therefore need no P = B twin.

**P2 (negative).** Under the original belief loss, gap(λ_B) does not remove the belief-target regression.
- Prediction: O2 ≥ 10 / 5 milli-native worst context.
- Reason: the matched gap gradient (6.4e-4 / 1.7e-4 joint) is 1/1,400 / 1/2,600 of the C belief trunk shock, the same ratio imitation had.

**P3 (negative; raw scale).** O4 (gap at λ = 1 from the certified start) leaves the 1-milli gate in at least one context on at least one seed. Its preconditioned trunk step exceeds the belief shock's.
- Counterexample: if O4 stays ≤ 1 milli-native in every context on both seeds, then a large non-smooth gap step is benign at the certified start, contrary to P3.

**P4 (no harm when targets do not move).** O1 is within 0.3 milli-native of the B continuation in every context, and ≤ 1 on both seeds.

**P5 (the decisive cell).** M1 < 7.250 / 5.563 worst context, i.e. below the mass control on both seeds. M1 is not ≤ 1 milli-native in all three contexts on both seeds.
- Reasoning: with mass weighting, the residual is carried by the C policy labels, which the gap ignores (P1). It is also carried by the C ranges, which alone gave 2.244 / 1.105 worst context under B labels. A gap term at λ_B can at most hold the B-level policy behaviour.

**P6 (context split; Leduc finding).** Gap arms improve the teacher-conditioned context more than the autonomous ones: own − teacher-conditioned is larger than in the matched imitation cell. Leduc: gap fits lost a quarter of their acceptances under own propagation.

**P7 (target fidelity).** Gap arms end farther from the C policy labels (policy KL) than imitation. TV on zero-own-reach rows is larger than imitation's, because the gap subgradient is proportional to own reach there.

**P8 (null).** The floor arm M4 is within ±1 milli-native of the mass control in every context. A floor of 1e-4 is too small to reach seed 42's saturated actions, and imitation does not saturate (Leduc D1).

**P9.** M3 (λ_C) is worse than M1 (λ_B) on at least one seed. It is P3's scale effect at a 120–460× larger coefficient.

### 5.5 What would show that the loss change helps, and what would show it doesn't

**Helps.** All of the following must hold:
- At fixed belief recipe and matched scale, M1 or M2 improves on the mass control by ≥ 2 milli-native worst context on both seeds.
- No context is worse than the control.
- O1 satisfies P4.
- The improvement survives the autonomous contexts (P6 not violated by an own or learned increase).

Passing the 1-milli gate in a single fit would be a stronger result, but it is not certification. Certification needs the unchanged 32-fit window, the moving-teacher replay and both seeds. The acceptance threshold is not relaxed.

**Does not help.** Any of the following:
- an improvement < 2 milli-native on either seed;
- an improvement confined to the teacher-conditioned context;
- O1 > 1 milli-native;
- the effect reverses sign across seeds, as the policy–belief interaction did in 3591bd5.

In each case, report the result and stop the loss-form line. A gap gain that appears only at λ_C or λ = 1 is a scale effect, not a loss-form effect.

**Separation of causes.** Checkpoint quality is held fixed: same start, and seed is reported separately, never pooled. Differences between O and M blocks are belief-recipe effects (Codex's). Only within-block contrasts at matched scale are attributed to the loss form.

## 6. Proposal for coordination (not a decision)

**Objective (proposed for a diagnostic only).** Run the hybrid policy term inside Codex's mass-weighted belief recipe:

imitation (row-mean KL, unchanged) + λ_B · exact teacher-conditioned gap, with λ_B matched to the B-label imitation norm (3.54e-4 seed 0, 2.06e-4 seed 42).

Replacement-gap, λ_C, raw λ = 1 and floor are the controls of section 5.3. Smoothed and exact gaps coincide at every temperature usable on LD6 (5.2).

**Rationale.**
- On Leduc the gap objective beat imitation for the shared network at a matched budget: 13–16/40 against 0/40 at 1×; 19–25/40 against 10/40 at 4×.
- On LD6 the residual after mass weighting is policy- and range-driven, which is the regime where that helped.
- The imitation anchor is kept because the gap leaves zero-own-reach rows unconstrained (P7). Phase C semantics also assume that the network tracks the teacher.

**Expected effect.** P5: a reduction below the mass control, not a single-fit gate pass. On Leduc the gap fits had fatter tails and no held-out generalization, so a smaller autonomous gain than teacher-conditioned gain is expected (P6).

**Risks to the C5 theory (#95, `docs/c5-search-audit.md`; `docs/c5-followups.md`, d6465c6):**
- **Selection (class (c)).** A gap-trained head moves to another ε-equilibrium (Leduc: KL 1.4–1.9 from the targets at acceptance), while the value head keeps teacher typed values. Condition (C) of Theorem 6.1, and the pairing rule of follow-up §1.2, need values that dominate the typed best response against the continuation actually deployed. A policy/value selection mismatch is exactly the Δ term that did not decay in fixture G2 (own-pairing). Any gap arm must log the value head against the exact typed best-response CFVs of the deployed policy.
- **Margins.** Minimizing the gap drives the exploiter towards indifference ("deterrence becomes indifference", audit row 15). That zeroes the trunk margins μ_p and the Theorem 2.4 slacks that cap transport and nested acceptance rely on, so more changes would be rejected conservatively. Positive margins (strict incentive caps, §5.2 of #95) are not an objective of the gap.
- **Range dependence (class (e)).** The gap is trained at explicit teacher ranges but deployed at own or learned ranges. Class (e) policies cannot be certified by continuity. The Leduc train/deploy loss (19 → 14, 25 → 19) is the measured instance.
- **Zero reach.** The gap subgradient vanishes on rows of zero own reach, so off-path rows drift (P7). Zero-reach deterrence (#95 part 1, Theorem 3; the obs-2 witness) is not protected by the gap. It is protected only by imitation or by caps.

**Risks to certification gates.**
- The gap is the gate's own metric: the whole-game exploitability in the teacher-conditioned context. Training on it makes gate passage in that context non-independent evidence. The autonomous contexts and the moving-teacher window must carry the decision, and certificates of a gap-trained network should say so.
- The gate threshold, the window and the admission rule stay unchanged.
- The whole-game best response is available only because LD6 is materialized. Larger games would need boundary or cap-based local gaps (C5 §2–3), which this proposal does not provide.

**Not changed.** No production admission rule, controller behaviour, recipe, checkpoint or certification threshold is changed by this branch. Sustained Phase C remains paused.

Boost Software License 1.0.
