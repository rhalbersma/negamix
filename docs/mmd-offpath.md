# Magnetic mirror descent on Leduc: does its failure share the off-path mechanism?

This work adds native magnetic mirror descent (MMD) to the C++ backend (#73) and asks one question: is MMD's poor last-iterate exploitability on Leduc caused by the off-path Bayesian-amplification pathology found in neural learning (#64, #66, #71)? In that pathology:
- rare equilibrium actions leak probability;
- log-reach errors follow;
- the posterior shifts at an off-path public state;
- the continuation response becomes exploitable.

All quantities are exact: no sampling, float64. Exploitability is half-NashConv in native units. In Leduc, 1 unit is one big blind of 2 chips, so 1e-3 = 1 mBB/hand. Scope: stages 1–5 on the small-game controls and Leduc. LD6 was not run.

## Verdict

1. **The Leduc failure reproduces.**
   - **MMD at 20,000 iterations.** No MMD configuration gets below 2.7e-3 in the last iterate (best grid run 3.2e-3, Euclidean). Typical values are 1e-2 to 1e-1. The published behavioural schedule gives 1.31e-2.
   - **CFR baselines at 20,000 iterations.** The CFR+ current iterate is at 1.5e-3, its average at 1.6e-6. The PDCFR+ current iterate is at 9.9e-8.
   - **MMD at 200,000 iterations.** The best MMD last iterate reaches only 2.8e-4.
2. **Two components, neither of them Bayesian amplification.**
   - **(a) Slow on-path convergence of the magnet trajectory (H3).** This dominates while MMD is still far from equilibrium. It is all of the remaining error for the variants that normalize their feedback.
   - **(b) A deterrence failure at one off-path public state.** This is obs 53, `krrc|K|k`: seat 1 acts after seat 0 checks the King flop following check, raise, re-raise, call. The reference reaches it with public probability 1.3e-14. In the most converged unnormalized iterates it carries 20–65% of the exploitability.
3. **The off-path component is counterfactual reach starvation (H2), not Bayesian amplification (H1).** Three observations rule out H1:
   - the same failure appears with an exact posterior (posterior TV 0.002, Euclidean) and with a completely wrong one (TV 0.998, entropy);
   - restoring the reference's upstream policy, and with it the beliefs, removes nothing;
   - replacing only the responder's rows, with beliefs unchanged, removes it.

   Three observations support H2: the responder's counterfactual mass there is 1e-5 to 1e-17; its rows stay near where they were whatever the posterior; and the deviator's Q type ends with a strictly profitable deviation (+0.004 to +0.028) where the reference deters it by 0.027. Variants that step in conditional units remove the off-path component entirely: the local conditional step, and a sequence-form MMD whose dilated weights are counterfactual masses.
4. **The matched-cost perturbations of #66 do not help MMD.**
   - **Uniform and quantal perturbations:** they leave original- and perturbed-game exploitability unchanged or worse (3e-4 to 7e-3).
   - **Entropy MMD:** the off-path component disappears, consistent with H2, because the tremble feeds the starved signal. The on-path error remains.
   - **Euclidean MMD:** its own leakage on the deviation (4e-3, far above ε) keeps the off-path failure.
5. **LD6 replication is not warranted as a test of H1.** A cheap H2 check is optional; the plan is at the end.

## Implemented algorithms (`cpp/include/negamix/mmd.hpp`)

**Notation.** For seat i:
- x is the sequence-form strategy, with x_(I,a) = x_p(I) π(a|I);
- g is the sequence-form utility gradient: terminal payoffs pooled by the seat's last own sequence and weighted by chance × opponent reach (`sequence_values`). No reach division is involved; it is the first pass of the repository's exact best response;
- q_cf(I, a) is the counterfactual action value (`evaluate`), and q_cf(I, a) = g(I, a) + Σ_{J∈C(I,a)} Σ_b π(b|J) q_cf(J, b), checked in the tests;
- the conditional value is q_cf divided by the row's counterfactual mass, the repository convention.

**1. Dilated sequence-form MMD (the extensive-form method).**
- **Mirror map.** ψ(x) = Σ_I w_I x_p(I) d(π_I), with d the negative entropy or ½‖·‖² and w_I = 1 unless stated.
- **Step.**

      x_{t+1} = argmin_x  η⟨−g_t, x⟩ + αη B_ψ(x; ρ) + B_ψ(x; x_t)

  ρ is the magnet. With ℓ = −ηg − ∇ψ(x_t) − αη∇ψ(ρ) and β = 1 + αη, the step is argmin ⟨ℓ, x⟩ + βψ(x). It is solved bottom-up, children first:

      c_I(a) = ℓ(I, a) + Σ_{J∈C(I,a)} C_J,   C_I = min_{π∈Δ} ⟨c_I, π⟩ + β w_I d(π)

- **Entropy:** π_I = softmax(−c_I/(βw_I)) and C_I = −βw_I logsumexp(−c_I/(βw_I)). For w = 1 this equals the literature form s(I, a) = (ηg + log π_t + αη log ρ)/β + Σ_J W_J with W = logsumexp(s), which the tests check.
- **Euclidean:** π_I = Π_Δ(−c_I/(βw_I)), a simplex projection, and C_I = ⟨c_I, π_I⟩ + ½βw_I‖π_I‖².
- **Gradient of ψ:** ∇ψ(y)_(I,a) = w_I d′(π_I)_a + Σ_{J∈C(I,a)} w_J (d(π_J) − ⟨d′(π_J), π_J⟩).
- **Updates:** simultaneous (both seats from x_t) or alternating.
2. **Local counterfactual MMD (a different method).** π_{t+1}(I) ∝ [π_t(I) ρ(I)^{αη} e^{η q_cf(I)}]^{1/(1+αη)} on raw counterfactual values, ignoring the dilated structure. It coincides with method 1 on a single simplex.
3. **Local conditional MMD (a different method).** The same step on conditional values. Rows with zero counterfactual mass get q = 0, so only the magnet acts there. This is the behavioural form of the MMD paper's EFG experiments (Sokota et al., ICLR 2023, App. H.3 "unweighted" and H.5). Its fixed point with a uniform magnet is an α-agent QRE.

**Magnets.**
- `fixed`: uniform, or any given strategy.
- `copy`: ρ ← π_t every K iterations. This is an inexact proximal-point method; the experiments use K = ⌈5/(αη)⌉, a nominal inner contraction of e⁻⁵.
- `mix`: ρ ← ρ^{1−r}π^r, the paper's H.5 rule. Schedules η_t = η/t^p and α_t = α/t^p are available.

**Perturbed games.**
- **Played strategy.** The played strategy is σ = (1−ε)π + εq with a fixed q, so each local set is Δ_ε = (1−ε)Δ + εq.
- **Gradient.** MMD optimizes π in the perturbed game: g is pooled under the opponent's played σ.
- **Mirror map.** The dilated map lives on the perturbed treeplex through π = (σ − εq)/(1 − ε). Each local prox becomes a prox in π with the chain-rule factor (1 − ε):
  - c → (1 − ε)c;
  - C_I gains εΣ_a c_a q_a;
  - ∇ψ gains the corresponding (1 − ε)⁻¹ terms.
- **CFR baseline.** The CFR-family baseline in the perturbed game regrets π with counterfactual values under σ, times (1 − ε), and averages σ's realization weights (`perturbed_advance`).

**Regularized-game gap.** For the game max_x0 min_x1 u − αB(x0; ρ0) + αB(x1; ρ1) the gap is R_0 + R_1 + α(B_0 + B_1). R_i = max_x u_i − αB(x; ρ_i) is computed twice: by the prox and evaluated explicitly, and by the prox's root cost.

**Log space.**
- **Representation.** Entropy iterates are stored as log-probabilities; `policy` = exp. Probabilities may underflow to 0 while the logs stay finite; nothing is clamped.
- **Topologies and Python.** Both topologies run the same code: procedural and materialized trajectories are bitwise identical. Python bindings: `mmd_advance`, `mmd_regularized`, `mmd_prox`, `mmd_psi`, `perturbed_best_responses`, `perturbed_advance`, `sequence_values`, `counterfactual_values`, `counterfactual_mass`. The Python wrapper is `training/mmd.py`.

## Validation (stage 1)

`training/test_mmd.py`: 17 tests, all pass. `cpp/tests/test_mmd.cpp` passes in CTest, which runs 6/6. The existing `test_cpp_backend` suite (16 tests, bitwise parity) still passes.

| Check | Result |
| --- | --- |
| Sequence gradient: Σ g·x + root term = root value; q_cf = g + Σ_children π·q_cf; q_cf = Python `evaluate`; mass and conditional = `Benchmark.targets` | pass (≤ 1e-13) |
| Single simplex (MP, RPS, RPS\*): dilated = local-cf = π_t ρ^{αη} e^{ηq}, normalized, to the power 1/(1+αη) | pass (1e-14) |
| Dilated entropy step = literature closed form s = (ηg + log π + αη log ρ)/β + ΣW (Kuhn, Leduc, random iterate and magnet) | pass (1e-11 relative) |
| ψ and ∇ψ against the definition in sequence form, by finite differences (entropy and Euclidean; ε ∈ {0, 0.1}; unit and random weights) | pass |
| Prox against SLSQP and against sequence-space convexity probes (entropy and Euclidean, ε ∈ {0, 0.05}, weights); root cost = objective | pass |
| Full MMD step against direct numerical minimization of η⟨−g,x⟩ + αηB(x;ρ) + B(x;x_t), from definitions | pass |
| Realization-plan feasibility: rows sum to 1, σ ≥ εq, flow constraints x_p = Σ_a x_(I,a) after 50 steps | pass |
| Regularized gap: explicit = dual (1e-12); gap ≥ 0; gap → 1e-16 at the fixed point; exploitability ≤ (gap + αD_max)/2 | pass |
| Simultaneous and alternating updates reach the same regularized fixed point (Kuhn) | pass (1e-9) |
| Fixed magnet → regularization bias; copy magnet (K = 200) → Nash: RPS\*, KP3 < 1e-7 | pass |
| Log space: start probabilities 1e-300, η = 1e4: finite; rows normalized; policy = exp(log policy) bitwise | pass |
| Procedural = materialized MMD trajectories, bitwise (all feedbacks, mirrors, simultaneous and alternating, ε > 0) | pass |
| Perturbed best response: ε = 0 is bitwise `best_responses`; ε > 0 is attained by the realized pure response | pass |
| Perturbed PDCFR+: perturbed exploitability < 1e-6 (KP3) | pass |
| Tabular diagnostics: both additive decompositions telescope to BR_i − u_i | pass |

**Controls.** 20,000 iterations; current / average exploitability (`results/mmd-offpath/controls*.jsonl.gz`).

| Method | MP, random start, α = η = 0.5 | RPS, random, α = η = 0.5 | RPS\*, α = 0.05, η = 0.5 | KP3 | KP13 |
| --- | --- | --- | --- | --- | --- |
| dil-ent, fixed uniform magnet | 2e-16 | 2e-16 | 1.2e-2 (bias) | 5.0e-2 (bias, gap 8e-17) | 1.2e-1 (bias) |
| dil-ent, copy magnet | 8e-17 | 2e-16 | 6e-17 | 3e-16 | 1.1e-3 |
| dil-euc, copy magnet | 0.53 (unstable) | 0.45 (unstable) | 0.10 (unstable) | 3e-16 | 6.5e-12 |
| local-cf, copy | 8e-17 | 3e-16 | 4e-16 | 4e-16 | 1.3e-3 |
| local-cond, copy | 8e-17 | 1e-16 | 4e-16 | 2.5e-2 | 2e-16 |
| CFR+ (current / average; uniform start) | 0 | 0 | 1.6e-2 / 1.3e-5 | 1.0e-2 / 6.7e-6 | 1.0e-3 / 3.5e-7 |
| PDCFR+ | 0 | 0 | 3e-17 | 8e-17 | 3e-16 |

**What the controls show.**
- **Correct behaviour.** With uniform starts, MP and RPS sit at the equilibrium from step 0 (trivial); the table therefore uses random starts there. The fixed magnet converges to the regularized saddle point (gap ≈ 1e-16); its exploitability is the regularization bias. The copy magnet reaches machine precision when each epoch solves its regularized game.
- **Failure modes, matching theory.**
  - **Stepsize above α/L².** Simultaneous entropy MMD at η = 0.5, α = 0.05 cycles in MP and RPS from a random start (0.5–0.8), while alternating converges. Euclidean MMD needs a smaller η/α than entropy.
  - **Magnet copied too often.** K = 10 cycles (KP3 0.32), because the inner problem is not solved before the magnet moves.
  - **Annealing α alone.** With η fixed, annealing α degenerates to unregularized mirror descent (RPS\* 0.33).
- **KP13 is the first reach-sensitive control.** Dilated and local-cf stall near 1e-3, while local-cond (conditional units) reaches 2e-16.

## Leduc reproduction (stage 2)

20,000 iterations from the uniform strategy; last iterate / realization average. The full grid is in `results/mmd-offpath/leduc.jsonl.gz`, with traces and early/best/final checkpoints.

| Configuration | Last iterate | Average | Best transient | Regularized gap |
| --- | --- | --- | --- | --- |
| Published H.3 behavioural: local-cond, η_t = 1/√t, α_t = 5/√t | 1.31e-2 | 2.81e-2 | 1.31e-2 | – |
| Published H.5: local-cond, α = 1, η = 0.1, mix 0.05 | 9.17e-2 | 3.74e-3 | 1.48e-2 | – |
| H.5 constants, dilated entropy | 3.40e-1 | 5.59e-2 | 1.68e-1 | 3e-4 |
| H.5 constants, dilated Euclidean | 2.60e-2 | 1.65e-2 | 2.60e-2 | 5e-6 |
| dil-ent, fixed, α = 0.1 / 0.01 / 0.001 (best η) | 0.797 / 0.146 / 1.5e-2 | – | – | 1e-15 / 1e-16 / 2.6e-3 |
| dil-ent, copy, α = 0.01, η = 3 | 1.37e-2 | 2.0e-3 | 4.8e-3 | 4e-8 |
| dil-ent, copy, α = 0.1, η = 30 | 4.69e-2 | 1.4e-3 | 2.5e-2 | 6e-5 |
| dil-euc, copy, α = 0.1, η = 0.3 | 3.24e-3 | 7.9e-3 | 2.7e-3 | 3e-9 |
| local-cf, copy, α = 0.01, η = 3 | 7.42e-3 | 1.7e-3 | 7.4e-3 | – |
| dil-ent, unregularized, η = 3 | 0.541 | 5.6e-3 | 0.20 | – |
| CFR+ | 1.47e-3 | 1.60e-6 | | |
| PDCFR+ | 9.94e-8 | 2.57e-8 | | |

At 200,000 iterations (`leduc-long.jsonl.gz`):

| Method | Last iterate |
| --- | --- |
| dil-euc, copy, α = 0.1, η = 0.3 | **2.8e-4** |
| local-cond, copy, α = 0.1, η = 0.03 | 5.7e-4 |
| dil-ent, copy, α = 0.01, η = 3 | 1.8e-3 |
| published H.3 schedule | 3.7e-3 |
| local-cf, copy | 6.0e-3 |

**Work.** Dilated MMD costs one sequence-gradient traversal per simultaneous iteration, the same as one of the two traversals of a CFR+ round. A Leduc run of 20,000 iterations takes about 1 s.

**Comparison with the cited submission.** The submission reports, on Leduc after 20,000 iterations, entropy MMD at 3.75e-2, Euclidean MMD at 2.42e-1 and RT-CFR+ at 2.09e-8.
- **Access.** I could not access the OpenReview page (bot check), so its units and exact MMD variants are unverified. If its exploitability is in chips (the OpenSpiel convention), it is 1.9e-2 and 1.2e-1 in these units.
- **Agreement.** Our 20,000-iteration numbers have the same order: 1.3e-2 published schedule, 1.4e-2 best dilated entropy, 3e-3 to 2e-1 Euclidean depending on η/α, against 1e-7 for PDCFR+.
- **Euclidean on small games.** The submission's "Euclidean MMD reaches machine precision on Battleship 2×2" has an analogue here: dil-euc copy on KP3 (3e-16) and KP13 (6.5e-12).
- **Separating the possible failures.**
  - **Not an implementation failure:** the validation and controls pass.
  - **Fixed magnet:** pure regularization bias. The gap converges to 1e-16, at exploitability 0.146–0.797.
  - **Moving magnet:** convergence failure. With the inner gap at 1e-8 to 1e-11, the outer trajectory is slow.

## Localization (stage 3)

The tool is `training/tabular_offpath.py`, the tabular analogue of `nnue_offpath.py` and `nnue_mechanism.py`. Exact exploitability is recomputed for every substitution. The reference is the Q1 Leduc realization average (1.0e-6).

**Caveat on reference substitution.** Equilibria are not unique, so substituting the reference's rows mixes two strategies; greedy substitution coverage can stall below 50%. The primary localization is therefore an **exact additive decomposition** of each best responder's gain BR_i − u_i over its information sets, the performance-difference identity, in two forms:
- **σ-reach:** the candidate's own reach × (max_a Q^BR − Σ_a π Q^BR), with nonnegative terms;
- **BR-reach:** the best response's reach × the action gain under the current continuation. Its terms can be negative.

Coverage below is the smallest number of public states covering 50/90/99% of the σ-reach decomposition (`results/mmd-offpath/diagnostics/*.json`).

| Checkpoint | Exploitability | States for 50/90/99% | Share in states the reference reaches with p ≥ 1e-3 | Largest single-state substitution |
| --- | --- | --- | --- | --- |
| dil-ent fixed α = 0.01 (bias), final | 0.146 | 8 / 55 / 85 | 89% | 2% (obs 72) |
| dil-ent copy, 20k, best transient | 4.8e-3 | 5 / 19 / 40 | 92% | 6% (obs 90) |
| dil-ent copy, 20k, final | 1.37e-2 | 3 / 11 / 28 | 99% | 25% (obs 44 `krrc|J|r`, on-path) |
| dil-ent copy, 200k, final | 1.77e-3 | 2 / 6 / 18 | 86% | **20% (obs 53 `krrc|K|k`, off-path)** |
| dil-euc copy, 200k, final | 2.81e-4 | 1 / 11 / 36 | 97% | **65% (obs 53)** |
| H.3 local-cond, 200k, final | 3.71e-3 | 2 / 15 / 41 | 100% | 1% (obs 69) |

**The two decompositions disagree on location, but the substitution test agrees with the BR-reach form.**
- **σ-reach.** Exploitability appears on-path, at root and preflop decisions (obs 0, 1, 20, 58). Those are the states where the candidate fails to steer into the exploiting line.
- **BR-reach, unnormalized 200k iterates.** It assigns 75–122% to the off-path state seat 0 reaches after its own off-path check (obs 54 `krrc|K|kr`).
- **Substitution.** It agrees with BR-reach: the exploitable rows are seat 1's response at obs 53, which feeds obs 54.

**Reach of obs 53.**

| Profile | Public reach of obs 53 |
| --- | --- |
| Reference | 1.3e-14 |
| dil-ent, self-play | 2.9e-10 |
| dil-euc, self-play | 1.4e-5 |
| Exploiting best response of seat 0 | 8.2e-2 |

**Mechanism chain at obs 53, 200k iterations.** Seat 0 is the deviator; the deviation is "check" at obs 52 `krrc|K|`.

| Link | Reference | dil-ent copy | dil-euc copy |
| --- | --- | --- | --- |
| P(check \| J, Q, K) at obs 52 | 6e-18, 3.9e-12, 4e-15 | 0, 7e-49, 4.3e-8 | 0, 4.3e-3, 0 |
| Max \|log-reach error\| at obs 53 | – | 84.6 nats (Q under-weighted) | 20.8 nats (Q over-weighted) |
| Deviator posterior (J, Q, K) | 0, 0.998, 0.002 | 0, 0, 1.0 | 0, 1.0, 0 |
| Posterior TV | – | **0.998** | **0.002** |
| Responder rows (check, raise), J / Q / K | .53/.47, .89/.11, 0/1 | .70/.30, .80/.20, .09/.91 | .70/.30, .83/.17, .17/.83 |
| Response TV (max over rows) | – | 0.17 | 0.17 |
| Responder counterfactual mass | 1e-14 | 2.5e-10 | 1.1e-5 |
| Q-type margin, current continuation (≤ 0, repo convention) | −0.027 | −0.041 | −0.0003 |
| Q-type advantage of check, BR continuation (> 0: profitable) | −0.027 | **+0.013** | **+0.004** |

- **Response.** The responder's rows are almost the same in the two runs, although their posteriors are opposite (K-only against Q-only).
- **The response does not follow the posterior.** The responder's exact best response to its own posterior, restricted to its subtree, raises exploitability to 0.20 (entropy) and 0.48 (Euclidean). A posterior-following response would be far worse; the equilibrium response at obs 53 is a deterrent, not a best response to beliefs.

**Targeted substitutions at obs 53.** Reduction of the original-game exploitability, 200k checkpoints.

| Substitution | dil-ent (E = 1.77e-3) | dil-euc (E = 2.81e-4) |
| --- | --- | --- |
| Upstream only: deviator rows at obs 52 (restores reference beliefs) | 2.5e-10 | −3.9e-5 |
| Downstream only: responder rows at obs 53 (beliefs unchanged) | **3.48e-4 (20%)** | **1.82e-4 (65%)** |
| Both | 3.48e-4 | 1.43e-4 |
| Whole continuation subtree | 3.48e-4 | 1.82e-4 |
| All rows at states the reference reaches with p < 1e-6 | 3.9e-4 (22%) | 1.82e-4 (65%) |
| All rows at states the reference reaches with p ≥ 1e-6 | 6.7e-4 | −2.8e-3 (incompatible mix) |
| Negative controls, same seat, most-reached ordinary states (obs 58 `r`, 60, 79): downstream / subtree | 0 / −1e-5, 0, 0 | −1e-5 / −3e-5, 0, 0 |

Early iterates (t ≤ 10,000, in the stage 4 trajectories) are on-path: replacing all off-path rows changes nothing. At the 20k checkpoints the largest states are on-path, for example obs 44 `krrc|J|r` with reference reach 2.3e-3: a deviation probability of 4e-2 against 5e-3, a 2-nat log-reach error and posterior TV 0.19. That is ordinary convergence error, not rare-action leakage.

## Mechanisms (stage 4)

`training/mmd_mechanisms.py` records trajectories to 200,000 iterations (`results/mmd-offpath/mechanisms.jsonl.gz`). Column labels:
- **off-path replaced:** E after substituting all rows at states the reference reaches with p < 1e-6;
- **on-path replaced:** E after substituting the rest;
- **Q advantage:** the deviator Q type's BR-continuation advantage of entering obs 53.

| Run (200k) | E | Off-path replaced | On-path replaced | Mass at obs 53 | Q advantage |
| --- | --- | --- | --- | --- | --- |
| dil-ent copy α = .01, η = 3 | 1.77e-3 | 1.38e-3 | 1.10e-3 | 3e-10 | +0.013 |
| dil-euc copy α = .1, η = .3 | 2.81e-4 | **9.9e-5** | 3.1e-3 | 1e-5 | +0.004 |
| local-cf copy α = .01, η = 3 | 5.95e-3 | 5.90e-3 | 1.96e-3 | 1e-17 | +0.028 |
| local-cond copy α = .1, η = .03 (conditional units) | 5.67e-4 | 5.64e-4 | **1.0e-6** | 2e-49 | −0.087 |
| dil-ent, cf-weighted dilated weights, copy α = .1, η = .3 (sequence form, conditional units) | 3.79e-4 | 3.79e-4 | **1.0e-6** | 2e-118 | −0.069 |
| CFR+ current iterate, 20k (scale-free regret matching) | 1.47e-3 | 1.47e-3 | **1.0e-6** | 0 | −0.004 |
| dil-ent, fixed uniform magnet, α = 1e-3 | 1.14e-2 | 1.28e-2 | 7.2e-3 | 2e-3 | −0.006 |
| dil-ent, magnet = reference, α = .01 | **1.8e-6 by t = 1,237** | – | – | 8e-15 | −0.027 |

**Trajectory of the unnormalized runs.**
- **Early on, exploitability is on-path:** the off-path replacement does not help up to about 10,000 iterations.
- **Later, the deviator stops entering:** the responder's counterfactual mass at obs 53 falls from 1e-2 to 1e-5 (Euclidean) or 1e-10 (entropy).
- **The responder's rows then freeze:** response TV stays at 0.15–0.21 from about 15k iterations onward.
- **The Q type hovers at the deterrence boundary:** after the first 1,000 iterations its advantage alternates in sign, between about −0.13 and +0.05.
- **The off-path share then grows:** for Euclidean it rises to 65% while on-path convergence continues.

**Normalized runs.** Local-cond and cf-weighted dilated MMD both drive the deviation to 1e-49 and 1e-118 with margins of −0.07 to −0.09; their whole residual is on-path.

**H1, Bayesian amplification: not supported (refuted at obs 53).**
- **The posterior does not predict the failure.** Posterior TV is 0.002 in one failing run and 0.998 in the other, with the same response and the same lost deterrence.
- **Restoring beliefs does nothing:** upstream substitution changes nothing.
- **Fixing the response suffices:** downstream substitution with beliefs unchanged removes the off-path component.
- **Leakage runs the other way:**
  - the entropy iterate under-weights the reference's rare actions, at 1e-49 to 1e-117 against 1e-12 to 1e-18;
  - the Euclidean iterate leaks only on the type that sits at its own indifference point.

**H2, counterfactual reach starvation: supported for the off-path component (causal).**
- **Size of the signal.** The responder's learning signal is weighted by the deviator's current reach, 1e-5 to 1e-17.
- **Its rows stay stale whatever the posterior,** and deterrence of the thin-margin type is lost.
- **Normalized variants fix it.** Two variants step in conditional units: the local conditional step, and the sequence-form method with counterfactual-mass dilated weights. Both remove the off-path component completely.
- **CFR+ does not show it.** Its regret matching is scale-free per information set, and its current iterate has no off-path component.
- **But normalization does not speed up overall convergence.** At 200k: 3.8e-4 and 5.7e-4 against 2.8e-4 (Euclidean) and 1.8e-3 (entropy). One cf-weighted setting (α = .01, η = 3) diverged, at 1.86.

**H3, intrinsic optimization: supported for the dominant on-path component.**
- **Fixed magnet.** The fixed-magnet objective is biased everywhere: 50% of the bias needs 8–12 states, about 85% of it on-path.
- **Moving magnet.** With magnet copying, the inner regularized problems are solved (gap 1e-8 to 1e-11), so the slowness is the outer proximal-point trajectory.
- **Control with an unbiased magnet.** With the magnet fixed at the reference equilibrium (no bias), entropy MMD converges from uniform to the reference's 1.8e-6 within 1,237 iterations. The dynamics are fast once the magnet is right.
- **Stepsize and epoch sensitivity.** η > α/L² cycles, as do too-frequent magnet copies (see the grid).

## Matched-cost perturbations (stage 5)

The perturbations are the #66 Leduc configurations: uniform ε = 1e-4, and quantal τ = 0.1 with ε = 2.324e-4. q is fixed, computed from the frozen teacher's exact conditional values (`first-micro`). The recomputed intrinsic cost on that teacher is 0.161 mBB for both. The exact perturbed references are PDCFR+ in the perturbed game, 100k iterations:

| Reference | Perturbed exploitability | Original exploitability |
| --- | --- | --- |
| Uniform | 1.3e-7 | 5.8e-5 |
| Quantal | 5.7e-7 | 3.0e-5 |

MMD runs 200,000 iterations from two starts: uniform and seeded random (`random1`). The table gives last-iterate original-game exploitability (uniform start / random start), perturbed exploitability (uniform start) and obs 53 diagnostics against the game's own exact reference (`perturbed.jsonl.gz`, `perturbed-analysis.jsonl.gz`).

| Method | Game | Original E | Perturbed E | Obs 53 share (down subst.) | Posterior TV | Q / K advantage (BR cont.) |
| --- | --- | --- | --- | --- | --- | --- |
| dil-ent copy | A original | 1.77e-3 / 2.12e-3 | – | 20% / 0% | 1.00 | +0.013 / −0.046 |
| dil-ent copy | B uniform | 4.10e-3 / 1.61e-3 | 4.05e-3 | 0% | 0.00 | −0.012 / +0.001 |
| dil-ent copy | C quantal | 2.69e-3 / 7.35e-3 | 2.66e-3 | 0% | 0.00 | −0.029 / −0.011 |
| dil-euc copy | A original | 2.81e-4 / 2.67e-4 | – | 65% | 0.00 | +0.004 / −0.048 |
| dil-euc copy | B uniform | 3.64e-4 / 3.60e-4 | 3.14e-4 | 60% | 0.69 | +0.005 / −0.056 |
| dil-euc copy | C quantal | 3.39e-4 / 3.45e-4 | 3.17e-4 | 65% | 0.62 | +0.005 / −0.064 |
| local-cond copy | A original | 5.67e-4 / 5.02e-4 | – | 0% | 0.17 | −0.087 / −0.087 |
| local-cond copy | B uniform | 4.02e-2 / 8.75e-2 | 4.02e-2 | ≤ 0 | 0.00 | −0.003 / −0.43 |
| local-cond copy | C quantal | 2.73e-2 / 3.83e-2 | 2.73e-2 | ≤ 0 | 0.00 | +0.032 / −0.42 |

**Additional observations.**
- **Regularized gaps:** at the end of each copy epoch they are 1e-9 to 1e-11 for the dilated runs.
- **Original-game exploitability against the exact perturbed reference** (descriptive only, not a gap): dil-euc +3.1e-4 (both B and C); dil-ent +1.6e-3 to +7.3e-3.
- **Where the residual sits:** in the perturbed games the dil-ent and local-cond residuals sit entirely on-path. Replacing on-path rows with the perturbed reference's rows gives exactly the reference's own 3.0e-5 to 5.8e-5.

**Result.**
- **No improvement.** Neither perturbation improves MMD in either game, so the #66 remedy does not transfer to MMD.
- **Why entropy MMD loses its off-path component.** The tremble raises the responder's counterfactual mass at obs 53 from 3e-10 to about 1e-6, which feeds the starved signal (H2).
- **Why Euclidean MMD keeps it.** Its own iterate puts 4e-3 on Q's deviation, far above ε, so the perturbation changes neither the signal nor the outcome. The quantal and uniform posteriors are similarly far from the perturbed reference's (TV 0.62 against 0.69).
- **Local-cond becomes unstable** in the perturbed games, at 3e-2 to 9e-2. This is not investigated further.

## Established, causal, unresolved

**Established.** These are exact measurements, reproducible from the commands below.
- Native dilated MMD (entropy and Euclidean), its local variants, perturbed-game MMD and the regularized gap pass the validation table and the controls.
- **On Leduc:**
  - fixed-magnet MMD converges to the regularized saddle point, which is exploitable by 0.015–0.80, and the bias is spread over many, mostly on-path states;
  - moving-magnet MMD stays at 2.7e-3 to 0.1 after 20k iterations and 2.8e-4 to 6e-3 after 200k, against PDCFR+ at 1e-7 and the CFR+ current iterate at 1.5e-3;
  - the published-style behavioural schedule gives 1.3e-2 at 20k.
- **The off-path state.** In the most converged unnormalized iterates, a single off-path state, obs 53 `krrc|K|k` (reference reach 1.3e-14), carries 20–65% of the exploitability. There the deviator's Q type has lost its 0.027 deterrence margin, and its deviation is strictly profitable with the BR continuation.

**Causal evidence.**
- **Substitution.** Replacing only the responder's rows at obs 53, with beliefs unchanged, removes the off-path component. Replacing only the upstream deviation rows, which restores the reference's beliefs, removes nothing. Matched on-path controls remove nothing.
- **Normalization.** Making the step size independent of counterfactual reach removes the off-path component. This holds within sequence form (cf-mass dilated weights) and in behavioural form (local-cond). It is also absent from CFR+'s scale-free current iterate.
- **Unbiased magnet.** With a correct magnet, the same entropy dynamics converge within about 1,000 iterations, so the remaining slowness lies in the magnet trajectory and the objective, not in the step.

**Unresolved.**
- **Why the outer loop is slow.** The theoretical rate (an error-bound or Hoffman constant of Leduc's sequence-form game under the dilated metric) is not computed.
- **Tuning.** It is not shown whether a better magnet schedule closes the on-path gap, for example an adaptive K, K growing, or α decreasing across epochs.
- **Normalized variants.** It is open why they do not accelerate overall convergence, and why the α = .01 cf-weighted setting diverged.
- **Local-cond under perturbation.** Its instability in the perturbed games is not analysed.
- **The paper's variants.** The "weighted MMD" of App. H.3 was not run. The cited submission's exact variants and units could not be checked.
- **Greedy coverage.** Reference substitution can stall below 50% because equilibria are not unique. The additive decompositions are exact but disagree on location (σ-reach on-path, BR-reach off-path); they answer different questions.

**Explicit negative results.**
1. **H1 is not the mechanism of MMD's Leduc failure.**
2. **The #66 matched-cost perturbations do not help MMD**, in either the original or the perturbed game.
3. **Conditional-unit normalization removes the off-path deficiency but does not speed up overall convergence.**
4. **Annealing only α (with η fixed) diverges.**
5. **Copying the magnet too often cycles.**
6. **Euclidean MMD is unstable at step sizes that suit entropy MMD.**

## Recommendation for LD6 (stage 6)

**Not warranted as a test of H1.** Leduc refutes H1 for MMD:
- the tabular responder does not compute its response from the posterior;
- MMD's entropy iterates under-weight rare actions rather than leaking.

LD6 would only re-test a mechanism that does not operate.

**Optional cheap H2 check.** Its value: LD6's neural pathology sits at obs 2, after a dominated opening claim of 1 followed by an accept, with deviation probabilities of 1e-11 to 1e-13. That state would starve MMD's responder in the same way, and a replication would show whether MMD's off-path component lands at the same state as the neural failure. Compute is modest:
- one dilated MMD iteration is one materialized sequence-gradient pass, about 3–5 ms on LD6;
- 20,000 iterations take about 2 minutes per run.

The plan, all at `nice -n 15` and single-threaded, after phase E frees the cores:
1. **Extend `tabular_offpath.Analysis`.** Use `CppBenchmark('ld6', 'results/cpp-procedural/charts/ld6.npz')` for reach and the product posterior factors, with the type-prefix map as in `nnue_mechanism.py`. Use the LD6 LP/PDCFR+ reference `results/ld6-four-quadrant/q1-pdcfr+/1e-6.npz`.
2. **Main runs.** Run `mmd_experiments.py long --iterations 20000` on LD6 with:
   - dil-ent copy (α = .01, η = 3), dil-euc copy (α = .1, η = .3);
   - local-cond copy;
   - the cf-weighted dilated variant;
   - plus PDCFR+.
3. **Measurements.** Run `mmd_mechanisms.py` with `--suspect` at LD6 obs 2: the off-path/on-path split, the responder's counterfactual mass, posterior TV, the advantage of the opening claim of 1 under the BR continuation, and the upstream/downstream substitutions with matched controls.
4. **Perturbations, only if step 3 shows an off-path component.** Add the uniform (ε = 2.28e-4) and quantal (τ = 0.0692, ε = 1.6865e-3) runs.
5. **Expected outcome under H2 and H3.** Slow on-path convergence, plus a starvation component at obs 2 that cf weighting removes, and no posterior dependence. A posterior-dependent failure there would be new evidence for H1.

## Reproduction

```bash
cd cpp && cmake --preset gcc-release -DNEGAMIX_BUILD_PYTHON=ON && cmake --build --preset gcc-release -j1 && ctest --preset gcc-release && cd ..
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
(cd training && python -m unittest test_mmd test_cpp_backend)
python training/mmd_experiments.py controls
python training/mmd_experiments.py controls --init-seed 1
python training/mmd_experiments.py controls --init-seed 1 --alpha .5 --eta .5
python training/mmd_experiments.py leduc
python training/mmd_experiments.py long --iterations 200000 --configs \
  'dil-ent copy a.01 e3:{"eta":3,"alpha":0.01,"magnet":"copy","magnet_every":167}' \
  'dil-euc copy a.1 e.3:{"mirror":"euclidean","eta":0.3,"alpha":0.1,"magnet":"copy","magnet_every":167}' \
  'local-cond copy a.1 e.03:{"feedback":"local-cond","eta":0.03,"alpha":0.1,"magnet":"copy","magnet_every":1667}' \
  'pub H3 local-cond:{"feedback":"local-cond","eta":1,"alpha":5,"eta_power":0.5,"alpha_power":0.5}' \
  'local-cf copy a.01 e3:{"feedback":"local-cf","eta":3,"alpha":0.01,"magnet":"copy","magnet_every":167}'
for f in leduc/dil-ent_copy_a0.01_e3 leduc-long/dil-ent_copy_a.01_e3 leduc-long/dil-euc_copy_a.1_e.3 \
         leduc-long/pub_H3_local-cond leduc/dil-ent_fixed_a0.01_e3; do
  python training/tabular_offpath.py results/mmd-offpath/checkpoints/$f.npz \
    --output results/mmd-offpath/diagnostics/$(echo $f | tr / -).json
done
python training/mmd_mechanisms.py
python training/mmd_experiments.py perturbed --iterations 200000 --reference-iterations 100000 --configs \
  'dil-ent copy a.01 e3:{"eta":3,"alpha":0.01,"magnet":"copy","magnet_every":167}' \
  'dil-euc copy a.1 e.3:{"mirror":"euclidean","eta":0.3,"alpha":0.1,"magnet":"copy","magnet_every":167}' \
  'local-cond copy a.1 e.03:{"feedback":"local-cond","eta":0.03,"alpha":0.1,"magnet":"copy","magnet_every":1667}'
python training/mmd_mechanisms.py --perturbed-analysis
```

## Files

- `cpp/include/negamix/mmd.hpp`: MMD, perturbed best response, perturbed CFR, regularized gap.
- `materialized.hpp`, `procedural.hpp`: `sequence_values`, `counterfactual_mass`, materialized `seat_values`.
- `cpp/python/module.cpp`: bindings.
- `cpp/tests/test_mmd.cpp`.
- `training/mmd.py`: wrapper, baselines, #66 references.
- `training/mmd_experiments.py`: stages 1, 2 and 5.
- `training/tabular_offpath.py`: stage 3.
- `training/mmd_mechanisms.py`: stages 4 and 5 analysis.
- `training/test_mmd.py`.
- `results/mmd-offpath/`: summaries (`*.jsonl.gz`), traces (`traces/`), policy checkpoints (`checkpoints/`, npz: early/best/final played, policy, log policy, magnet, average), diagnostics (`diagnostics/*.json`), `mechanisms.jsonl.gz`, `perturbed-analysis.jsonl.gz`.

Boost Software License 1.0.
