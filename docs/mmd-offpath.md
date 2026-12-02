# Magnetic mirror descent on Leduc: does its failure share the off-path mechanism?

This work adds native magnetic mirror descent (MMD) to the C++ backend (#73) and asks one question: is MMD's poor last-iterate exploitability on Leduc caused by the off-path Bayesian-amplification pathology found in neural learning (#64, #66, #71)? In that pathology:
- rare equilibrium actions leak probability;
- log-reach errors follow;
- the posterior shifts at an off-path public state;
- the continuation response becomes exploitable.

All quantities are exact: no sampling, float64. Exploitability is half-NashConv in native units. In Leduc, 1 unit is one big blind of 2 chips, so 1e-3 = 1 mBB/hand. Scope: stages 1–5 on the small-game controls and Leduc, plus an H2-only replication on LD6 (native units, win/loss = ±1).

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
5. **LD6 (H2-only replication).**
   - **H2 replicates only in its weak form.** Unnormalized dilated MMD carries a localized obs-2 response error during the transient: 27–43% of the exploitability at 381–5,340 iterations, with the deterrence of the two thin types lost. Conditional normalization removes it by 197–381 iterations.
   - **No persistent failure.** The deterrent is learned before the signal starves, so the 20k iterates have no obs-2 component. Dilated entropy MMD reaches 4.5e-11.
   - **No posterior dependence (H1 absent).**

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

## LD6 replication (stage 6, H2 only)

**Setup.**
- **Game and reference.** LD6 is exact, in native units. The reference is the Q1 PDCFR+ realization average at 1e-6 (9.9e-7).
- **Beliefs.** They come from the native product factors (`CppBenchmark`); public reach and the posterior factors agree with the dense tables to 5e-15 and 3e-17.
- **Settings.** The Leduc best settings are reused without a new grid, for 20,000 iterations from the uniform strategy:
  - dil-ent copy (α = .01, η = 3, K = 167);
  - dil-euc copy (α = .1, η = .3);
  - local-cond copy (α = .1, η = .03, K = 1,667);
  - dil-ent with counterfactual-mass dilated weights (α = .1, η = .3);
  - PDCFR+ as the reference algorithm.
- **Suspect state.** Obs 2 (`1a`): seat 0 opens with the dominated claim 1, and seat 1 accepts and claims. The deviating types are die 1 and die 2. Their reference advantage of claiming 1, under the best-response continuation, is −0.024; for the other four types it is −0.69 to −1.36.
- **Files.** `results/mmd-offpath/ld6/`: `mechanisms.jsonl.gz` (trajectories), `transient.json`, `diagnostics.json`, `finals.npz`.

**Final iterates (20k).**

| Method | E | Obs 2 downstream gain | Off-path rows replaced | On-path rows replaced | Responder cf mass at obs 2 | Thin types' advantage (BR cont.) |
| --- | --- | --- | --- | --- | --- | --- |
| dil-ent copy | **4.5e-11** | 0 | 4.1e-11 | 1.3e-6 (= reference) | 5.5e-15 | −0.013 |
| dil-euc copy | 1.15e-3 | 0 | 1.15e-3 | 1.2e-6 | 0 (exact zeros) | −0.004 |
| local-cond copy | 3.5e-4 | 0 | 3.6e-4 | 9.7e-7 | 2.9e-4 | −0.033 |
| cf-weighted dilated | 3.0e-4 | 0 | 3.0e-4 | 9.7e-7 | 3.0e-5 | −0.034 |
| PDCFR+ current / average | 8.3e-17 / 2.1e-14 | 0 | – | – | 0 / 5e-20 | −0.024 |

None of the final residuals involves obs 2. Their σ-reach decompositions sit on-path:
- dil-ent and dil-euc: obs 50 `2a` (41–52%) and the root;
- the normalized variants: the root, obs 73 `3` and obs 85 `4`.

**(a, c) Transient concentration and substitutions at obs 2.** E and the obs-2 downstream-only reduction (share):

| t | dil-ent copy | dil-euc copy | local-cond | cf-weighted |
| --- | --- | --- | --- | --- |
| 197 | 6.9e-2, 2.2e-2 (32%) | 1.5e-1, 2.3e-2 (15%) | 1.2e-1, **0** | 1.9e-1, 1.0e-2 (5%) |
| 381 | 3.6e-2, 1.2e-2 (33%) | 1.1e-1, 3.0e-2 (27%) | 5.4e-2, **0** | 9.8e-2, **0** |
| 737 | 2.5e-2, 9.1e-3 (36%) | 5.3e-2, 2.2e-2 (42%) | 2.8e-2, 0 | 4.8e-2, 0 |
| 2,759 | 1.5e-2, 1.0e-3 (7%) | 2.5e-2, 7.2e-3 (29%) | 9.1e-3, 0 | 3.2e-2, 0 |
| 5,340 | 2.1e-3, 0 | 1.8e-2, 7.9e-3 (43%) | 1.2e-2, 0 | 6.2e-3, 0 |
| 10,335 | 3.2e-6, 0 | 7.4e-3, 1.3e-3 (18%) | 2.0e-3, 0 | 8.3e-3, 0 |
| 20,000 | 4.5e-11, 0 | 1.2e-3, 0 | 3.5e-4, 0 | 3.0e-4, 0 |

At t = 737 (from `transient.json`):

| Substitution | dil-ent | dil-euc |
| --- | --- | --- |
| Downstream only | 9.1e-3 | 2.2e-2 |
| Upstream only (seat 0's opening rows) | 1.5e-3 | 1.4e-3 |
| Both | 1.06e-2 | 2.35e-2 |
| Subtree | 9.7e-3 | 2.35e-2 |
| Matched seat-1 on-path controls (obs 73, 74, 85) | −1.3e-2, 0, −6.4e-3 | −1.7e-2, 0, −1.0e-2 |

In LD6 the upstream rows are the on-path opening claims. Their substitution therefore also measures on-path error, which is the whole residual of the normalized runs (local-cond at 381: upstream 3.7e-2 of 5.4e-2).

**(b) Responder counterfactual mass at obs 2.** Maximum over types:

| t | dil-ent | dil-euc | local-cond | cf-weighted |
| --- | --- | --- | --- | --- |
| 27 | 1.2e-2 | 2.5e-2 | 3.4e-2 | 3.3e-2 |
| 381 | 3.5e-3 | 6.6e-3 | 1.4e-2 | 2.1e-2 |
| 2,759 | 3.9e-3 | 5.5e-3 | 2.7e-3 | 5.0e-4 |
| 5,340 | 1.5e-3 | 2.7e-3 | 2.1e-3 | 2.4e-3 |
| 10,335 | 9.6e-8 | 5.7e-3 | 1.6e-3 | 6.0e-4 |
| 20,000 | 5.5e-15 | 0 | 2.9e-4 | 3.0e-5 |

- **While obs 2 carries error, the responder is not starved.** Its mass is 1e-3 to 1e-2, because the thin types still claim 1 with probability 0.06–0.10.
- **Starvation comes later.** The mass falls to 1e-7 to 1e-15 only after deterrence is learned. Unlike Leduc obs 53, the starved rows are then already correct.

**(d) Conditional normalization removes the localized obs-2 error.**
- **Normalized variants.** Local-cond and the cf-weighted sequence-form variant have zero obs-2 downstream gain from t = 197–381 on, with the thin types deterred by −0.10 to −0.30.
- **Unnormalized variants.** They carry the obs-2 error until about 5,000 (entropy) and about 20,000 (Euclidean) iterations.
- **Overall speed.** As on Leduc, normalization does not speed up overall convergence: dil-ent ends at 4.5e-11, against 3e-4 for both normalized variants.

**(e) Deterrence of the thin types (strict advantage of claiming 1, best-response continuation; reference −0.024).**

| Method | t = 53–737 | t = 2,759 | t = 5,340 | t = 10,335 | t = 20,000 |
| --- | --- | --- | --- | --- | --- |
| dil-ent | +0.05 to +0.12 | +0.006 | −0.009 | −0.013 | −0.013 |
| dil-euc | +0.08 to +0.19 | +0.043 | +0.047 | +0.008 | −0.004 |
| local-cond | negative from t = 197 (−0.10 to −0.21) | | | | −0.033 |
| cf-weighted | negative from t = 381 (−0.15 to −0.30) | | | | −0.034 |

**H1 on LD6: no posterior dependence.**
- **The posterior shift does not track the failure.** During the transient, the deviator's posterior TV at obs 2 is 0.11–0.30 for every method. The Euclidean run, with the smallest shift (0.11–0.18), has the largest obs-2 share. The normalized runs, with the largest shift (0.24–0.30), have none.
- **Large errors, no failure.** Log-reach errors of 8–318 nats occur in passing and failing runs alike. At 20k, the posterior TV is 0.20–0.50 with zero obs-2 gain.

**Verdict on LD6.**
- **H2 in its weak form replicates.** A reach-weighted step learns the obs-2 deterrent slowly, a localized response error results, and stepping in conditional units removes it.
- **H2 in its strong form does not.** There is no persistent failure from frozen rows once the signal vanishes.
- **H1 does not appear.**
- **Dilated entropy MMD succeeds on LD6.** It reaches 4.5e-11 at 20k, so MMD's Leduc failure is game-dependent.

## Common mechanism: deterrence fragility at rarely reached states

This statement is independent of the algorithm. Let s be a public state that equilibrium play rarely or never reaches, because a deviating seat d avoids the action that leads there. The equilibrium response of the other seat at s is then a **deterrent**: it must keep every type of d from gaining by entering s, with the best-response continuation included.

**Thin margins at the studied states.** For some types the deterrence margin is thin:

| State | Thin type(s) | Margin |
| --- | --- | --- |
| Neural Leduc, obs 50 (#64) | J, Q, K | −0.005 to −0.025 pot units |
| Leduc obs 53 `krrc|K|k` (this study) | Q | −0.027 |
| LD6 obs 2 `1a` (#71 and this study) | die 1, die 2 | −0.024 |

**The deterrent is not a best response to beliefs at s.** Replacing the responder's subtree rows by its exact best response to its own posterior makes the strategy grossly exploitable:

| Starting strategy | Exploitability after the replacement |
| --- | --- |
| LD6 PDCFR+ equilibrium (8e-17) | 0.111 |
| LD6 dil-ent final (4.5e-11) | 0.065 |
| LD6 dil-euc final (1.2e-3) | 0.112 |
| Leduc dil-ent 200k (1.8e-3) | 0.199 |
| Leduc dil-euc 200k (2.8e-4) | 0.475 |

The beliefs at s describe who is there under the current play. The deterrent must hold against who would come if it weakened.

**Failure condition.** A failure arises whenever some process moves the response at s by more than the thinnest margin. Since s is rarely reached, almost nothing in on-path play corrects such a move; the exploiting best response enters s, while self-play does not.

**Two algorithm-specific routes perturb the deterrent:**

| | H1: Bayesian amplification (neural, #64/#66/#71) | H2: counterfactual reach starvation (MMD, this study) |
| --- | --- | --- |
| Process | Policy-head leakage (1e-5) on actions whose target probability is 1e-10 to 1e-13, then 10–15 nat log-reach errors, then a posterior shift at s, then a response shift, because the network conditions its response on the belief input | The responder's step at s is weighted by the deviator's current counterfactual reach, so the deterrent is learned slowly and, once entry stops, not at all; beliefs play no role |
| Leduc evidence | Neural phase E: obs 50/53/87, posterior shift → response TV 0.05, margins lost (#64); quantal and uniform perturbations at matched cost remove it (#66) | Obs 53: the same failure with posterior TV 0.002 and 0.998. Downstream-only substitution removes it (65%); upstream (belief-restoring) substitution removes nothing; conditional normalization and scale-free CFR+ have no such component; the #66 perturbations do not help |
| LD6 evidence | Obs 2 carries more than 99% of own-strategy exploitability, with 11.6–14.8 nat log-reach errors, posterior TV 0.34–0.48 and response TV 0.07–0.16; matched-cost remedies remove it (#71) | Obs 2 carries 27–43% transiently in unnormalized MMD, removed early by conditional normalization; no posterior dependence; no persistent failure |
| Remedy that works | Make off-path beliefs strategically benign: perturbations, quantal best | Step in conditional units, or use scale-free regret matching |
| Remedy that does not transfer | Normalization (not tested for the network) | Matched-cost perturbations (stage 5) |

**The shared element is the fragility of thin deterrence at rarely reached states, not the route.** Each route is identified by its own causal test:
- **H1:** the failure follows the posterior, and restoring upstream beliefs fixes it;
- **H2:** the failure follows the responder's counterfactual reach, and fixing only the downstream rows, or normalizing the step, fixes it.

## Selective normalization (follow-up)

> **Erratum: magnet initialization for the random start.** Found during the Machiavellian audit (rhalbersma/negamix#84); the frozen head 5878fb3 and its results are unchanged.
>
> **The discrepancy.** `training/mmd_selective.py` sets the magnet to the current policy at the start of every magnet epoch, *including t = 0*. The native copy-magnet rule (`MagnetRule::copy` in `cpp/include/negamix/mmd.hpp`), used in stages 1–5, keeps the initial magnet until the first copy at t = K = 167. For the uniform start these coincide: the initial policy is uniform. For the seeded random start (`random1`) they do not: during the first epoch, the selective runner regularizes towards the random initial policy instead of the uniform magnet.
>
> **Affected numbers.** The random-start runs in this section are therefore not the same runs as stage 5's random-start runs.
> - **Experiment 1 unnormalized random1 baselines:** dil-euc 9.9e-5 here against 2.67e-4 in stage 5; dil-ent 1.38e-2 here against 2.12e-3.
> - **Experiment 2 "Robustness from the random start"** (`2r`) compares against the 9.9e-5 baseline of this runner.
> - Do not compare random-start numbers in this section with stage 5, or with any native-runner random-start result.
>
> **Not affected:**
> - every uniform-start result;
> - all stage 1–5 and LD6 results;
> - the comparisons *within* this section, since every random-start arm here uses the same runner and the same magnet convention.
>
> **No conclusion changes.** In particular, the β = 0.25 Euclidean improvement is established on the uniform start, and holds from this runner's random start against this runner's own baseline.

**Question.** Can counterfactual normalization be applied selectively, so that it repairs the reach-starved obs-53 deterrent without the disadvantages of global normalization (no overall speed-up, occasional instability)?

**How normalization is applied.** It acts only through the per-information-set weights w_I of the dilated mirror map, ψ_w(x) = Σ_I w_I x_p(I) d(π_I). The sequence-form utility gradient is never changed, and feasibility and the original game are untouched.
- **Weights.** w_I = m_I gives a local step in conditional units, where m_I is the counterfactual mass, normalized per seat to maximum 1. w_I = 1 is the unnormalized method.
- **Interpretation.** A constant weight c is equivalent to η → η/c and α → αc. Weights below 1 therefore also enlarge the local proximal step of the moving-magnet (proximal-point) outer loop at those information sets.

**Setup.**
- **Configurations.** The best existing copy-magnet configurations, unchanged: dil-ent (α = .01, η = 3, K = 167) and dil-euc (α = .1, η = .3, K = 167).
- **Runs.** 200,000 iterations with a 20,000 checkpoint, from the existing starts (uniform, and seeded random `random1`).
- **Reference.** The PDCFR+ Leduc average (2.6e-8). Obs 53 has public reach 3.2e-16 under it.
- **Measurements, every run.** Current and average exploitability; regularized gap; obs-53 downstream substitution; the deviator types' advantage with BR continuation; obs-53 counterfactual mass and effective signal η·m/w; the on-path/off-path split; time and work; stability over the last 10% of magnet epochs (log10 std, max/min, final/best).
- **Code and data.** `training/mmd_selective.py`; summaries and traces in `results/mmd-offpath/selective/`.

**Tests**, in `training/test_mmd.py` (now 20 tests, all pass):
- the weighted dilated MMD step against brute-force minimization from definitions (entropy and Euclidean, random weights);
- an equilibrium with the magnet at it stays a fixed point for arbitrary weights, so the weights change the metric and not the objective;
- feasibility and flow constraints after weighted steps, and the weighted regularized gap (dual agrees, ≥ 0);
- the selection indicators on a hand-checked Kuhn toy.

### Experiment 1: oracle localization

This is a game-specific diagnostic, not a proposal. The weights are adaptive (recomputed at each magnet epoch). The table gives 200k exploitability, with 20k in parentheses.

| Run | Unnormalized | Global | Obs 53 rows only | Obs 53 subtree |
| --- | --- | --- | --- | --- |
| dil-ent, uniform | 1.77e-3 (1.37e-2); obs 53 20%, Q +0.013 | **1.86 (diverges)** | 8.1e-3 (1.21e-2); repaired, Q −0.015; tail max/min 7.4, final/best 2.7 | 9.4e-3 (1.38e-2); repaired, −0.034; final/best 4.0 |
| dil-ent, random1 | 1.38e-2 (4.1e-2); obs 53 0% | 0.88 | 1.34e-2 | 1.28e-2 |
| dil-euc, uniform | 2.81e-4 (3.24e-3); obs 53 65%, Q +0.004 | **0.15** | **1.81e-4** (3.28e-3); repaired, Q −0.017; tail 1.5 | **1.56e-4** (3.47e-3); repaired, −0.006 |
| dil-euc, random1 | 9.9e-5 (9.3e-3); obs 53 1% | 0.30 | 1.19e-4 (6.4e-3) | 1.19e-4 (4.6e-3) |

**Signal and deterrence at obs 53.**
- Unnormalized, the effective signal there is 8e-10 (entropy) and 3e-6 (Euclidean).
- Under oracle normalization the deviation stops entirely: mass 1e-88 to 0.
- Once the deterrent is learned, starvation is harmless.

**Cost.** Wall time is 6–10 s per 200k run; computing the weights costs well under 1 s.

**Outcome.**
- **Euclidean:** (i). The localized repair of obs 53 works: about −36% to −44% at 200k, unchanged at 20k, and +20% on the start where obs 53 was not binding.
- **Entropy:** obs 53 is repaired, but overall exploitability and tail stability get worse, a mild (iii).
- **Global β = 1:** (iii), in both mirrors.

### Experiment 2: partial normalization w_I = (m_I + δ)^β

Settings: δ ∈ {1e-12, 1e-6, 1e-3}; β ∈ {0.25, 0.5, 0.75, 1}, where β = 0 is unnormalized. Mass sources:
- **fixed-ref:** masses of the PDCFR+ reference, a fixed mirror map;
- **fixed-early:** the run's own iterate at t = 1,000, frozen;
- **adaptive:** recomputed every epoch.

200k exploitability, uniform start, δ = 1e-12 / 1e-6 / 1e-3:

| dil-euc | fixed-ref | fixed-early | adaptive |
| --- | --- | --- | --- |
| β = 0.25 | 1.8e-2 / **7.3e-6 / 7.2e-6** | **7.7e-6 / 7.8e-6 / 7.1e-6** | **6.1e-6 / 1.2e-5 / 9.8e-6** |
| β = 0.5 | 2.1e-1 / 5.0e-2 / 1.7e-3 | 1.0e-2 / 1.1e-2 / 9.3e-3 | 5.6e-3 / 5.6e-3 / 1.2e-3 |
| β = 0.75 | 3.5e-1 / 1.6e-1 / 3.3e-2 | 8.0e-2 / 9.1e-2 / 5.7e-2 | 1.0e-1 / 3.1e-2 / 3.3e-2 |
| β = 1 | 1.4e-1 / 1.3e-1 / 1.9e-1 | 2.0e-1 / 1.4e-1 / 1.0e-1 | 2.9e-1 / 2.0e-1 / 1.2e-1 |
| dil-ent, all β ≥ 0.25 | 5.6e-2 to 8.3e-1 | 6.5e-2 to 7.8e-1 | 4.7e-2 to 1.45 |

**Euclidean, β = 0.25.** Every source works except fixed-ref with δ = 1e-12, which weights the reference's off-path rows at about 1e-3:
- exploitability **6e-6 to 1.2e-5 at 200k**, against 2.8e-4 unnormalized (25–45× better);
- 0.9e-3 to 1.9e-3 at 20k, against 3.2e-3;
- stable: final/best 1.0, tail max/min 1.6–2.6, gap ≤ 1e-12;
- obs 53 repaired, with the Q advantage at −0.001 to −0.002: deterred, but thinly.

**Robustness from the random start** (`2r`, δ = 1e-6): 5.2e-6 to 1.2e-5 at 200k against 9.9e-5 unnormalized, and 5e-4 to 1.4e-3 at 20k against 9.3e-3.

**Step-size control.** The unweighted Euclidean method with η × 2 and η × 4 (same α and K) is unchanged at 2.8e-4. The gain therefore does not come from a uniformly larger step. Its plausible source is the per-information-set rescaling of the outer proximal step, α → αw_I with β = 0.25, which gives w between 0.03 and 0.74 (10–90% quantiles) and minimum 0.03. This attribution is not proven.

**Outcome.**
- **Euclidean β = 0.25:** (ii), improves both, for one configuration of one mirror map.
- **Euclidean β ≥ 0.5, and every entropy setting:** (iii).
- **Entropy.** The η = 3, α = .01 entropy configuration does not tolerate the enlarged steps.

### Fixed versus adaptive weights: what the theory says

**Fixed weights** (fixed-ref; fixed-early after t = 1,000):
- **The map.** ψ_w is a fixed dilated distance-generating function (perspective construction, strictly convex; Legendre for entropy). The dilated KL weights fix the Bregman geometry, so MMD with ψ_w is MMD with a different but fixed mirror map.
- **Fixed magnet.** The MMD and QRE convergence argument (linear convergence to the ψ_w-regularized saddle point under a step condition of the form η ≤ α μ/L²) applies once ψ_w is μ-strongly convex in a norm in which the payoff operator is L-Lipschitz.
- **Constants not derived here.** For dilated entropy, strong convexity moduli are known for specific recursive weight schedules. For arbitrary weights the modulus degrades with the small weights, but μ(w) and L(w) were not computed. "The existing arguments apply with modified constants" is therefore a structural statement, not a derived bound.
- **Copy magnet.** It is an inexact Bregman proximal-point method in that fixed geometry.

**Adaptive weights:**
- **What breaks.** The mirror map is time-varying, so the potential B_{w_t}(x*, x_t) used by these proofs need not decrease across weight changes. No guarantee transfers automatically.
- **What would be needed.** A variable-metric condition, for example bounded weights with summable relative changes Σ_t max_I |log w_{t+1,I} − log w_{t,I}| < ∞, as in variable-metric proximal-point or quasi-Fejér analyses, with the inner errors also summable.
- **Not verified.** The adaptive masses here change by orders of magnitude at off-path rows, so the condition is not verified.

The **weighted objective** also differs. With a fixed magnet the iteration targets the w-weighted regularized saddle point, not the unweighted one. With the moving magnet the intended limit is still a Nash equilibrium of the original game.

### Experiment 3: game-independent selection

The indicators use only quantities available during optimization: no observation numbers and no reference. Rules are fixed in advance and recomputed at every epoch; selected rows get w_I = max(m_I, 1e-12), others w_I = 1.
- **low-reach:** select if m_I < 1e-4.
- **starved:** select if m_I < 1e-2 · m^BR_I, where m^BR_I is the counterfactual mass when the opponent plays its best response to the current strategy (how much the exploiter would visit I).
- **Diagnostics only:**
  - potential unilateral reach, the opponent's reach replaced by 1;
  - the BR weight x_own(I)·m^BR_I, i.e. the sensitivity of the opponent's best-response value to I's rows, up to the local value spread.

**Static check on the 200k checkpoints** (`indicator-ranks.json`):
- the starvation ratio ranks obs 53's rows 1–4 of 144 seat-1 rows;
- the starved rule selects only 4 states, including obs 53;
- low-reach selects 19–20 states, including 53;
- the BR weight ranks obs 53 at 18–29.

**Dynamic runs.**

| Run, 200k | Exploitability | Obs 53 | Stability |
| --- | --- | --- | --- |
| dil-euc starved | 3.1e-3 (20k 1.1e-2) | repaired, Q −0.027 | tail max/min 20.6; obs 53 selected in only 1.4% of epochs, about 8 rows per epoch |
| dil-euc low-reach | 2.9e-2 | repaired | obs 53 selected in 42% of epochs, about 33 rows per epoch |
| dil-ent, both rules | 1.0–1.4 (diverges) | – | – |

**Outcome:** (iii). Selecting with full normalization (β = 1) on the selected rows destabilizes the run, much as global β = 1 does. The starved indicator flags obs 53 on fixed iterates, but once the selection perturbs the trajectory, obs 53 is rarely selected.

**LD6 check (indicators only).** Full LD6 runs were not repeated, because the rules fail on Leduc. Indicator ranks of obs 2's rows among 948 seat-1 rows (`ld6-indicator-ranks.json`):

| Iterate | Starvation ratio | Low mass | BR weight | Rule selections |
| --- | --- | --- | --- | --- |
| Transients at t = 737 (obs 2 exploitable) | about 390–445 | about 915 | **5–11** | neither rule selects obs 2 |
| 20k finals | – | – | – | starved selects nothing; low-reach selects obs 2 in 4 of 5 runs, where it is already deterred |

Consistent with the LD6 finding that obs 2 is not starved while it matters, reach-based selection does not identify it. The BR-sensitivity indicator does.

### Conclusions

1. **Selective (oracle) normalization at obs 53 repairs the deterrent:** outcome (i). For Euclidean MMD that is −36% to −44% at 200k where obs 53 binds; for entropy MMD overall convergence is worse.
2. **Partial normalization with β = 0.25 improves both for dilated Euclidean MMD:** outcome (ii), 8–45× at 200k, from both starts, with fixed or adaptive masses, stable. Two caveats:
   - it holds for one mirror map and configuration, and every entropy variant is (iii);
   - its mechanism (per-information-set proximal-step rescaling) is plausible, but only the step-size control has been run.
3. **Global and full-strength selective normalization are (iii).** Game-independent reach-based selection triggers at obs 53 on fixed iterates, but not robustly during optimization, and not at LD6 obs 2. Best-response sensitivity is the indicator that flags LD6 obs 2.
4. **Guarantees.** The fixed-weight variants are fixed mirror maps, so existing arguments apply with constants not derived here. The adaptive variants have no transferred guarantee.

## MMD investigation: closed (negative control)

The MMD investigation is closed. MMD is retained as a **documented negative control** for the off-path Bayesian-amplification hypothesis.

**Established.**
- **Implementation.** Native, validated sequence-form MMD (dilated entropy and Euclidean) and its local variants, perturbed-game MMD, the regularized gap, and tabular off-path diagnostics for Leduc and LD6.
- **Leduc failure.** MMD's Leduc last-iterate failure reproduces: 1e-2 at 20k, 2.8e-4 at best after 200k, against 1e-7 for PDCFR+. It is mostly slow on-path convergence of the magnet trajectory (H3), plus an off-path deterrence failure at obs 53 caused by counterfactual reach starvation (H2), with causal substitution and normalization evidence.
- **H1 refuted for MMD,** on Leduc and on LD6.
- **The #66 perturbations do not help MMD.**
- **LD6:** dilated entropy MMD converges (4.5e-11). The obs-2 deterrent is learned late without normalization (weak H2) and early with it.
- **Common mechanism.** Neural H1 and MMD H2 are distinct routes to one algorithm-independent fragility: thin deterrence at rarely reached states.

**Follow-up (selective normalization, above).** Oracle-selective normalization repairs obs 53, outcome (i). Partial weights (β = 0.25) improve dilated Euclidean MMD overall, outcome (ii). Global and full-strength game-independent selection destabilize, outcome (iii).

**Open (not pursued).**
- A theoretical rate for MMD's outer magnet loop on Leduc. Why Leduc is slow while LD6 converges fast.
- Whether an adaptive magnet schedule closes Leduc's on-path gap.
- Why normalized variants do not accelerate overall, and why one cf-weighted Leduc setting diverged.
- The instability of local-cond in perturbed games.
- The paper's "weighted MMD" variant, and the cited submission's exact variants and units.
- Whether H2-style normalization would also help neural learners, and whether perturbations would help H2 when an algorithm's own leakage is below ε.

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
python training/mmd_mechanisms.py --game ld6 --iterations 20000          # LD6 H2 replication (results/mmd-offpath/ld6)
python training/mmd_mechanisms.py --game ld6 --transient 381 737 2759     # obs-2 substitutions at transient iterates
python training/mmd_selective.py ranks 1                                 # selective normalization (Leduc), exp. 1
python training/mmd_selective.py 2 --short 200000                         # exp. 2 (200k, 20k checkpoint recorded)
python training/mmd_selective.py 2r control 3                             # robustness, step-size control, exp. 3
python training/mmd_selective.py ld6-ranks                                # indicator check on LD6 obs 2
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
