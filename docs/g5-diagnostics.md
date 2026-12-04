# G5 follow-up diagnostics — exact continuation equilibrium and separated learning values

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This is the bounded follow-up to G5 (#133) authorized on 2026-12-04, stacked on #133, which is kept
unchanged. It consists of two diagnostic arms on the G5 balanced-shallow control:

* same seed (ρ rng 1, DL rng 7);
* same horizons (KP13 T = 300, LP3 T = 200);
* same trunk optimizer (#88), initialization and averaging;
* K = 8 for the CFR-D control.

No hyperparameters are tuned. G6–G10 are not started. Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`.

**Labels.**
* T theorem;
* E exact measurement (one seed);
* S empirical log-log slope, not a proved rate;
* H hypothesis.

## 1. The certificate with separate learning and certification values (Theorem G5-D, T)

The derivation was written before any Arm 2 run.

**Setting.** Seat p, round t. The rival's complete profile σ^t_{−p} is:
* y_t for seat 0;
* the updated x^f_t for seat 1 (alternation).

For a boundary infoset J of seat p:
* B^t_J is the counterfactual best-response value below J against σ^t_{−p};
* ℓ^t_J is any learning value, used in the trunk update in place of B^t_J.

The trunk update is #88 on the counterfactual regrets g^t computed with leaves ℓ^t. Its signed weighted ledger is
L_I = Σ_t w_t g^t_I. The learning root value r^t_p is seat p's value with its trunk on-policy and leaves ℓ^t.

**Theorem G5-D.** For any sequence of learning values ℓ^t (they may depend on the round and on the current profile),

  W · NC(x̄^f, ȳ) ≤ Σ_p Σ_{I ∈ trunk_p} [max L_I]⁺ + Σ_t w_t Γ_t + D_cum,

where:
* Γ_t = r^t_0 + r^t_1;
* D_cum = Σ_p max_{π_T} Σ_{J ∈ ∂_p} π_T(J) Σ_t w_t (B^t_J − ℓ^t_J);
* D_cum ≤ Σ_t w_t D_t, with D_t = Σ_p max_{π_T} Σ_J π_T(J) [B^t_J − ℓ^t_J]⁺, which is G1's per-round domination
  deficit.

**Proof.**
1. Fix a pure plan π of seat p, and let π_T be its trunk part.
2. Replacing π below the cut by a best response can only increase the payoff:
   u_p(π, σ^t_{−p}) ≤ Ũ^t(π_T) + Σ_J π_T(J)(B^t_J − ℓ^t_J), where Ũ^t is the trunk value with leaves ℓ^t.
3. The counterfactual regret decomposition on the trunk is linear in π_T and has reach in {0, 1}. It gives
   Σ_t w_t [Ũ^t(π_T) − r^t_p] = Σ_I π_T(I) L_I(π(I)) ≤ Σ_I [max L_I]⁺.
4. The payoff is linear in the rival realization, so W · BR_p(average rival) = max_π Σ_t w_t u_p(π, σ^t_{−p}).
5. Take the maximum over π and sum over p. The sum of the two seats' best-response values is NC, because the game
   is zero-sum.
6. The per-round bound follows because a sum of maxima dominates the maximum of a sum, and because [·]⁺ ≥ ·. ∎

**Specializations.**
* *Best-response leaves (G1, G5 control).* With ℓ = B, D = 0 and Γ^B_t is the G1 Γ.
* *On-policy leaves (Arm 2).* ℓ^t_J is seat p's on-policy continuation value at J against σ^t_{−p}. Then:
  * r^t_0 = u_0(x_t, y_t) and r^t_1 = u_1(x^f_t, y_t);
  * **Γ^on_t is exactly the alternation term** u_0(x_t, y_t) − u_0(x^f_t, y_t);
  * B − ℓ ≥ 0 at every J. D_t is the max-plan local exploitability of the continuation (the e⁺ of G1-C).

**No double counting.**
* Γ and the ledger both use ℓ.
* The discrepancy B − ℓ enters exactly once, through D.

**Consequence (T).** On a fixed trajectory, Γ^B_t − Γ^on_t = Σ_p Σ_J x^t_T(J)(B^t_J − ℓ^t_J). This is the
discrepancy at the played trunk plan, which is at most D_t. Per round, (Γ^on + D) therefore never beats Γ^B. A
better on-policy certificate can only come from a smaller trunk ledger, i.e. from different learning dynamics.

## 2. Arm 1 decomposition (definitions)

The continuation is solved against the trunk behaviours (x_t, y_t) of the round, before the update. Define:

| term | definition |
|---|---|
| r^t_1,pre | seat 1's update value against the pre-update x_t |
| E^t_eq | r^t_0 + r^t_1,pre: the continuation's subgame NashConv at the round's entry ranges. Zero for an exact equilibrium, up to LP tolerance |
| A^t | r^t_1 − r^t_1,pre: the alternation term |
| Γ_t | E^t_eq + A^t, exactly |
| C_avg | continuation NashConv of the deployed average (both seats best-respond below the cut against the average profile, with average trunks on-policy). Combined moving-range and averaging effect on what is certified |
| M̄ | Σ_t w_t · (NashConv of the round-t continuation at the final average entry ranges) / W. Moving-range effect: how far each per-round equilibrium is from optimal at the ranges that are finally deployed |

The averaging effect is read from comparing C_avg with M̄.

## 3. Results (E, one seed)

**Reproduction.** The G5 balanced-shallow control is reproduced exactly: accepted bound 8.084e-3 on KP13 and 0.2086
on LP3, matching #133.

**Certificate checks.** All 6 runs asserted NC ≤ bound (D_cum) ≤ bound (per-round D) in every round, 1,700 rounds in
total, with 0 failures.

**Work accounting.**
* The on-policy arm is charged one extra continuation pass per seat per round.
* The LP arm's actual work excludes the solve, which is reported as wall time only: LP3 3 s, KP13 1 s.

| game, arm | NC | certified bound | ledger/W | Γ/W | D/W (= D_cum/W) | accepted |
|---|---|---|---|---|---|---|
| KP13, control (best-response leaves, K = 8) | 2.89e-3 | 9.27e-3 | 7.78e-3 | 1.48e-3 | 0 | 8.08e-3 |
| KP13, Arm 2 (on-policy leaves, K = 8) | 4.45e-2 | 2.80e-1 | 4.06e-3 | −7.14e-3 | 2.83e-1 | 2.74e-1 |
| KP13, Arm 1 (best-response leaves, LP) | 6.30e-3 | 1.31e-2 | 7.58e-3 | 5.56e-3 | 0 | 1.31e-2 |
| LP3, control (best-response leaves, K = 8) | 0.129 | 0.209 | 0.030 | 0.178 | 0 | 0.209 |
| LP3, Arm 2 (on-policy leaves, K = 8) | 1.22 | 2.08 | 0.017 | −0.014 | 2.08 | 2.02 |
| LP3, Arm 1 (best-response leaves, LP) | 0.149 | 0.229 | 0.062 | 0.167 | 0 | 0.228 |

**Γ decomposition.** All three configurations use best-response leaves.

| game, configuration | E_eq/W | A/W | C_avg | M̄ |
|---|---|---|---|---|
| KP13, K = 8 | 1.51e-3 | −2.9e-5 | 1.15e-3 | 1.15e-3 |
| KP13, LP | 9e-17 | 5.56e-3 | 5.84e-3 | 8.44e-3 |
| LP3, K = 8 | 0.126 | 0.053 | 0.055 | 0.127 |
| LP3, LP | 2e-16 | 0.167 | 0.091 | 0.180 |

**Learning dynamics.** Prediction error is the mean of Σ_I ‖g_t − g_{t−1}‖_∞; target motion is the mean of
Σ_J |ℓ_t − ℓ_{t−1}|. Both are averaged over the second half of the run. Slopes are empirical log-log slopes over
[T/2, T] (S), not rates.

| game, arm | prediction error | target motion | slope NC | slope bound | slope ledger/W | slope Γ/W |
|---|---|---|---|---|---|---|
| KP13, control | 0.135 | 0.049 | −0.67 | −0.60 | −0.60 | −0.59 |
| KP13, on-policy | 0.133 | 0.032 | −0.05 | −0.02 | −0.66 | n/a (Γ < 0); D −0.03 |
| KP13, LP | 0.164 | 0.054 | −0.54 | −0.51 | −0.55 | −0.45 |
| LP3, control | 0.623 | 0.993 | −0.15 | −0.39 | −0.93 | −0.28 |
| LP3, on-policy | 0.145 | 0.291 | +0.03 | −0.00 | −0.98 | n/a (Γ < 0); D +0.00 |
| LP3, LP | 1.054 | 1.952 | −0.43 | −0.44 | −0.68 | −0.33 |

**Work to accepted bound** (thresholds as in G5).
* Control: LP3 0.3 at 2,658k actual and 27k idealized (CF); KP13 1e-2 at 2,893k actual and 50k CF.
* Arm 2: no threshold reached in either game.
* Arm 1: LP3 0.3 at 1,142k actual (excluding the LP) and 95k CF; KP13 none reached.
* No arm reaches the next threshold.

## 4. Findings

### Arm 1: an exact continuation equilibrium does not collapse Γ (negative)

1. The equilibrium error vanishes, as it must: E_eq/W ≈ 1e-16.
2. Γ does **not** collapse:
   * LP3: 0.178 → 0.167, and the alternation term grows 0.053 → 0.167;
   * KP13: Γ rises, 1.5e-3 → 5.6e-3.
3. As anticipated in the authorization, an exact equilibrium at the round's entry ranges does not give zero global
   Γ.
   * Seat 1 updates against the updated trunk x^f_t. The exact continuation is an equilibrium for x_t, not for x^f_t.
   * The exact per-round equilibrium also moves more between rounds than the K = 8 average does: target motion
     roughly doubles (LP3 0.99 → 1.95), and so does prediction error.
4. Moving-range and averaging effects:
   * Each round's equilibrium is far from optimal at the finally deployed ranges: M̄ = 0.18 on LP3.
   * Averaging recovers part of this: C_avg = 0.091 < M̄.
5. The certified bound and the actual NC both get slightly worse:
   * LP3: bound 0.229 vs 0.209, NC 0.149 vs 0.129;
   * KP13: bound 1.31e-2 vs 9.27e-3, NC 6.3e-3 vs 2.9e-3.
6. **H-G5b is refuted.** The LP3 Γ floor is not caused by the finite-K continuation solve. Removing the equilibrium
   error moves the same mass into the alternation term, because a continuation that is optimal against x_t is
   applied to x^f_t.

### Arm 2: best-response leaves do not impair learning; on-policy leaves do (negative)

1. With on-policy learning values, the trunk ledger is lower (KP13 4.1e-3 vs 7.8e-3; LP3 0.017 vs 0.030). Its
   empirical slope is unchanged: KP13 −0.66 vs −0.60, LP3 −0.98 vs −0.93.
2. Γ^on is pure alternation and is slightly negative, as Theorem G5-D says.
3. The discrepancy term dominates: D/W = 0.28 on KP13 and 2.08 on LP3. D_cum equals the per-round D to the digits
   reported, so the bound is not loose in its D accounting.
4. **The independent measurement settles the question.** Actual NC is 15× worse on KP13 (4.4e-2 vs 2.9e-3) and
   9.5× worse on LP3 (1.22 vs 0.13), and essentially flat (NC slopes −0.05 and +0.03).
   * The apparent gain in the ledger is not merely transferred into the certificate. The learned trunk itself is
     worse.
   * The cause: it optimizes against the continuation's on-policy values, and the K = 8 continuation is exploitable
     below the cut.
5. **H-G5a is not supported.**
   * The ledger rate does not depend on the choice of learning leaves.
   * Best-response leaves are what keep the trunk honest against an inexact continuation.

### Combined conclusion (both diagnostics negative)

* Neither the finite-K continuation solve (Arm 1) nor best-response learning values (Arm 2) explains the
  depth-limited floors seen in G5.
* The remaining measured contributor is the coupling between a per-round re-solved continuation and the moving
  trunk:
  * the alternation term under exact equilibria;
  * the moving-range effect M̄;
  * a trunk ledger whose empirical slope (about −0.6 on KP13) is unaffected by either intervention.
* As instructed, no further sweeps were started.

**Not run** (would need authorization):
* on-policy learning values over the exact LP continuation, i.e. CFR-D with an exact subgame solve;
* any change to the continuation's averaging or update order.
