# G5 staleness diagnostic and minimal reference algorithm

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This was authorized on 2026-12-04 and is stacked on #135. #133–#135 are unchanged: `g5x` and `g5y` are
imported, not edited.

* It measures the staleness S_t and the reduced-game alternation R_t on the existing exact-LP trajectories (KP13,
  LP3; best-response and on-policy leaves).
* It specifies a minimal reference algorithm, which is neither implemented nor run.

Policy: AGENTS.md / CLAUDE.md at #132 `8c754ce`.

**Executable.** `research/c_series/g5z/g5z_staleness.py`, run at nice 19, about 10 s. Output: `g5z_out.txt`,
`g5z_staleness.json`.

**Labels.** T theorem or derivation; E exact measurement (one seed); H hypothesis; A audit against the source.

## 1. Measurement (E)

**Per round.**
1. After seat 0's half-step, a **separate** LP instance re-solves the continuation at the intermediate trunks
   (x^f_t, y_t). This gives C'_t.
2. R_t is computed from seat-0 values only, as V(x_t, y_t) − V(x^f_t, y_t) = r^B_0 − r^B_0′.
3. S_t is computed from seat-1 values only: seat 1's best-response value against the stale continuation C_t,0 minus
   its value against the fresh C'_t,0.
4. Check: A_t = r^B_1 − r^B_1,pre = R_t + S_t + (E'_eq − E_eq). Both equilibrium errors are measured.

**The trajectory is unchanged.** In all four runs, every final row value (NC, bounds, ledger, Γ, D) matches #135 to
1e-12 relative.

**Decomposition verified.**
* max |E_eq|, |E'_eq| ≤ 6.9e-16.
* max |A_t − (R_t + S_t + E'_eq − E_eq)| ≤ 2.2e-16.

**Nonnegativity of S_t.**
* Two rounds (KP13, on-policy) give S_t = −2.8e-17, which is LP round-off. No round is below −1e-9.
* With best-response leaves S_t is strictly positive in every round: minimum 1.25e-3 on KP13, 2.7e-2 on LP3. Seat 0's
  continuation is always stale after its own trunk moves.
* Structurally S_t ≥ 0 (T): C'_t,0 is seat 0's maximin at (x^f_t, y_t), and that minimizes seat 1's best-response
  value over all seat-0 continuations, including the stale C_t,0.
* No structural violation was found.

**Weighted sums** (all /W):

| trajectory | Σ w R | Σ w \|R\| | max \|R_t\| | Σ w S (= Σ w \|S\|) | max S_t | A^B | ledger | Γ (cert.) | D | actual NC |
|---|---|---|---|---|---|---|---|---|---|---|
| KP13, BR, LP | +1.0e-4 | 1.16e-2 | 0.213 | 5.46e-3 | 0.183 | 5.56e-3 | 7.58e-3 | 5.56e-3 | 0 | 6.29e-3 |
| KP13, on, LP | −4.0e-5 | 5.1e-3 | 0.064 | 6.8e-4 | 0.122 | 6.4e-4 | 6.68e-3 | −1.27e-2 | 0.283 | 4.64e-2 |
| LP3, BR, LP | +5.7e-4 | 2.07e-2 | 0.775 | 0.166 | 1.81 | 0.167 | 0.062 | 0.167 | 0 | 0.149 |
| LP3, on, LP | −1.3e-3 | 7.2e-3 | 0.775 | 0.125 | 1.77 | 0.124 | 0.041 | −0.032 | 1.97 | 1.224 |

**Evolution by quarter.** Each cell gives the weighted mean of R, the weighted mean of S, and max S.

| trajectory | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| LP3, BR | −8.6e-3 / 0.290 / 1.81 | −7.2e-4 / 0.209 / 0.59 | −2.4e-3 / 0.183 / 0.62 | +1.2e-3 / 0.162 / 0.43 |
| KP13, BR | −7.1e-4 / 1.06e-2 / 0.18 | +2.6e-4 / 7.4e-3 / 0.014 | −2.0e-4 / 6.1e-3 / 0.010 | +1.6e-4 / 5.3e-3 / 0.009 |

S decays slowly. R alternates in sign, and its quarter means stay at or below 8.6e-3.

**Diagnostic LP work.** It is accounted separately and is not in any work counter.
* 600 LPs on KP13 (1.2–1.3 s) and 400 on LP3 (2.9–3.2 s). That equals the trajectory's own LP time.
* Per-seat LP size (variables, inequalities, equalities): KP13 (79, 52, 27) and (79, 26, 40); LP3 (481, 315, 154)
  for each seat.

**Findings.**
1. **(E) Staleness accounts for almost all of the alternation term** on these trajectories: S/A^B is 98% on KP13 and
   99.7% on LP3.
2. **(E) R_t is not small per round but cancels in the signed sum.** On KP13, Σ w |R| = 1.2e-2 exceeds S. On LP3 it
   is 12% of S. The signed Σ w R is 1e-4 to 6e-4, and the certificate uses the signed sum.
3. **(E) Size relative to the rest.**
   * With best-response leaves, S is the largest certificate term on LP3: 0.166, against a ledger of 0.062.
   * On KP13, S (5.5e-3) is comparable to the ledger (7.6e-3).
   * With on-policy leaves, S is negligible next to D.
4. **(H)** Fresh continuation solves before each half-step would remove S_t. Along these trajectories the residual
   alternation would be Σ w R ≈ 1e-4 to 6e-4. This is **not** a prediction of that algorithm's certificate, because
   fresh solves change the trajectory.

## 2. Source requirement (A)

Burch, Johanson and Bowling, *Solving Imperfect Information Games Using Decomposition*, Proc. AAAI 2014,
pp. 602–608. This reading is from the authors' PDF (University of Alberta copy); no page numbers were visible in the
extraction, so specific claims are not tied to individual pages.

**Requirement.**
* CFR-D requires the subgame strategies to be **mutual counterfactual best responses**. Mutual best responses are not
  enough.
* A counterfactual best response maximizes counterfactual value at every information set, including those its owner
  reaches with probability zero. It is a best response, but a best response need not be a counterfactual best
  response.

**On LP solvers.** The authors note that "a sequence form linear program may not be a counterfactual best response".
They describe a post-processing step that recomputes the best response from counterfactual values.

**Algorithm.**
* Each iteration, CFR-D solves each subgame given the current trunk strategy.
* It updates the trunk with the counterfactual values at the subgame root.
* It then discards the subgame solution. Only trunk values and subgame-root values are stored.
* The trunk's average strategy approximates the equilibrium.

**Theorems.**
* *Theorem 2* bounds player p's regret by a trunk term growing with √T, plus T · N_S · ε_S, where ε_S bounds the
  subgame's counterfactual regret at its root information sets.
* *Theorem 3* bounds the extra exploitability incurred when a subgame strategy is recovered by re-solving.

This supersedes the summary-based audit row in `docs/g5-factorial.md` §4. That note is preserved unchanged.

## 3. Minimal reference algorithm (T; specification only, not implemented or run)

**Common step: exact continuation with counterfactual-best-response completion, at trunks (x, y).**
1. Solve the exact sequence-form LP equilibrium (c_0, c_1) of the continuation, with both trunks fixed (as
   `LPResolve`).
2. **Completion.** For each seat p, process p's continuation information sets bottom-up. At every information set
   whose own realization under trunk_p ⊕ c_p is zero, replace c_p by the action maximizing counterfactual value
   against c_{1−p}, with children already completed. This is one typed best-response pass per seat.

**Lemma R1 (T).** After completion, ℓ_J = B_J for every boundary type J of each seat, against the round's profile.

*Proof.*
1. *Types with zero rival mass:* both values are 0.
2. *Types with positive own reach:* subtrees below distinct boundary types are separable. By interchangeability, a
   maximin continuation best-responds to every minimax continuation of the rival, so it is optimal at each reached
   type individually.
3. *Types with zero own reach:* the completion is the counterfactual best response by construction.
4. *Completing the rival's continuation* changes it only where the rival's own reach is zero. Those sets carry no
   rival mass in p's counterfactual values, so it does not disturb steps 2–3. ∎

*Consequence.* With completion, on-policy learning values equal the best-response leaves, so the "leaf" factor of
the G5 factorial disappears. Each round's continuation satisfies CFR-D's condition with ε_S = 0.

**Variant S (simultaneous).**
* Per round: run the common step at (x_t, y_t). Both seats then run the trunk update from the **same** profile with
  ℓ = B.
* Certificate (G5-D with ℓ = B and Γ_t = V(x_t, y_t) − V(x_t, y_t) = 0):

  W · NC(x̄, ȳ) ≤ Σ_p Σ_I [max L_I]⁺,

  with the plain (not seat-faced) average.
* Departure from #88: #88 is defined with alternating updates, so **Variant S changes the optimizer's update order**.
  It needs separate authorization.

**Variant A (alternating, fresh solves).**
* Per round:
  1. Run the common step at (x_t, y_t); seat 0's half-step uses ℓ = B.
  2. Run the common step again at (x^f_t, y_t); seat 1's half-step uses ℓ = B.
* The averages use the profiles each seat actually faced.
* Certificate: S_t = 0 and D = 0, so

  W · NC(x̄^f, ȳ) ≤ Σ_p Σ_I [max L_I]⁺ + Σ_t w_t R_t.

* This keeps #88 unchanged. It costs two LP solves and two completion passes per round.

## 4. Original CFR-D theorem vs extensions needed for #88

**Covered by the original (A).** The original covers:
* a CFR (regret-matching) trunk with uniform averaging;
* subgame solutions that are counterfactual best responses with root regret ≤ ε_S (here ε_S = 0);
* the √T trunk term plus T·N_S·ε_S (Theorem 2);
* deployment by re-solving subgames from stored average root values (Theorem 3).

It does not address alternating updates, discounting, prediction or weighted averages.

**Already proved here, independently of the optimizer (T).**
* G1 / G5-D give an *a posteriori* certificate for any trunk update rule, any per-round continuation and any per-seat
  profile assignment.
* Both variants are therefore certifiable as they stand. With Lemma R1, the bound reduces to the ledger (S) or the
  ledger + Σ w R_t (A).

**Extensions needed for an a-priori statement with #88** (open, not proved):
1. **Weighted regret of #88 under non-stationary trunk losses.** The trunk losses are counterfactual values of a
   continuation re-solved every round, so they form an adversarial sequence. An a-priori bound needs a #88 potential
   bound (the Lemma A2 type) valid for arbitrary bounded loss sequences with w_t = t⁵ and discounting.
   * Whether the existing C5 Lemma A2 covers this without stationarity must be checked. Lemma A1 (Σ w g ≤ w_T Q)
     already turns such a bound into a ledger bound.
2. **Alternation term R_t (Variant A only).** In the full game R_t is #88's ordinary alternation term, which Lemma A2
   handles per seat. Here V is a max-min of a continuation game and is not bilinear in the trunk, so that argument
   does not transfer. A bound on Σ w R_t would need a regularity property of V in seat 0's trunk realization, which is
   not established.
3. **Averaging and deployment.**
   * CFR-D deploys trunk averages plus re-solved subgames (Theorem 3).
   * #88 certifies the t⁵-weighted (seat-faced, in Variant A) realization average of complete profiles. That is valid
     by G1, but it means storing continuation averages.
   * A weighted analogue of Theorem 3 (weighted average root values for re-solving) is needed if the CFR-D memory
     advantage is to be kept.
4. **Prediction.** #88's predictive step uses the last regret. With exact continuations, target motion roughly
   doubled (LP3 0.99 → 1.95 in #134). This affects constants and rates, not validity. There is no a-priori guarantee
   that prediction helps here.

## 5. Status

* The diagnostic is complete. Staleness explains essentially all of the alternation term; R_t cancels in the signed
  sum.
* The reference algorithm (Variants S and A) is specified, not implemented.
* Variant S would change #88's update order. Variant A preserves #88 but leaves Σ w R_t and the open extensions in §4.
* Stopping here as instructed.
