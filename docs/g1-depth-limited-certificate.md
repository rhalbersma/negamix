# G1 — Depth-limited consistency certificate and regret-transport ledger under exact #88

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** Stage 1 of the selective-search roadmap (#124, `docs/selective-search-roadmap.md`):
* **O1.2** — CFR-D consistency under the exact #88 recurrence (α = 2.3, d₀ = 0), t⁵ weights and alternation;
* **O2.1** — the regret-transport ledger under the same, with frontier changes;
* the **G1** exact-reference fixtures.

**Not in scope.** Conservative neural caps (C6); G3–G10; new optimizers; neural training; changes to #88,
calibration or S11.

**Executable:** `research/c_series/g1/g1_depth_limited.py`, reusing the C5 sequence-form engine.
* Outputs: `g1_kp13_out.txt` (22 s) and `g1_lp3_out.txt` (60 s).
* Every inequality is checked at **every round**.

**Labels:** T theorem with proof here; C conditional; E exact fixture.

**Audit (accepted milestone, tightened):** §4 C2 now carries the weighted Γ + D term explicitly (Prop. G1-C).
§1 separates the exact ledger L from the optimizer state Q. §3(d) states that final-continuation domination is
sufficient, not necessary. §7 derives accumulation costs and names the hidden full-tree work.

## 0. Results

1. **Theorem G1 (T, E) — depth-limited certificate, #88-native, alternation exact.**
   * For any sequence of public cuts (balanced, unbalanced, or changing per round), any leaf values, and played
     admission:

     W_T·NC(x̄^f, ȳ) ≤ Σ_I [max_a L(I,a)]⁺ + Σ_t w_t·Γ_t + Σ_t w_t·D_t.

   * Here x̄^f is the **seat-faced** average of complete profiles, Γ_t is a free root-value term that contains the
     alternation term exactly, and D_t is the domination deficit of the leaves.
   * There is **no** O(U·w_T/W_T) shift term: that term belongs only to the **played** average (Corollary G1-P).
   * *E:* 0 violations in 48 fixed-frontier configurations × every round (KP13: 300 rounds, LP3: 150).
2. **Corollary G1-Q (T, E).** Lemma A1 turns the ledger into the #88 state, Σ_I [max L]⁺ ≤ w_T·Σ_I max_a Q_T(I,a). It
   holds with rows that enter, and with rows that leave and re-enter the trunk. *E:* 0 violations.
3. **Corollary G1-P (T, E).** The played average is certified by adding Σ_σ K(σ)·|x̄ − x̄^f|(σ). Without admission and
   with a fixed continuation, this is at most (2w_T/W_T)·Σ_σ K(σ), which is O((γ+1)/T). *E:* 0 violations.
4. **Theorem G2 (T, E) — frontier changes.**
   * *Continuing clock:* G1 applies to the whole history with **no transport term**. The old frontier's optimism and
     deficit stay in their own rounds' Γ and D, and their share decays like (τ/T)^{γ+1}.
   * *Clock reset with fictitious average weight λ·W_τ:* an exact concatenated-weight ledger.
   * *Transported average without a ledger:* convexity, with the average's exploitability measured in the current
     game.
   * *E:* 0 violations in 36 frontier-change runs (replacement in both directions, and deepening, under continue,
     reset λ = 0 and reset λ = 1).
5. **Counterexamples (E, kept):**
   * Dropping the deficit term under negatively biased leaves: violated in 142–300 of 150–300 rounds.
   * Under centred noise, dropping it is violated intermittently: 1–182 rounds.
   * **Deploying the final continuation for all rounds** after an equilibrium → perturbed replacement violates the
     certificate: KP13 200/200 rounds, LP3 8/100 (exact leaves). This is the CFR-D condition (C1). With the opposite
     replacement direction it holds (0/200 and 0/100).
6. **What the numbers show (E).**
   * The certificate is **tight**: NC = bound to 3 digits with exact leaves and a fixed continuation.
   * It **tracks a converging solver**: with CFR-D-style per-round continuation solves, KP13 balanced reaches
     NC 2.1e‑9 ≤ 2.7e‑9.
   * With a fixed continuation, NC stays large (KP13 0.3–0.5, LP3 2–3). That is the known weakness of
     single-continuation depth-limited solving (ledger S10), measured correctly by Γ. It is not a defect of the
     certificate.

## 1. Setting and notation

**Cuts.** In round t, the trunk 𝒯_t is a set of infosets closed under ancestors, cut at public states. Each infoset
lies in one public state, so the cut gives closure for the changed player (X2). Seat i's **boundary types** J are its
non-trunk infosets whose parent sequence lies in the trunk.

**Continuation.** In round t, each seat has a complete continuation ρ̂_i^t on its non-trunk infosets. It is the
continuation **deployed** for that round: fixed, replaced at some round, or re-solved every round (CFR-D).

**Leaves.**
* Seat i's leaf value at J is v_i^t(J), in counterfactual units: rival trunk reach × chance.
* B_J^t := the typed best-response value of J against the rival's deployed continuation ρ̂_{1−i}^t.
* The error is e = v − B. Typed error models in the fixtures, scaled by M_J (the |payoff| mass of J's subtree, degree
  1 in rival reach):
  * **noise:** centred, e = ε·ξ·M_J with ξ ~ N(0,1) drawn fresh each round;
  * **bias+:** e = +ε(|ξ_J| + ½)·M_J, conservative;
  * **bias−:** e = −ε(|ξ_J| + ½)·M_J, which violates domination.
  * ε = 0.05 throughout.

**#88 on the trunk.**
* Per trunk row: Q ← [d_{t−1}Q + g]₊, Z ← [d_t Q + g]₊, policy ∝ Z.
* g = q − ⟨π, q⟩, with q computed bottom-up (current policy on trunk rows, best response below the cut, plus e at
  boundary types).
* Weights w_t = t⁵. **Exact historical ledger** L(I,a) = Σ_{t: I ∈ 𝒯_t} w_t g_t(I,a).
* **L is not the optimizer state.**
  * L is the signed, unclipped, undiscounted weighted sum of the instantaneous regrets actually incurred. It is the
    certificate quantity, and it can be negative.
  * The #88 state Q is discounted by d_t and clipped at 0. It drives the policy, and it **upper-bounds** L only
    through Lemma A1: L ≤ w_T·Q.
  * Under a clock reset, Q is erased while L^old remains valid and must be **stored** if it is to be used (G2(b)).
  * Storage: one float per trunk sequence, the same as Q.
  * The certificate should use L when it is kept (exact, tighter), and the Q form only when L is not stored.
* Alternation: seat 0 updates against y_t (the trunk current ⊕ ρ̂_1^t); then seat 1 updates against x_{t+1} (seat 0's
  *updated* trunk ⊕ ρ̂_0^t).

**Averages** (realization averages of complete profiles; each is an original-game strategy by Q4):
* x̄^f = Σ w_t (x_{t+1} ⊕ ρ̂_0^t)/W — the **seat-faced** average: what seat 1's update faced;
* x̄ = Σ w_t (x̃_t ⊕ ρ̂_0^t)/W — the **played** average, with x̃_t = x_t without admission;
* ȳ = Σ w_t (y_t ⊕ ρ̂_1^t)/W.

**Round terms.**
* Γ_t := u_0^𝒯(x̃_t, y_t; v_0^t) + u_1^𝒯(x_{t+1}, y_t; v_1^t). These are the two seat updates' **root values**, free
  from the traversals.
* D_t := Σ_i max over seat-i trunk plans of Σ_J x(J)·[B_J^t − v_i^t(J)]⁺. One max-plan pass over the trunk only.

## 2. Theorem G1 (depth-limited certificate) — T

**Statement.** For any cuts 𝒯_t, continuations ρ̂^t, leaf values v^t and admitted rows x̃_t,

  W_T·NC(x̄^f, ȳ) ≤ Σ_{i,I} [max_a L_i(I,a)]⁺ + Σ_t w_t·Γ_t + Σ_t w_t·D_t.

NC is NashConv: max_x u(x, ȳ) + max_y (−u(x̄^f, y)).

**Proof.**
1. *Linearity.* max_x u(x, ȳ) = max_x Σ_t w_t·u(x, y_t ⊕ ρ̂_1^t)/W. Similarly, max_y −u(x̄^f, y) =
   max_y Σ_t w_t·(−u)(x_{t+1} ⊕ ρ̂_0^t, y)/W.
2. *Domination with deficit.* Fix a complete pure x and round t. Below the cut, x's continuation earns at most the
   typed best response B_J^t at each boundary type J, and B ≤ v + [B − v]⁺. Hence

   u(x, y_t ⊕ ρ̂_1^t) ≤ u_0^𝒯(x|_𝒯, y_t; v_0^t) + Σ_J x(J)·[B_J^t − v_0^t(J)]⁺.

   Summed over t, the second term is at most Σ_t w_t·D_t^{(0)}, taking the max over plans per round.
3. *Performance difference.* For a pure trunk plan x|_𝒯 and round t,

   u_0^𝒯(x, y_t; v) − u_0^𝒯(x̃_t, y_t; v) = Σ_{I ∈ 𝒯_t} π^x(I)·g_t(I, a_x(I)),

   with π^x(I) ∈ {0, 1} the own reach of x. This is the standard sequence-form identity, valid for any trunk, with g
   computed against the played rows x̃_t.
   * Summing over t with weights w_t and over I gives Σ_I π^x(I)·L(I, a_x(I)) ≤ Σ_I [max_a L(I,a)]⁺.
   * Rows absent from 𝒯_t contribute nothing in round t.
   * So seat 0's term is at most Σ_I [max L_0]⁺ + Σ_t w_t·u_0^𝒯(x̃_t, y_t; v_0^t) + Σ_t w_t·D_t^{(0)}.
4. *Seat 1.* The same argument against x_{t+1} ⊕ ρ̂_0^t gives Σ_I [max L_1]⁺ + Σ_t w_t·u_1^𝒯(x_{t+1}, y_t; v_1^t)
   + Σ_t w_t·D_t^{(1)}.
5. Add steps 3 and 4. The root values sum to Σ_t w_t·Γ_t. ∎

**Remarks.**
* **Alternation is exact.** Write Γ_t = [u_0^𝒯(x̃_t, y_t; v_0) − u_0^𝒯(x_{t+1}, y_t; v_0)] +
  [u_0^𝒯(x_{t+1}, y_t; v_0) + u_1^𝒯(x_{t+1}, y_t; v_1)].
  * The first bracket is the alternation term: S12's A_t, measured in leaf units.
  * The second is the ranged saddle gap at the faced pair.
  * With seat-faced accumulation, Thm 6.1's O(U·w_T/W_T) shift is not needed.
* **Admission (S12).** The statement holds verbatim with x̃_t ≠ x_t. Regrets are computed against played rows; the
  faced pair is (x_{t+1}, y_t).
* **Thm 6.1 condition (C)** is the case D ≡ 0. G1 replaces it by an exact deficit, so errors of either sign are
  covered: positive errors enter Γ (optimism), negative errors enter D.
* **Cost.** Γ_t is free (root values). D_t needs one trunk-only max-plan pass per seat. The ledger is O(trunk rows)
  per round.

**Corollary G1-Q (#88 form) — T.**
* Lemma A1 (`c5-initialization-and-prediction.md`) gives Σ_{t∈(s,T]} w_t g_t(a) ≤ w_T Q_T(a) for each row, for any
  g, from any nonnegative start, whenever w_{t'}·d_{t'−1} ≥ w_t between consecutive active rounds t < t'.
* For w = t⁵ this holds: w_{t'} ≥ w_{t+1} and d_{t'−1} ≥ d_t, and Lemma A1 covers the consecutive case. So it holds
  for rows that enter at any time (starting at Q = 0), and for rows that leave and re-enter, whose Q is frozen while
  absent.
* Hence Σ_I [max L]⁺ ≤ w_T·Σ_I max_a Q_T(I,a).

**Corollary G1-P (played average) — T.**
* By S12 Thm S3′, NC(x̄, ȳ) ≤ NC(x̄^f, ȳ) + Σ_σ K(σ)·|x̄ − x̄^f|(σ), with K = |A|·𝟙 over complete sequences.
* Without admission and with a fixed continuation, x̄ − x̄^f = Σ_t w_t (x_t − x_{t+1})/W telescopes to
  [w_1x_1 + Σ_{t≥2}(w_t − w_{t−1})x_t − w_T x_{T+1}]/W. Every coordinate is in [0, 1] and w is nondecreasing, so
  |x̄ − x̄^f|(σ) ≤ 2w_T/W_T, a priori, with no measurement.
* With admission, add Σ_t w_t |x̃_t − x_t|/W, measured.
* With a continuation that changes between rounds, the telescoping fails. Use the measured form.

## 3. Theorem G2 (transport across frontier changes) — T

Let the frontier change at round τ: a continuation replacement, or a deepening, i.e. 𝒯 grows.

**(a) Continuing clock, nothing restarted.**
* G1 already allows per-round cuts and continuations, so the whole-history seat-faced average is certified by the
  **same** ledger, with no transport term.
* The old frontier's optimism and deficit remain in Σ_{t≤τ} w_t (Γ_t + D_t), so their share of the bound is at most
  (W_τ/W_T)·max_{t≤τ} |Γ_t + D_t|, with W_τ/W_T = (τ/T)^{γ+1}(1 + o(1)).
* The #88 state carried across τ is the **true** regret of the combined history, not an injected Q₀. Theorem A's
  term c_T(τ)‖Q_τ‖² appears only in the *rate* (the potential of the post-τ segment), not as a certificate error.
* New rows start at Q = 0: no Theorem A penalty.
* **Implementation requirement:** accumulate each round's complete profile (trunk realization ⊕ the continuation in
  force that round). For a continuation that is fixed between changes, this costs O(continuation size) per change.

**(b) Clock reset at τ, with fictitious average weight λ·W_τ, λ ∈ [0, 1].**
* After τ the #88 state restarts with clock s = t − τ and weights w′_s = s⁵. Since d₀ = 0, the old Q is erased at the
  first update (Theorem A).
* The deployed average is (λ·Σ_{t≤τ} w_t z_t + Σ_s w′_s z_s)/(λW_τ + W′) for each seat's complete profiles z.
* G1 needs only nonnegative weights, so it applies to the concatenated weights (λw_1, …, λw_τ, w′_1, …):

  (λW_τ + W′)·NC ≤ Σ_I [max_a (λ·L^old + L^new)(I,a)]⁺ + λ·Σ_{t≤τ} w_t(Γ_t + D_t) + Σ_s w′_s(Γ_s + D_s).

* #88 form: ≤ λ·Σ_I [max L^old]⁺ + w′_S·Σ_I max_a Q_S^new + …, using Lemma A1 on the new segment.
* λ = 0 restarts the average; λ = 1 transports it with its natural fictitious weight W_τ.

**(c) Average transported without a ledger** (from another run or a blueprint, weight W₀).
* NC is convex, so NC(mix) ≤ [W₀·NC(x̄₀, ȳ₀) + W′·B_new]/(W₀ + W′).
* **NC(x̄₀, ȳ₀) must be measured in the current game** (two best-response passes) or certified for it. A certificate
  from the old game does not transfer (T1 / F85).

**(d) Deploying the final continuation for all rounds — C, with counterexample.**
* **Sufficient condition:** for every t ≤ τ, the leaves used dominate the typed best response against
  **ρ_final**: v^t(J) ≥ B_J(ρ_final). This is CFR-D's condition (endogenous-shift §4.3).
* It is **not necessary** for any individual instance. The certificate is an upper bound, and slack elsewhere (in Γ
  or the ledger) can absorb a domination failure.
* *E:* LP3 replace↓ fails domination in the pre-change rounds, yet the certificate held in 92/100 post-change
  rounds. Without the condition, validity is simply not guaranteed.
* *E:* violated in KP13 for 200/200 rounds and in LP3 for 8/100 after an equilibrium → perturbed replacement (exact
  leaves). It held (0 violations) after perturbed → equilibrium, where the old leaves dominate.

**(e) Fixed unbalanced vs changing frontiers — T.**
* G1 and G2 are per round, so unbalanced cuts need nothing extra.
* Rows entering the trunk start at Q = 0. Rows leaving keep their frozen ledger, which still counts in Σ_I.
* Lemma A1 holds across gaps (Corollary G1-Q).
* Shrinking trunks (selective reductions) are covered by the same proof, but **not fixture-tested** here (G5).

## 4. Conditional results and limits

| # | Statement | Status |
|---|---|---|
| C1 | Final-continuation deployment needs v^t ≥ B(ρ_final) for all t | C, with counterexample (§3d) |
| C2 | Bound → 0 needs (i) ledger/W → 0 **and** (ii) the weighted average Σ_t w_t(Γ_t + D_t)/W → 0 (Prop. G1-C below) | (i) **T**, alternation included: Lemma A2 per seat, gains against own played rows; without admission ‖Q‖ = O(√t). (ii) requires Γ_t^B → 0 (accurate per-round continuation solves, and the alternation part of Γ vanishing: #88's open issue, enforced by the R-PDCFR+ guard) **and** plan-weighted leaf errors → 0 |
| C3 | Neural leaves | D_t needs the exact B_J, which is available in fixtures only. In deployment, conservative caps (v ≥ B by construction, so D ≡ 0) are C6's responsibility and are not attempted here |
| C4 | Played average with a changing continuation | measured discrepancy only (no telescoping) |
| C5 | Rate under clock reset vs continuation | not addressed (G3 / O4.2) |

**Prop. G1-C (where the bound can go) — T.** Write B for the exact typed best-response leaves and e = v − B.
* Then u^𝒯(x, y; v) = u^𝒯(x, y; B) + Σ_J x(J)·e_J. So Γ_t = Γ_t^B + Σ_i Σ_J π_i^t(J)·e_{i,J}^t, where π_i^t is seat
  i's on-policy trunk plan (x̃_t for seat 0, y_t for seat 1), and Γ_t^B is the term with exact leaves.
* Hence

  Γ_t + D_t ≤ Γ_t^B + Σ_i [ Σ_J π_i^t(J)·(e_{i,J}^t)⁺ + max-plan_i Σ_J x(J)·(e_{i,J}^t)⁻ ].

* The certified bound's limit is at most limsup of the weighted averages of
  * the continuation-solve and alternation term Γ^B, plus
  * the **on-policy positive error mass** (optimism), plus
  * the **max-plan negative error mass** (deficit).
* A persistent leaf error floors the certificate even with an exact optimizer. The deficit floor is weighted by the
  worst trunk plan, not by on-policy reach, so it includes deviation plans into zero-reach types. This is why
  low-reach types matter for caps (G2).
* *E (G1):* bias− runs have Γ < 0 but Γ + D > 0, e.g. KP13 CFR-D balanced: Γ = −0.042, D = 0.11.

## 5. Fixture summary (G1, E)

Configuration:
* Cuts:
  * KP13 balanced: trunk = P0 '' and P1 'b', 'c'; continuation = P0 'cb'.
  * KP13 unbalanced: P1 'b' cut early.
  * LP3 balanced: trunk = preflop.
  * LP3 unbalanced: preflop plus board rank 0 expanded.
* Continuations: the LP-equilibrium continuation; a perturbed one (0.8·eq + 0.2·Dirichlet); and CFR-D (8
  warm-started #88 iterations on the continuation rows per round, round-average deployed).

| Family | Runs | Rounds checked | Violations of (B), (A1), (Q), (P), (P-a priori) | Counterexample (no deficit term) |
|---|---|---|---|---|
| KP13 fixed frontiers | 24 | 300 each | 0 | exact/bias+: 0; noise: 4–182; bias−: 299–300 |
| LP3 fixed frontiers | 24 | 150 each | 0 | exact/bias+: 0; noise: 0–14; bias−: 142–150 |
| KP13 frontier changes | 18 + 6 counterexample runs | 200 post-change each | 0 | final-ρ: replace↓ exact 200/200; else 0 |
| LP3 frontier changes | 18 + 6 counterexample runs | 100 post-change each | 0 | final-ρ: replace↓ exact 8/100; else 0 |

Selected values (final round):

| Game | Cut | Continuation | Leaves | NC faced | Bound | Ledger/W | Γ | D |
|---|---|---|---|---|---|---|---|---|
| KP13 | balanced | eq (fixed) | exact | 0.321 | 0.321 | 3e‑12 | +0.32 | 0 |
| KP13 | balanced | CFR-D | exact | 2.1e‑9 | 2.7e‑9 | 2.3e‑9 | +4.6e‑10 | 0 |
| KP13 | balanced | CFR-D | bias− | 0.049 | 0.065 | 9e‑5 | −0.042 | 0.11 |
| KP13 | unbalanced | CFR-D | exact | 4.9e‑3 | 1.6e‑2 | 1.4e‑2 | +2.2e‑3 | 0 |
| LP3 | balanced | CFR-D | exact | 0.132 | 0.227 | 0.033 | +0.19 | 0 |
| LP3 | unbalanced | CFR-D | exact | 0.112 | 0.210 | 0.061 | +0.15 | 0 |
| LP3 | balanced | eq (fixed) | exact | 2.88 | 2.88 | 1e‑10 | +2.9 | 0 |

*Reading.*
* With a fixed continuation the ledger vanishes and Γ carries the whole, tight bound.
* With CFR-D, Γ is the inexactness of the per-round continuation solve, and both terms shrink.
* Negative bias moves mass from Γ into D, so Γ can turn negative. This is why the deficit term is necessary
  (counterexample).

## 7. Cost audit: accumulating complete realization averages (T, with hidden work identified)

The deployed strategy is the realization average of complete profiles. Let 𝒮_𝒯 and 𝒮_C be a seat's trunk and
continuation sequences, ℬ its boundary types and K the number of continuation segments (distinct continuations
deployed over the run).

**Factorization (T).**
* Below a boundary type J, round t's complete realization is x_t(J)·ρ̂^t(·|J): the entry mass times the
  continuation's conditional realization.
* So the average below J is Σ_k A_J^{(k)}·ρ^{(k)}(·|J)/W, with A_J^{(k)} = Σ_{t∈segment k} w_t·x_t(J). That is a
  realization-weighted mixture of the segment continuations (Q4).

| Continuation regime | Per-round time | Storage | Deployment / materialization | Full-tree work? |
|---|---|---|---|---|
| **fixed** (K = 1) | O(\|𝒮_𝒯\| + \|ℬ\|): trunk realization plus entry masses | trunk average + \|ℬ\| entry masses + **one** retained continuation | lazy: x̄(σ) = A_J·ρ(σ\|J)/W on demand; or one O(\|𝒮_C\|) pass at the end | none per round |
| **occasionally replaced** (K segments) | the same | \|ℬ\|·K entry masses + **K retained, immutable continuations** (versioned network checkpoints, or K tabular copies) | lazy mixture over K, or materialize once per replacement in O(\|𝒮_C\|) | O(\|𝒮_C\|) per replacement, if materialized; none otherwise |
| **re-solved every round** (CFR-D, K = T) | O(\|𝒮_𝒯\| + \|𝒮_C\|): accumulate each round's continuation realization weighted by entry mass | one complete average array O(\|𝒮_𝒯\| + \|𝒮_C\|) | direct | O(\|𝒮_C\|) per round, an **own-sequence** pass (not a history-tree traversal), dominated by the re-solve's own k continuation traversals |

**Hidden full-tree work.**
1. **The G1 harness accumulates naively.** It calls `realization` on the complete behaviour every round:
   O(\|𝒮_𝒯\| + \|𝒮_C\|) even for a fixed continuation, where the factorized form needs O(\|𝒮_𝒯\| + \|ℬ\|). This is a
   harness inefficiency, not a requirement. G3 uses and checks the factorized form.
2. **The leaf oracle.** The fixtures compute the exact typed best-response leaves B_J by a continuation best-response
   pass per seat per round: full continuation work.
   * This is fixture-only: in deployment leaves come from a network, at O(\|ℬ\|) evaluations.
   * **But the deficit D_t needs the exact B_J.** A deployed certificate therefore needs leaves that dominate by
     construction (conservative caps, D ≡ 0: C6), or it pays a continuation pass per round to evaluate D.
3. **Certification itself is trunk-only.**
   * The ledger costs O(\|𝒮_𝒯\|) per round.
   * Γ_t is free (root values of the two seat updates).
   * D_t costs a trunk max-plan pass, given the deficits.
   * The **exact NC** reported in the fixtures (two full best-response passes per round) is **measurement only**, not
     part of the algorithm.
4. **Retaining continuations is storage, not time.** With a replaced or neural continuation, the deployed average
   is defined only if every segment's continuation stays available and immutable. Overwriting a network in place
   silently changes the deployed strategy. This is the S10 versioning rule (N10).

## 6. Status for the roadmap (#124)

| Item | Before | Now |
|---|---|---|
| O1.2 Thm 6.1 under #88 | C, assembly | **T** (Thm G1, Cor. G1-Q, G1-P); alternation exact via seat-faced accumulation |
| O2.1 transport ledger under #88 | C, assembly | **T** (Thm G2 a–c, e); (d) C with counterexample |
| G1 fixtures | spec | **E**, 96 runs (48 fixed-frontier, 48 frontier-change incl. 12 counterexample runs), every round |
| Next | — | O1.1 (C6); G3 per the roadmap order. The G5 decision rule is revised: a negative result triggers diagnosis |
