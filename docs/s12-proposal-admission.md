# S12 — Neural proposal admission in the self-play loop: perturbation theory, controllers, fixtures

<!-- SPDX-License-Identifier: BSL-1.0 -->

**Scope.** This is a narrowly scoped theoretical investigation.
* C5/S10, #120 and S11 stay closed. #88 is unchanged, and so is every certified calibration recipe.
* No neural training, no production code.
* The fixtures are exact and tabular, using the C5 harness (#88 PDCFR+ with alternation).

**Executable:** `research/c_series/s12/s12_admission.py`.
* Output: `s12_admission_out.txt` (about 3 min); summary in `s12_summary.txt`.
* Every run asserts Lemma S2 at every step and Theorem S3 at the end.

**Labels:** T theorem (proof here), C conditional or proof candidate, E exact fixture, R recommendation.

## 0. Answer to the central question

*Under what conditions can a neural policy replace a substantial portion of CFR's strategic computation while
retaining its convergence guarantees?*

1. **The guarantee itself is never lost (T).** With played-mode admission, every regret, prediction and average is
   computed against the played mixture. The certificate W·NC(x̄^f, ȳ) ≤ R_x + R_y + A therefore holds for *any*
   proposal, where x̄^f is the seat-faced average and A the alternation term (Theorem S3; checked on 288/288 runs).
   **What admission can lose is the rate**, through two measurable terms:
   * the potential term D = Σ_I 2|z_I|·⟨rec_I − played_I, q_I⟩ (Lemma S2);
   * the alternation term A.
2. **Rate-preserving admission is easy and free (T):** keep D within a slack of the regret-potential increments,
   using a free, certified controller. **Acceleration is not (E):**
   * Across MP, RPS, RPS\*, KP3, KP13 and LP3 with perturbed, earlier-iterate and closed-loop (lagged-average plus
     fit-error) proposals, **no controller beat zero admission at matched work** for targets ≤ 1e‑4. LP3 is the
     exception only in that it never got that far: there zero admission is also the best at 1e‑1.
   * Acceleration appeared **only with exact-equilibrium proposals** under full admission. Even then it starves the
     CFR state, so the certified (seat-faced) output and the recommendation degrade (Theorem S5).
3. **Why (T + E).**
   * The rate improves only when the proposal is **locally better than CFR's own recommendation**, weighted by
     regret mass and counterfactual reach (D < 0 by a margin; Prop. S6).
   * In the self-play loop the network is fitted to CFR's own (lagged) averages. #88's recommendation is a fast
     last-iterate learner, so a lagged-average proposal is locally *worse* (D > 0) wherever CFR traverses.
   * **A neural policy can add strategic information only where CFR does not compute:** depth-limited leaves,
     sampled or pruned regions, unvisited infosets, or knowledge from other runs. Replacing work that CFR does
     anyway (full traversal) gains nothing in these fixtures.
4. **Implication (R).** Raising α in played admission inside the full-traversal teacher is not a route to
   acceleration. Keep tiny or zero admission there, and output the certified seat-faced average. Put the neural
   policy where CFR's state is absent (§6).

## 1. Setting (as implemented in #105 at `42fe014`)

`audit_ld6_replacement_trace.teacher_step` and the C-tiny recipe work as follows:
* Once per batch, the teacher's current policy is replaced by the behavioural mixture
  σ′ = (1−α)·σ_rec + α·σ_NN.
* Each seat's traversal uses the played policy. Seat 1 faces seat 0's **updated recommendation**, because seat 0's
  `apply_seat` rewrites its rows.
* Gains are g̃ = q − ⟨played, q⟩. Regrets follow #88: Q ← [dQ + g̃]₊, and the next prediction is g̃.
* The realization average accumulates the played plan.

Notation, per infoset I of the updating seat:
* z_I = [d·Q_I + m_I]₊ is the #88 pre-normalization vector, and rec_I = z_I/|z_I|₁;
* played_I is the admitted row;
* q_I are the counterfactual action values from the played traversal (played continuation, played opponent);
* S_I = ‖g̃_I‖² + ½‖g̃_I − m_I‖² are the usual potential increments.

## 2. S12a — Perturbation theory

**Lemma S1 (shift identity) — T.**

  g̃_I = g_I + δ_I·𝟙, with g_I = q_I − ⟨rec_I, q_I⟩ and δ_I = ⟨rec_I − played_I, q_I⟩.

* Admission shifts every action's instantaneous regret by the same scalar δ_I, the local value difference between
  the recommendation and the played row. In addition, q itself changes through played continuations and the played
  opponent; that is a cross-row effect, absorbed below because Lemma S2 uses the actual q.
* Behavioural mixing gives δ_I = −α·⟨σ_NN,I − rec_I, q_I⟩ = −α·Adv_NN(I), where Adv_NN is the proposal's local
  counterfactual advantage over the recommendation.
* **Strategic weighting:** |δ_I| ≤ α·TV(rec_I, σ_NN,I)·span(q_I) ≤ α·TV_I·U·m_cf(I), with m_cf the
  opponent × chance reach.
  * Disagreement costs nothing on rows where q is flat (indifference), or where the counterfactual reach is 0.

**Lemma S2 (potential with admission) — T.** For the #88 recurrence with played gains,

  ‖Q_t‖² ≤ d_{t−1}²‖Q_{t−1}‖² + Σ_I [S_I + 2|z_I|₁·δ_I] = d²‖Q_{t−1}‖² + S_t + D_t.

*Proof.*
1. As in Lemma A2 (`c5-initialization-and-prediction.md`), ⟨b, g̃⟩ = ⟨b − z, g̃⟩ + ⟨z, g̃⟩, and the first term is
   ≤ ‖g̃ − m‖²/4.
2. Now ⟨z, g̃⟩ = |z|₁·⟨rec, g̃⟩ = |z|₁·(⟨rec, q⟩ − ⟨played, q⟩) = |z|₁·δ. In Lemma A2 this term was 0, because
   played = rec. ∎

*E:* asserted at every step of every run (2.3·10⁵ steps), via the scalar recursion P_t = d²P_{t−1} + S_t + D_t.

**Strategically weighted cost — T.**

  |D_t| ≤ 2α·Σ_I |z_I|₁·TV_I·span(q_I) ≤ 2αU·Σ_I |z_I|₁·m_cf(I)·TV_I.

* The cost is policy disagreement weighted by **positive-regret mass × counterfactual reach**, not uniform distance.
* Rows with no positive regret (|z| = 0, uniform recommendation) contribute nothing.
* This answers S12a's last question affirmatively. The weight is computable from the traversal (§4).

**Cumulative weighted regret — T.**
* Lemma A1 needs only Q_t ≥ d·Q_{t−1} + g̃_t. So Σ_{s≤t} w_s g̃_s(a) ≤ w_t Q_t(a) holds unchanged for **any**
  proposal: the played regrets remain bounded by the stored state.
* Admission's effect on the bound enters only through ‖Q_t‖, i.e. Lemma S2.

**Predictive regret — T.** The next prediction is m_{t+1} = g̃_t = g_t + δ_t·𝟙. Its cost is already counted in
S_{t+1} = … + ½‖g̃_{t+1} − m_{t+1}‖². A shift common to consecutive rounds cancels; a fluctuating δ adds prediction
error.

**Theorem S3 (certificate under admission) — T, E.**
* Let seat 0 play x̃_t; seat 1 face the recommendation x_{t+1}^rec and play ỹ_t. Let x̄^f = Σ w x_{t+1}^rec / W be
  the **seat-faced** average and ȳ = Σ w ỹ_t / W. Then

  W·NC(x̄^f, ȳ) ≤ R_x + R_y + A, with A = Σ_t w_t·[u(x̃_t, ỹ_t) − u(x_{t+1}^rec, ỹ_t)].

  Here R_x and R_y are the played-regret ledgers (Σ_I max_a Σ w g̃).
* *Proof:* add seat 0's played-regret inequality (against ỹ_t) and seat 1's (against x_{t+1}^rec), as in the
  R-PDCFR+ derivation. Admission enters only through x̃_t ≠ x_{t+1}^rec in A. ∎
* **What this certifies.**
  * The **played** average x̄ (what #105 accumulates for seat 0) is *not* certified by this inequality.
  * In R-PDCFR+ the guard enforces A ≤ 0 by re-traversal.
  * *E:* NC(x̄^f, ȳ) ≤ (R_x + R_y + A)/W held in 288/288 runs.

**Realization average, and behavioural vs realization admission — T, E.**
* Behavioural mixing per row gives a played plan that is **not** (1−α)X_rec + αX_NN. There is no convexity bound
  on its exploitability (#120 P2, C1).
* Realization mixing gives NC(X̃) ≤ (1−α)NC(X_rec) + αNC(X_NN) (convexity).
* **Prop. S4 (off-support takeover) — T.** A small global realization α does **not** mean small local
  perturbation. The effective row weight is α_I = αX_NN(I)/(αX_NN(I) + (1−α)X_rec(I)), which equals 1 on every
  row the recommendation no longer reaches but the proposal does. So D and A are not O(α) under realization
  mixing.
  * *E:* LP3 realization α = ½ gives potential ratio P/P₀ = 8.0–68 vs 2.3–3.4 for behavioural.
  * The slack controller with realization mixing fails on LP3 (NC ≥ 1.0), whatever its α.
* **Constant-α floor — E.** With a fixed α > 0 and a fixed imperfect proposal, the **played** average floors near
  c·α·NC(prop):
  * tiny admission: ≈ 1e‑6–4e‑5;
  * α = 1/16: ≈ 3e‑4–7e‑3.
  * The **seat-faced** average does not floor: KP3 α = ½ with the earlier-iterate proposal gives played 3.5e‑3 but
    faced 4e‑6.
  * Tiny admission is harmless only because its floor sits below the gate.

**R-PDCFR+ certificates — T.**
* The certificate stays valid if and only if all its quantities use the **played** profile: regrets, the faced
  average and the alternation term.
* Mixing conventions (e.g. regrets against the recommendation but averages of played) breaks it. The #105
  played mode is consistent for regrets, but it outputs the played average, which Theorem S3 does not certify.

## 3. S12b — Admission controllers

**Sufficient for convergence (rate preserved) — T.**
1. *Potential slack.* Choose α_{t+1} so that P_t ≤ (1+κ)·P⁰_t, with P⁰_t = d²P⁰_{t−1} + S_t.
   * Then ‖Q_t‖² ≤ (1+κ)P⁰_t ≤ (1+κ)·C·t, since S_t ≤ C. So the O(√t) regret rate is kept, up to √(1+κ).
   * Implemented: double α while the inequality holds, ÷4 otherwise. Free (§4).
2. *Alternation budget.* Also require A_t ≤ κ·w_t·√P⁰_t ("cert" controller). In the fixtures A was rarely binding.
3. *Unconditional:* α_t·Σ_I |z_I|·span_I = O(1) per round. For example α_t ∝ 1/max_I |z_I| keeps D bounded by a
   constant.

**Caveat — E.** The baseline P⁰ is computed on the **same** trajectory, and admission inflates S itself.
* KP13 with admission every 16 rounds: the slack controller allowed full admission (P/P⁰ ≈ 1.0–1.1), yet NC
  stalled at 4e‑4 (closed loop) and 6e‑3 (perturbed), against 3e‑12 for zero admission.
* Rate-preservation in the O(√t) sense is **not** parity with the unperturbed run.

**Sufficient for acceleration — Prop. S6 (T).** Admission lowers the regret-potential bound below the unadmitted
one on the same g̃ if and only if Σ_t Π·D_t < 0. A margin Σ Π·D_t ≤ −ρ·Σ Π·S_t gives ‖Q_T‖² ≤ (1−ρ)·(baseline).
* By Lemma S1, D < 0 means the proposal is locally better than the recommendation:
  Σ_I |z_I|·Adv_NN(I) > 0, weighted by regret mass.
* **Acceleration therefore requires a proposal that beats #88's current recommendation where the regret mass is.**

**Theorem S5 (starvation) — T.**
* Suppose α = 1 with an exact equilibrium σ* that is fully mixed on its support rows (MP, RPS). Then q_I is constant
  across support actions against σ*, so g̃ ≡ 0 on those rows. Hence Q_t = d·Q_{t−1} and m_t = 0.
* The recommendation is then normalize([d·Q]₊): frozen at the initial direction, or **set by floating-point
  residue** when Q ≈ 0. Rec is scale-invariant, so 1e‑16 noise picks a pure action.
* The seat-faced average then has the recommendation's exploitability:
  * E (full admission, eq proposal): faced NC 0.11 (RPS\*), 1.0 (RPS), 0.36 (KP3), 2.9 (LP3), while the played
    average is exact.
  * For non-full-support equilibria the same holds on support rows.
* **Starved CFR learns nothing while the proposal plays.** If the proposal is withdrawn, CFR restarts from a
  degraded state. In the closed loop, the network is refitted to an average that stops improving.
* *Consistent with* the #105 LP3 C full-admission failure: teacher current-policy exploitability rose from 6.9 to
  1,213 mBB. This is not proof of that mechanism.

**Greedy exact improvement locks in — E (counterexample).**
* The controller picks α ∈ {0, ¼, ½, 1} to minimize the exact NC of the next average, at 8 extra passes per round.
* Once the proposal is admitted, the starved recommendation stays worse than the proposal, so greedy keeps choosing
  it:
  * KP3 earlier-iterate proposal: NC 7.9e‑3, stuck at the proposal's level;
  * RPS\* perturbed proposal: 5.4e‑2.
* One-step improvement of the average is the wrong objective. It ignores the information value of letting CFR play.

**Local vs coordinated admission — T + E.**
* The potential term D = Σ_I D_I is **separable**: a per-infoset rule controls the regret certificate's rate locally.
* The alternation term A is a root-level (global) quantity, and current-iterate quality is global (#120: splices).
* A per-row rule from stale local advantage ("local") was erratic:
  * good on RPS (faced 84/168/360 vs zero 78/180/312);
  * failed on KP3/KP13/LP3 (played NC 1.6e‑2 with an exact proposal on KP3).
* **R:** rate control can be local; output quality needs the global certificate (A, faced average).

## 4. S12c — Useful return and cost

| Quantity | Source in the existing traversal | Extra cost |
|---|---|---|
| δ_I, D_t | q_I (computed), rec_I and z_I (computed before play), played_I | one dot product per row, O(\|A\|) |
| S_t | g̃_I (computed), m_I = previous gains (#88 innovation state) | O(\|A\|) per row |
| P_t, P⁰_t | scalar recursions | 2 scalars |
| A_t | root values u(x̃_t, ỹ_t) and u(x_{t+1}, ỹ_t): the two seat passes' root values (as for the R-PDCFR+ guard) | 0 passes, 1 scalar |
| seat-faced average | x_{t+1}^rec realization (formed for seat 1's traversal) | one plan-sized accumulator (R-PDCFR+ has it) |
| realization admission | own reach of the proposal | O(\|infosets\|) per proposal refresh (own-sequence pass), not O(\|histories\|) |
| proposal rows | network inference at all infosets | already paid once per fit by the loop |
| exact-improvement controller | best responses for each candidate α | **2 BR passes per candidate**: +8 passes per 6-pass round in the fixtures (2.3×) |
| certified NC of the played or current iterate | best response | 2 passes per check |

* **Stepanov's law of useful return:** the traversal already returns everything a certified convergence controller
  needs. Decisions for round t+1 use round t's exact D_t, A_t and S_t (one-round lag); round t is certified post
  hoc.
* A controller that targets **exploitability** (not just the regret rate) needs best-response passes, or
  equivalently the faced-average certificate, which is free but only an upper bound.

## 5. S12d — Exact fixtures

Setup:
* #88 PDCFR+ with alternation; first policy skewed 3:1 via Z₀ only.
* Horizons: matrix games and KP3 1000 rounds, KP13 600, LP3 200.
* Admission every round, plus KP13 every 16 rounds.

Proposals (tabular stand-ins for a frozen network):
* **eq** — exact LP equilibrium;
* **pert** — 0.8·eq + 0.2·Dirichlet;
* **early** — the PDCFR+ average after 16 rounds;
* **loop** — refitted every 16 rounds to the played average 16 rounds earlier, with fit error 0.02.

Work = 6 passes per round + extra passes. Below, sustained work to the targets 1e‑2 / 1e‑4 / 1e‑6 (LP3:
1e‑1 / 1e‑2 / 1e‑3) for the **certified seat-faced average** (full table in `s12_summary.txt`):

| game | proposal | zero | tiny | 1/16 | 1/2 beh | full | slack | exact (+passes) |
|---|---|---|---|---|---|---|---|---|
| MP | eq | 102/210/342 | = | 102/210/354 | 90/210/366 | **6/6/6** | **6/6/6** | 14/14/14 (+8000) |
| MP | pert | 102/210/342 | = | 102/216/354 | 90/198/330 | – | 342/726/1572 | – |
| MP | loop | 102/210/342 | = | 102/222/588 | 90/384/840 | – | 864/1698/3654 | 14 (artefact: uniform start = MP eq) |
| RPS\* | eq | 84/192/396 | = | 96/192/408 | 108/246/486 | – (starved) | 444/1722/3474 | – |
| RPS\* | loop | 84/192/396 | = | 96/342/738 | 468/882/1392 | – | 102/402/768 | 350/924/2072 |
| KP3 | early | 108/228/462 | 108/216/456 | 114/258/600 | 126/282/– | – | 5616/–/– | – |
| KP3 | loop | 108/228/462 | 108/228/– | 228/–/– | 1974/–/– | – | 3060/–/– | 238/504/1050 |
| KP13 | eq | 96/198/426 | 102/228/– | 102/576/1242 | 90/246/486 | – (starved) | 570/1602/3456 | – |
| KP13 | loop | 96/198/426 | 96/216/– | 258/–/– | 2304/–/– | – | 2994/–/– | 224/462/994 |
| LP3 | all four | 252/–/– | 258–294/–/– | 252–276/–/– | – | – | 660–1200/–/– or – | – |
| KP13 / 16 | loop | 96/198/426 | 96/204/438 | 102/420/– | | 408/–/– | 408/–/– | |

*Readings (E):*
* **Zero admission is never beaten at matched work on any imperfect proposal, at any target ≤ 1e‑4.** Nominal
  gains are within one round's work and below noise: MP pert at ½, 330 vs 342 at 1e‑6; KP3 early tiny, 456 vs
  462.
* The **played** average reaches the proposal's quality immediately under full admission (6 work for eq). It then
  floors at NC(proposal) for imperfect proposals (e.g. KP3 pert full: 1.8e‑1).
* Tiny admission (1/4096) is indistinguishable from zero until its floor, ≈ 1e‑6 on the played average.
* **Realization vs behavioural:**
  * equal on matrix games (one infoset per seat);
  * realization slightly better on KP3 eq (played 240 vs 252 at 1e‑4);
  * far worse on LP3 (Prop. S4).

## 6. Conditions, ranked recommendations and proof obligations

**When a neural policy can replace CFR computation while keeping the guarantees:**

| Condition | Guarantee kept | Acceleration |
|---|---|---|
| Any proposal, played-consistent accounting, seat-faced output | certificate (Thm S3) | none implied |
| Slack controller (P ≤ (1+κ)P⁰), plus the A budget | O(√t) rate up to √(1+κ) | none implied; can be slower than zero admission (KP13/16) |
| Σ Π D ≤ −ρ Σ Π S (proposal locally better than #88's recommendation by margin, regret-mass weighted) | rate, improved by (1−ρ) | **yes** (Prop. S6) |
| Proposal exact and fully admitted | played average exact | yes for the played average; starvation of CFR (Thm S5) |

**Ranked recommendations (R).**
1. **Do not raise played-admission α in the full-traversal teacher** to seek acceleration. Keep C-tiny, D-tiny and
   E-avg as certified; the fixtures show no gain at matched work from larger α with imperfect or lagged proposals.
2. **Report the seat-faced average and its certificate** (R_x + R_y + A)/W alongside the played average in any
   admission experiment. It is free, certified, and robust to admission. Do not change certified recipes; this is
   a reporting addition.
3. **If admission is raised for other reasons, use the free slack-plus-A controller with behavioural mixing.**
   * Never use global realization α without per-row caps (Prop. S4).
   * Never use greedy exact improvement (lock-in).
4. **Redirect neural acceleration to where CFR does not compute** (a separate stage, not opened here):
   * depth-limited leaf values and policies;
   * sampled or pruned subtrees;
   * unvisited infosets;
   * cross-run warm starts (the C5 S10b contract with the Theorem A clock rules).

   There the proposal supplies information CFR lacks, which is the acceleration condition of Prop. S6.
5. **Proposal as prediction (C, not tested).**
   * Feed the network through #88's prediction slot instead of the played policy, e.g.
     m_I = g̃_{t−1,I} + κ·|z_I|₁·(σ_NN,I − rec_I). Then D ≡ 0,
     A is unchanged, and the cost is exactly the prediction error (Lemma A2), so the certificate and rate are
     automatic.
   * Whether this accelerates is an open question for a later stage, with S11's accuracy-vs-stabilization caveat.

**Proof obligations.**

| # | Obligation | Status |
|---|---|---|
| Q1 | Lemma S2 (potential with D) | **T**; E-checked every step |
| Q2 | Theorem S3 (faced-average certificate with A) | **T**; E 288/288 |
| Q3 | Prop. S4 (off-support takeover under realization α) | **T** (exact formula); E on LP3 |
| Q4 | Theorem S5 (starvation) for fully mixed equilibria; general support rows | **T** for the fully mixed case; general case C |
| Q5 | Prop. S6 (acceleration iff Σ Π D < 0 relative to the same-g̃ baseline) | **T** for the potential bound. Translating a smaller potential into smaller NC is C (bounds, not exact). |
| Q6 | A reference-free certificate of acceleration, i.e. better than the unadmitted run without running it | **open**; the same-trajectory baseline is insufficient (KP13/16) |
| Q7 | Proposal-as-prediction: rate and acceleration conditions | C; untested |
| Q8 | Closed-loop fixed point: a network refitted to the played average under α = 1 has every constant proposal as a fixed point (no improvement force) | **T** in the tabular model (the targets equal the proposal's own past play); neural case C |

**Counterexamples (minimal):**
* *Starvation* (RPS, α = 1, exact equilibrium): the recommendation is set by floating-point residue; faced NC 1.0.
* *Greedy lock-in* (KP3, earlier-iterate proposal): NC stuck at 7.9e‑3.
* *Realization takeover* (LP3, α = ½): potential ratio 68.
* *Same-trajectory slack blind spot* (KP13, every 16, closed loop): ratio 1.0, NC 4e‑4 vs 3e‑12.
