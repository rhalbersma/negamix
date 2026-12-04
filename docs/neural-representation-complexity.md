<!-- SPDX-License-Identifier: BSL-1.0 -->
# Neural representation complexity in Negamix: what sets the minimum capacity for strategic accuracy?

**Status.** This is a research note, delivered as a draft PR. It runs no training and does not change any calibration recipe, certification threshold or the manuscript. Every exact number below comes from three NumPy/SciPy fixtures in `research/neural_complexity/`, applied to frozen LD4 teachers archived on `claude/calibration-ld4` at `06fdddb`. Each fixture runs in under 40 CPU seconds, single-threaded, under nice 19. The manifest is `research/neural_complexity/MANIFEST.json`.

**Status labels:**
- **[P]** — proved here, with the proof in the note.
- **[S]** — a standard result, cited.
- **[X]** — an exact computation on a fixture: a fact about the stated teacher, not a theorem.
- **[E]** — empirical evidence from the campaign logs.
- **[H]** — a hypothesis, with its falsification criterion.

**Read for this note:**
- #104 (capacity ladder);
- #128 (LD4 calibration, the Phase A range repair);
- #145 (the ROADMAP, and the LD4 C–E completion README on `claude/calibration-ld4`);
- #144 and #146 (EQ2″, the gauge, H-G);
- the #148 manuscript revision.

## 0. Summary: what is new, and how sure we are

| # | Result | Status | Section |
|---|---|---|---|
| 1 | Exploitability is controlled by **own reach × chance**, not joint realization weight (Lemma W1). With Pinsker, KL weighted that way bounds the exploitability increase as 2U·√(W·L/2). | [P] Standard performance-difference argument (Kakade–Langford 2002), applied in sequence form. The weighting consequence is the point. | §3.1 |
| 2 | **Nested-hinge (deterrence) law.** A change confined below public state s raises exploitability by exactly Σ_d [Δ_d − M_d(s)]₊. M_d(s) is the opponent's steering cost to s: the sum of its best-response-continuation local regrets along its own path. | [P] Exact | §3.2 |
| 3 | **Reach–margin inequality.** For any teacher with NashConv ε, Σ_d r_d(s)·M_d(s) ≤ ε. Strictly deterred states therefore lose realization weight at least as fast as ε → 0, while their exploitability threshold stays fixed. Better teachers make realization-weighted supervision **worse** at those states. | [P] | §3.3 |
| 4 | **LD4 audit**, PDCFR+ teacher 1336a305 (the C–E teacher). | [X] | §3.4 |
|   | — 172 (state, opponent-die) pairs are *rare and binding*: reach < 1e-4, and the achievable gain exceeds the margin. | | |
|   | — At observations 1 and 129 the margins are 8–16 milli-native, at opponent reach ~1e-6. | | |
|   | — An exact witness: a pure deviation at observation 1 costs realization-weighted KL 1.2e-5 and raises that seat's exploitability by 0.9375 native. | | |
|   | — The LP-vertex equilibrium has **zero** margins at the same states. | | |
| 5 | Realization weighting is a correct **first-order** (local) objective, but deterrence is a **finite-deviation** (zeroth-order) constraint. With the PDCFR+ teacher, single-infoset sensitivities at δ = 1e-3 vanish at the rare states. | [P] for the mechanism, [X] for the numbers | §3.4 |
| 6 | The LD4 C-repro failure and the C-lp1 / D-lp4 repairs are consistent with the hinge law. Five rare states leaking 0.30–0.46 milli each add up to the observed 1–2 milli failure. | [E] Consistent with the hinge law; network-side margins are not yet measured. | §3.5 |
| 7 | A margin-normalized supervision rule follows (no tuned weights): TV tolerance at s ≤ 8·M_d(s)/(U·Σ own). | [P] as a sufficient condition, per subtree | §3.6 |
| 8 | The deterrence margins are gauge-invariant (within-infoset) regret quantities of the **opponent**. Local regret sufficiency (#146) does not imply deployment safety. | [P] observation, [H] for the consequences | §2 |
| 9 | Size measures (histories, infosets, sequences, belief dimension) do not predict difficulty: LD4 is about 43× smaller than LD6 by histories, yet harder. The proposed predictor is the **binding-rare set**, weighted by margin ratio. | [H] | §1 |
| 10 | Diagnostic logic: a certified small network is a constructive *proof* that the class can represent the target. A failure is only evidence. | [P] logic, [H] protocol | §4 |
| 11 | Search compensation: re-solving gadgets enforce exactly the opponent's counterfactual alternatives, i.e. the margins. Structured error (gauge directions, inside deterrence sets) is free; error near kinks or across margins is not. | [H], with an exact test design | §6 |

Item 1 by itself is not new. CFR's regret decomposition (Zinkevich et al. 2007) and the performance-difference lemma give it. The new content is items 2–5 and 7: the exact hinge form, the reach–margin inequality, the teacher-quality paradox, and the LD4 numbers.

---

## 1. Complexity measures: which could predict minimum NNUE capacity?

### Notation

- Two-player zero-sum game, perfect recall, payoffs |u| ≤ U. For LD4, U = 1.
- x, y are sequence-form strategies.
- I is an information set, s a public state, and d a private type (die).
- c(I) is the chance mass of I.
- own(I) = x_p(par I).
- r_d(s) = y[σ_d(s)] is the opponent's realization of its own path sequence into s, given its type d.

### Candidate measures

| Measure | LD4 | LD6 | Predicts capacity? |
|---|---|---|---|
| Histories | 8,177 | 352,945 | No. LD4 is harder despite being about 43× smaller. [E] |
| Infosets per seat | 512 / 512 (half forced) | 2,292 / 948 | No (as above). |
| Sequences per seat | 1,021 / 1,021 | 3,139 / 1,290 | No. |
| Public decision states | 256 | 95 | Weakly. LD4 has more distinct public inputs. |
| Private types per public state (belief dimension) | 4 per seat (simplex dim 3) | up to 216 per seat | No. LD6's belief input is far richer, yet LD6 certified first. |
| Equilibrium-set dimension / representation of a canonical point | large (PDCFR+ vs LP selections differ, §3.4) | not measured | Indirectly, through selection (H4 below). |
| Optimization difficulty: gradient interference (#128: cosine −0.996, 70× norm on 0.39% extra rows) | high at the rare rows | low | Yes as a *symptom*. It is a property of the objective, not the class. |
| **Binding-rare set** B = {(s,d): r_d(s) < ρ, T_d(s) > M_d(s)}, with margin ratios M/T | 172 pairs on 59 public states; ratio min 0.033, median 0.33 | not yet measured | **Proposed predictor** (H1). |

### Why the size measures fail

A function approximator's difficulty is set by the *precision it must hold on the inputs the deployment and the exploiter visit*. It is not set by how many inputs exist. The quantity that matters is:

> the set of inputs where an error of given size changes exploitability, together with the tolerance at each.

Lemma W1 and Proposition H make this exact. On-path states (M = 0) need accuracy proportional to w_exp = c·own. Rare, strictly deterred states need accuracy only up to the relative tolerance M/T, but they need it *on inputs the training distribution barely visits*.

The capacity question therefore splits into two parts:

- **(i) Capacity proper.** Can the class hold the required precision simultaneously on the union of the on-path inputs and the binding-rare inputs?
- **(ii) Coverage and optimization.** Does the objective actually ask for that precision?

LD4's history is dominated by (ii) (§3.5). This is consistent with #128's statement that there was no evidence that a larger width was required.

### Hypothesis H1 (predictor)

Across the ten #145 games, the number of training fits or rescue interventions needed to certify C–E, at fixed architecture, is ordered more nearly by Σ_{(s,d)∈B} (1 − M/T)·[reach < ρ] than by any size measure in the table.

*Falsified if:* a certified-easy game (LD6, LP13, KP13) has a larger binding-rare score than LD4 or Mia. Protocol P1 computes the score exactly, without training.

### Hypothesis H4 (selection)

The minimum certified width is lower for a teacher with larger deterrence margins (a max-margin equilibrium, §3.6) than for a near-zero-margin teacher (an LP vertex). This holds because the set-valued target D_s is larger.

*Falsified if:* matched-budget Phase A–C under two teachers of equal NashConv shows no difference in the window maxima or the minimal width.

---

## 2. Strategic redundancy: gauge, symmetry, factorization, flow — and three levels of sufficiency

### 2.1 Redundancies the network need not represent

**Gauge [P, #146 Lemma B].** The trunk regrets are invariant under q ↦ q + Σ_I λ_I n_I, with n_I = e_par(I) − Σ_a e_Ia. Per information set this removes one degree of freedom: a regret head has |A(I)| outputs with one gauge direction. For LD4 seat 1 at the balanced-shallow frontier, the regret-relevant dimension is 112, against 224 typed values (#146 §6).

**Flow constraints [S].** A behavioural policy has |A(I)| − 1 free parameters per information set. A sequence-form policy head adds nothing beyond that. The flow constraints Ex = e are automatic in behavioural parametrization. They matter only if the network outputs realization weights.

**Factorization [X], from the #128 adapter.** LD4 deals are independent, so the range posterior at a public state factorizes into two 4-type marginals (verified in `ld4_reference.py`, posterior_factors). A dense 4×4 joint input would add 9 redundant dimensions per public state.

**Symmetry.** LD4 has none to exploit:
- the wild face 4 breaks the face permutation symmetry;
- the bid order (quantity, face) is not invariant.

LD6 has no die symmetry either. Symmetry reduction is not a lever here.

**Set-valued targets [P, mechanism].** Off the equilibrium path, the policy is not determined: any point of the deterrence set D_s = {σ_s : Δ_d(σ_s) ≤ M_d(s) ∀d} (§3.2) is equally good.
- D_s is convex in the sequence-form coordinates below s: Δ_d is a maximum of affine functions.
- A point-valued KL toward the teacher's σ_s wastes capacity on an arbitrary member of D_s.
- When M_d(s) = 0 (the LP vertex), D_s shrinks to the first-order-safe directions only.

This is the largest redundancy in LD4 (§3.4). It is also equilibrium-selection-dependent.

### 2.2 Three levels of sufficiency (distinguish them)

**(L) Local regret sufficiency [P, #146 EQ2″].**
- Exact regrets at I (gauge-invariant) determine the regret-matching policy at I.
- An error ε in regrets moves the policy by O(ε/R⁺(I)), where R⁺(I) is the positive regret mass. This is unbounded near kinks (#146 §4: no pointwise accuracy near kinks).
- A head that is sufficient at this level drives the S1 trunk updates correctly (Theorem S1-W's regret terms).

**(R) Recursive propagation.**
- Parent regrets need child frontier values. Errors enter Theorem S1-RS / G5-D as ΣwΓ and D_cum.
- These terms are reach-weighted *with the solver's own weights*, so they are first-order quantities.
- A gauge-reduced head suffices for (R) inside a single re-solve, because the gauge cancels in the regret updates. It does not suffice for safe re-solving (#146 §6).

**(D) Deployment safety. New here.**
- Proposition H shows that what matters at rare states is the **opponent's** margin M_d(s). This is a sum of the opponent's local regret gaps g_J, computed with best-response continuations, along its path into s.
- Each g_J is a within-infoset value difference, so it is gauge-invariant. A gauge-reduced head is therefore *not* disqualified from carrying the margins [P].
- However, the margin involves BR continuations. These coincide with σ's own continuations only on the opponent's support.
- A network that is accurate at level (L) for the acting seat can still be unsafe at level (D). Its policy error below s may exceed the opponent's margin, and that error is invisible to (L) and (R) because those are first-order and reach-weighted.

**Hypothesis H2.** Supervising the **opponent's path regrets** (as margins) gives the network the information needed to keep its rare-state policy inside D_s. Adding margin-preservation as an auxiliary target then reduces C–E rescue interventions at fixed width.

*Falsified if:* on archived LD4 checkpoints (P2), the failed and certified arms do not differ in margin violation at observations 1, 3, 67, 129 and 131.

---

## 3. Rare but exploitable states

### 3.1 Lemma W1: exploiter weights [P]

Let σ* and σ' be behavioural strategies of p. Fix any opponent strategy y. Define:
- V^{σ}(h) as the value of history h when p plays σ and the opponent plays y;
- π' as p's reach under σ'.

The performance-difference identity, applied over p's decision nodes (with y fixed, the game is a single-agent tree with chance), gives

  u(σ', y) − u(σ*, y) = Σ_I π*_p(par I) Σ_{h∈I} c(h) π^y_{−p}(h) ⟨σ'_I − σ*_I, V^{σ'}(h·)⟩.

*Proof.* Swap the roles of σ* and σ'. Telescope along the tree using V^{σ'}(h) = Σ_a σ'(a|I)V^{σ'}(ha). Group histories by information set. Perfect recall makes π_p(h) = π_p(par I) on I. ∎

Since |⟨σ'_I − σ*_I, v⟩| ≤ TV(σ'_I, σ*_I)·(max v − min v) ≤ 2U·TV_I, and π^y_{−p} ≤ 1, we get, for every y,

  |u(σ', y) − u(σ*, y)| ≤ 2U Σ_I w_exp(I) TV_I,  with w_exp(I) = π*_p(par I)·c(I).

Taking the maximum over y gives the same bound for p's exploitability.

**Weights come from the teacher.** w_exp uses the **teacher's** own reach and chance. No opponent reach, and no dependence on the learner.

**Pinsker and Cauchy–Schwarz** (with TV ≤ √(KL/2) in either direction) give

  Δe_p ≤ 2U √(W/2) · √(Σ_I w_exp(I) KL_I),  where W = Σ_I w_exp(I).

**Joint realization weights.** If the loss is weighted by w_real(I) = w_exp(I)·ρ̄_{−p}(I) instead, the same argument needs the constant K = Σ_I w_exp(I)/ρ̄_{−p}(I). Here ρ̄ is the opponent's average reach over I.

**LD4 numbers [X], PDCFR+ teacher.**
- W = 22.9 and K = 2.1e13: an amplification K/W ≈ 9.2e11.
- With the CFR+ teacher, K/W = 2.8e8.
- With the LP vertex, K = ∞: 91 information sets have zero opponent reach but positive own reach.
- The fixture checks the per-infoset form S(I) ≤ 2U·w_exp(I)·(1 − σ_I(a)) at all 512 live information sets for all three teachers. There are no violations, and the maximum ratio is 0.874 (PDCFR+), 0.875 (CFR+) and 1.000 (LP: tight).

W1 is margin-blind and therefore conservative. The next proposition is exact.

### 3.2 Proposition H: nested-hinge law [P]

Fix σ = (σ_p, σ_o) and a public state s where p acts. For each opponent type d, let J_1, …, J_k be the opponent information sets on its path into s, deepest first, and let a_j be the path action at J_j.

Run the opponent best-response DP against σ_p. Then:
- q_j(a) is the resulting sequence value, with best-response continuation;
- g_j = max_a q_j(a) − q_j(a_j) ≥ 0;
- M_d(s) = Σ_j g_j.

Equivalently, M_d(s) is the opponent's BR value minus its best value among plans forced through s. The fixture computes it in exactly that form.

Let σ'_p differ from σ_p only at p's information sets at or below s. Let Δ_d be the resulting change of the opponent's BR continuation value at its path sequence into s. Then, if every Δ_d ≥ 0,

  e_p(σ'_p) − e_p(σ_p) = Σ_d [Δ_d − M_d(s)]₊,

and Δ_d ≤ T_d(s), where T_d(s) is the team bound of the fixture.

*Proof.*
1. **Dice decouple.** The opponent's information sets for different types d lie in disjoint subtrees of its sequence form, so the BR value is a sum over d.
2. **Only the path sequence moves.** p's change touches only histories through s. Within die d, it changes only the q-value of the path sequence σ_d(s), by Δ_d. Below that sequence, the BR is re-optimized; that is the definition of Δ_d.
3. **Deepest path set.** At J_1, the new value is max(q_1(a_1) + Δ_d, max_{a≠a_1} q_1(a)). The change is [Δ_d − g_1]₊ for Δ_d ≥ 0.
4. **Induction up the path.** That change is added to the path sequence of J_2, which yields [[Δ_d − g_1]₊ − g_2]₊ = [Δ_d − g_1 − g_2]₊, because all g ≥ 0. Repeat up to the root.
5. **Forced-DP equivalence.** In the forced DP, J_j's path value is reduced by the forced losses below it. The forced and unforced roots therefore differ by Σ_j g_j, with each g_j measured on unforced values.
6. **Team bound.** T_d bounds Δ_d because the opponent's BR continuation is at most the team maximum on every history. The aggregation uses the same own-reach × chance weights. ∎

**Remarks.**
- The law is **exact** for one subtree.
- For several subtrees whose opponent paths share an ancestor, the margins are a **shared budget**: gains combine before the hinge at the common ancestor. In LD4, observations 1, 3 and 67 share P0's opening bid [0], and the fixture shows identical M_d at those states.
- The general case is just the BR DP. A conservative sufficient condition is to allocate each shared g_j across descendants.

### 3.3 Proposition Q: the reach–margin inequality, and the teacher-quality paradox [P]

For any profile σ with NashConv ε, and any public state s,

  Σ_d r_d(s)·M_d(s) ≤ BR_o(σ_p) − u_o(σ) ≤ ε.

*Proof.*
1. **Die by die.** In die d's subtree, σ_o is a mixture of pure plans. The plans through s have realization r_d(s), and each has value ≤ BR_d − M_d(s). The others have value ≤ BR_d. So u_d ≤ BR_d − r_d·M_d.
2. **Sum over d.** BR_o − u_o is the opponent's gap. It is at most the opponent's gap plus p's gap, which is ε. ∎

**Consequence: the teacher-quality paradox.** If a limiting equilibrium deters s strictly (M_d(s) → M > 0), then r_d(s) ≤ ε/M → 0 as the teacher improves. The realization weight of s therefore vanishes, while the hinge threshold M, and the achievable gain T, stay fixed.

**LD4 [X].**
- PDCFR+ teacher, NashConv 1.97e-6: reach at the observation-1 states ~1.2–2.0e-6.
- CFR+ teacher, NashConv 1.96e-6, with a different averaging: reach ~1.4e-7.
- LP vertex, ε = 0: reach exactly 0.
- Over pairs with M > 0, the Spearman correlation between reach and M is −0.44 (PDCFR+) and −0.50 (CFR+).

### 3.4 LD4 audit [X]

Fixtures:
- `ld4_deterrence_margins.py`;
- `ld4_exploiter_weights.py`;
- `ld4_public_worst.py`.

The units are native payoff and seat exploitability (opponent BR-value gap). Teachers:
- **PDCFR+** (`pdcfr+/final.npz` 1336a305, the C–E teacher, NashConv 1.97e-6);
- **CFR+** (f52e4c62, NashConv 1.96e-6);
- **LP** (`equilibrium.npz` 1e5e3be7, exact).

**Margins at the localized states (observations 1, 3, 67, 129 and 131 of the C README).** Ranges are over the four opponent dice.

| teacher | obs | bids | M_d(s) | T_d(s) | r_d(s) |
|---|---|---|---|---|---|
| PDCFR+ | 1 | [0] | 0.0096–0.0123 | 0.197–0.317 | 1.2–2.0e-6 |
| PDCFR+ | 129 | [1] | 0.0081–0.0160 | 0.196–0.317 | 1.0–2.1e-6 |
| PDCFR+ | 3 | [0,1,2] | 0.0096–0.0123 (shared with obs 1) | 0.015–0.029 | 0.9–2.0e-6 |
| PDCFR+ | 67, 131 | [0,2,3], [1,2,3] | 0.0084–0.0177 | 0.129–0.168 | 0.5–1.9e-6 |
| CFR+ | 1, 129 | | 0.0030–0.0248 | 0.20–0.31 | 1.1–1.7e-7 |
| LP | 1, 129, 67, 131 | | **0** (≤ 3e-17) | 0.06–0.25 | 0 |

**Global counts** (508 non-root, non-forced (s, d) pairs):

| teacher | rare (r < 1e-4) | binding (T > M) | rare and binding | public states | M/T on rare binding: min / median | zero-margin rare |
|---|---|---|---|---|---|---|
| PDCFR+ | 353 | 302 | **172** | 59 | 0.033 / 0.33 | 0 |
| CFR+ | 350 | 323 | 171 | 67 | 0.0099 / 0.32 | 2 |
| LP | 460 | 125 | 111 | 38 | 0 / 0 | 382 |

**Exact witness for Corollary R** (`ld4_public_worst.py`; all 8⁴ pure assignments at the four seat-1 information sets):
- At observation 1 under the PDCFR+ teacher, the worst assignment raises seat 1's exploitability by **0.9375 native**.
- Its realization-weighted KL cost, with the C–E quantal tremble floor 2.324e-4, is **1.16e-5**.
- Observation 129: 0.9375 at cost 1.06e-5.
- CFR+ teacher: the same increase, at cost 1.0–1.1e-6.

**Corollary R [P, with the witness].** Any valid bound of the form Δe ≤ f(realization-weighted KL), with f nondecreasing, must satisfy f(1.2e-5) ≥ 0.94 native on LD4 with this teacher. To certify 1 milli-native through such a bound, the realization-weighted KL would have to be pushed far below the scale at which it controls the rare states at all. With the CFR+ teacher, the same witness costs only 1.1e-6, so the requirement tightens as the teacher improves (Proposition Q).

**First order vs finite deviation [X].**
- At δ = 1e-3, single-infoset deviations at the PDCFR+ rare states have S = 0: the margin absorbs them. Even full pure deviations at *one* information set leave exploitability unchanged there.
- The damage needs coordinated error across the four types at s. That is exactly what an unsupervised network input produces.
- With the PDCFR+ and CFR+ teachers, the top 50 information sets by w_real carry > 99.9999% of the first-order sensitivity Σ S. So realization weighting is the *right* first-order objective, and the *wrong* global one.
- With the LP vertex (zero margins), first-order sensitivity at zero-reach states is large: S = 0.19–0.38 per unit TV at observation 1, where w_real = 0. Realization weighting fails even locally.

### 3.5 Relation to C-lp1 and D-lp4 [E]

**The documented mechanism** (C README):
- C's realization-weighted KL is applied only under teacher ranges.
- Learned and own inputs at the rare states drift.
- The per-state substitution gains of the rejected candidates are 0.30–0.46 milli at observations 1, 3, 67, 129 and 131.

**Reading through the hinge law.**
- The teacher's margins at those states are 8–18 milli. The achievable gains are 15–317 milli.
- A drifting rare-state policy pays nothing until its coordinated error crosses the margin, then pays linearly.
- Five states each leaking a few tenths of a milli sum to about 1.5–2.3 milli. The C-repro failures were 1.99 (seed 0, learned) and 1.015 (seed 42, own).

This is consistency, not proof. The margins that bind are those of the *network's* opponent seat, not the teacher's. Protocol P2 measures them.

**Why each repair works under this reading.**
- **C-lp1** puts the same KL under the learned ranges: the deployed inputs at the rare states gain coverage, so their error stays inside D_s.
- **D-lp4** raises the weight of the learned-context policy term 4×. That is a crude scalar stand-in for a weight ratio which, by §3.3, is ε-dependent and unbounded. Weight 1 sufficed for seed 0 and failed for seed 42 at fit 1. Proposition H predicts that what matters is the TV at s relative to M_d(s)/(own·c), not any fixed multiple of w_real.
- **The #128 Phase A repair** (replacing 972 low-reach policy rows: own-Bayesian 13.349 → 0.472) is the same mechanism at a larger scale.
- **#128's arm C** (local greedy targets, 148 milli) is consistent with the companion fact: a local conditional best response need not lie in D_s. A rare-state target must respect the *opponent's* margin, not optimize p's local value. (This reading is not yet checked against the arm C targets.)

### 3.6 Principled weighting without new hyperparameters

Two rules follow. Both are computed exactly from the frozen teacher in about 1 s on LD4.

**Rule 1 (margin-blind, always sound) [P].** Weight the policy KL by w_exp(I) = c(I)·own_teacher(I), in every deployment context. Then

  Δe ≤ 2U·√(W·L/2).

This needs no opponent reach and no tuning. It is conservative, because it ignores the margins. On LD4 it would demand an over-tight L ≈ 2e-8 for a 1-milli guarantee.

**Rule 2 (margin-normalized, sufficient per subtree) [P].** At a public state s, with every continuation below s at the teacher, Lemma W1 localized gives Δ_d ≤ (2U/16)·Σ_{d_p} own(s, d_p)·TV_{s,d_p}. The hinge is therefore inactive if

  Σ_{d_p} own(s, d_p)·TV_{s,d_p} ≤ 8·min_d M_d(s)/U.

Examples [X]:
- PDCFR+ teacher at observation 1: the tolerance is Σ TV ≤ 0.077, i.e. a mean TV of about 0.019 per type.
- Under the CFR+ teacher: 0.024.

Implementation shape:
- **Loss.** Use a hinge or barrier on the per-state tolerance, normalized by it: Σ_s [Σ own·TV/τ_s − 1]₊.
- **On-path states** (M = 0, τ = 0) fall back to Rule 1.
- **Shared ancestors.** Divide g_j among descendants, conservatively.

The only free quantity is the certification threshold, which is already fixed. This is a *specification*. No recipe is changed here.

**Hypothesis H3.** At fixed width and budget, a Rule 2 (or Rule 1) arm certifies LD4 C–E on both seeds with window maxima no worse than C-lp1 / D-lp4. It does so without the learned-range weight-4 multiplier.

*Falsified if:* a Rule 2 arm fails at fit 1–3 where D-lp4 passes. This needs authorization; it is not run here.

---

## 4. Representation versus optimization: diagnostics, and what each one can prove

**Logical asymmetry [P].** A network N in class 𝒩 that passes the certified gate is a constructive witness that 𝒩 contains a certified point. That is a proof of representability *for that gate*. A failure to find one is never a proof of non-representability: optimization, coverage and budget are all confounded.

Lower bounds on capacity therefore need either:
- an approximation-theoretic argument, such as counting the distinct linear regions needed on the binding inputs; or
- extensive negative evidence under a complete objective.

| Failure class | Diagnostic | Decisive outcome | Status of the conclusion |
|---|---|---|---|
| **Objective coverage gap** | Compute the loss weight at each binding-rare (s, d) against its tolerance τ_s (Rule 2), in every deployment context. Exact, no training. | Weight × tolerance² ≪ loss scale at states where the network violates the margin. | Proof that the objective does not ask for the precision. This was LD4 C. |
| **Representation limit** | (a) Fixed-target fit to convergence: frozen teacher, all contexts covered, Rule 1/2 weights, no moving targets, budget ×8. (b) Distillation from a certified larger network on deployment ∪ binding inputs. | (a)/(b) pass ⇒ representable (proof). Both fail with training loss plateaued above τ on binding inputs while the gradients are non-negligible ⇒ evidence of a limit. | The positive is a proof; the negative is evidence. |
| **Gradient interference** | Per-state gradient cosine between binding-rare rows and the bulk, as in #128 (−0.996). Track it through C. | Persistent cosine ≈ −1 with norm ratio ≫ 1 ⇒ interference. A projected-gradient or Rule 2 hinge control removes it. | Evidence. Mechanistic once the control fixes it. |
| **Equilibrium-selection motion** | Margins and canonical (LSS) targets of successive moving teachers (B, D, E). Measure drift of M_d(s) and the target movement inside D_s. | Target motion ≫ tolerance while D_s is stable ⇒ selection chasing, not error. | Exact, for the teachers. |
| **Budget exhaustion** | Resume-and-continue at matched LR. Paired seeds. Fit-count curves of the window maxima. | Monotone improvement without plateau ⇒ budget. | Evidence. |
| **Kink sensitivity** (#146 §4) | Error at states within distance δ of a regret kink against away from kinks, using the ε-supergradient bound 2ε/δ. | Errors concentrated at kinks ⇒ intrinsic, not capacity. | The bound is proved; the attribution is evidence. |

**Decision rule for Milestone 2 [H].** Classify a rung failure as **representational** only if all of the following hold:
1. the coverage audit shows complete coverage;
2. the fixed-target fit to convergence fails;
3. distillation from the next certified rung fails;
4. the paired seeds agree.

Otherwise the failure is labelled coverage, optimization or budget, as the table indicates.

---

## 5. Capacity campaign design (#145 Milestone 2)

The ROADMAP is sound. Specifically:
- fresh training for the final certificates;
- a geometric ladder followed by boundary refinement;
- the recorded cost axes;
- paired seeds, with extra seeds at the boundary;
- "smallest *empirically certified*", not "minimum".

Recommended additions, in order:

1. **Fix coverage before sweeping width.** At the time of the sweep, use the certified C–E recipe (C-lp1 / D-lp4 lineage), unchanged, as the ROADMAP requires. *Also record* the Rule 2 coverage audit per rung. Otherwise a width sweep under the original realization-only objective measures objective coverage, not capacity.
2. **Per-rung exact descriptors**, alongside the ROADMAP's list. All of them can be computed from checkpoints with existing BR code:
   - the network's own margins M_d(s) at the binding-rare set;
   - the hinge contributions per public state;
   - the gauge-invariant regret error (P_T q error, #146);
   - the error split into near-kink and away-from-kink;
   - the window maxima per context (already recorded).
3. **Controls per boundary rung:**
   - distillation from the next certified rung (diagnostic only, per the ROADMAP);
   - fixed-target fit to convergence;
   - one budget-doubling continuation.
   These three separate the §4 classes.
4. **Preregistration.** Before any run, record the H1 binding-rare score per game (P1) and predict the ordering of boundary widths. This is the cheapest way to learn whether the complexity measure is real.
5. **Selection control (H4).** For LD4 and one easy game, run Phase A–C at two widths under the PDCFR+ teacher and a max-margin equilibrium of equal NashConv (P3 constructs it). This needs authorization.
6. **Report minimum capacity as an interval:** [largest rung that failed after the full §4 decision rule, smallest certified rung]. Never as a point.

Units, the thresholds and the window are unchanged. Nothing here alters an active recipe.

---

## 6. Search compensation

### Setting

Depth-limited re-solving uses the network for:
- frontier values (leaf CFVs, or regrets via H-G);
- a blueprint policy for trunk warm starts and for opponent-range propagation.

Safe re-solving (Burch, Johanson and Bowling, AAAI 2014, pp. 602–608; Moravčík et al., Science 2017; Brown and Sandholm, NeurIPS 2017) adds a gadget. At the re-solve root, the opponent may take its alternative counterfactual value instead of entering. In the language of §3.2, the gadget enforces Δ_d ≤ M_d at the root: the opponent's alternative value *is* the margin. [P: a restatement]

### Consequences

**(a) Rare-state policy error is repairable by search; frontier-value error is not.**
- If the re-solve subgame contains s and the gadget's alternative values are accurate, the re-solved policy below s lands in D_s, regardless of the blueprint's policy there.
- Search compensates *policy* errors at deterred states, provided the *opponent's alternative values* (a value-head quantity on the opponent's path) are accurate within the margin.
- Errors in those values inside the gadget are not compensated. They move the constraint itself.

**(b) Structured error is cheaper than aggregate error.**
- By #146 Lemma B, frontier error along the gauge directions N leaves every trunk regret unchanged. It is free for (R), and for safety it matters only through the per-type levels.
- By the ε-supergradient bound, value error ε produces policy-relevant gradient error ≤ 2ε/δ at distance δ from a kink. Near a kink, it can produce up to the full jump.
- A network with larger RMSE concentrated in gauge directions and away from kinks can therefore serve search *better* than one with smaller isotropic RMSE.

**Hypothesis H5.** At matched inference cost (MACs × leaf evaluations), small network + depth-k re-solve can reach lower exploitability than large network without search. This should hold when:
- the small network's errors are mostly policy error at deterred states (repairable, by (a));
- its value error near kinks is small.

Aggregate KL / RMSE ranks the two configurations wrongly. Gauge-projected regret error plus the margin-violation count ranks them correctly.

*Falsified by P5:* matched-RMSE synthetic injections show no dependence on structure.

**Hypothesis H6.** For LD4, a re-solve horizon that includes the opening bid (the shared steering ancestor of observations 1, 3 and 67) removes the C-type failure mode, even with a policy head trained under the original C recipe. A horizon that starts below it does not.

### Matched-cost comparison

The #145 deliverable is a Pareto frontier of capacity, training cost, inference cost and strategic accuracy, for later matched-cost search. The descriptors of §5.2 are the ones that predict post-search value:
- margin violations;
- gauge-projected error;
- near-kink error.

Aggregate error does not predict it. They should be recorded now, so that the search comparison does not need reruns.

---

## 7. Testable hypotheses (consolidated)

| H | Statement | Falsifier | Cost |
|---|---|---|---|
| H1 | The binding-rare score predicts C–E difficulty better than size. **Update: not supported by P1.** See `docs/directional-strategic-certification.md` §D.1: KP3, KP13 and LP3 score comparably to LD4. | An easy game scores above LD4/Mia (P1). | No training. |
| H2 | Failed and certified LD4 arms differ in margin violations at the localized states. Opponent-path margins as an auxiliary target help. | No difference on archived checkpoints (P2). | Read-only checkpoint evaluation. |
| H3 | Rule 2 / Rule 1 weighting certifies LD4 C–E without the weight-4 multiplier. | A Rule 2 arm fails where D-lp4 passes. | Small training run (**needs authorization**). |
| H4 | A max-margin teacher lowers the minimum certified width. | No difference at matched NashConv. | Exact LP (P3), then training (**authorization**). |
| H5 | Structured error beats isotropic error under search, at matched RMSE. | Exact injection test (P5) shows no structure effect. | No training. |
| H6 | A re-solve horizon covering the steering ancestor repairs C-type failures. | Exact re-solve on archived C-repro policies (P6). | No training. |

## 8. Prioritized protocol

None of these steps touches the active calibration, its recipes or its thresholds. Steps marked *auth* need explicit authorization.

**Coordination.**
- **Claude Code** owns the #145 campaign; nothing here runs in its tree.
- **Codex** is asked only for read-only evaluation where torch checkpoints are needed.
- Results go to this branch.

1. **P1 — margins for all ten games** (no training; CPU minutes).
   - Generalize `ld4_deterrence_margins.py` to the repository's generic tree arrays, i.e. the same DP on generic sequences.
   - Run it on each certified teacher.
   - Output the binding-rare score, M/T quantiles and reach.
   - First check: is LD6's score far below LD4's, as the C README's "no rare-but-exploitable state" suggests?
2. **P2 — network-side margins on archived LD4 checkpoints** (read-only; needs torch).
   - Checkpoints: C-repro (reproduced), C-lp1, D-lp1 seed 42, D-lp4, and the A repair.
   - Measure the hinge contributions per public state, in each deployment context.
   - Tests H2 and the §3.5 reading.
3. **P3 — max-margin equilibrium for LD4** (exact).
   - Maximize the minimum margin min_{(s,d)∈B} M_d(s) over the equilibrium set of p.
   - Each forced BR value is convex in x_p, so an upper bound on it is LP-representable through the sequence-form dual of the forced BR problem.
   - The per-die BR terms and the ratio to T_d need care: the first version fixes the per-die BR values at the teacher's and maximizes the minimum absolute margin.
   - Compare the margin profiles with PDCFR+.
4. **P5 — exact search-compensation injection** (no training).
   - Use LD4 exact re-solving with a gadget at a fixed depth.
   - Inject frontier perturbations of matched RMSE: gauge-only, away-from-kink, near-kink, isotropic.
   - Inject blueprint-policy perturbations: inside D_s, and across the margin.
   - Measure exploitability. Tests H5 and the (a)/(b) claims.
5. **P6 — horizon test** (no training). Re-solve the archived C-repro deployed policies with horizons above and below the opening bid. Tests H6.
6. **P7 — gradient-interference trace** (read-only). Cosine and norm ratio at the binding rows across the C-repro fits.
7. **H3 arm** (*auth*, after 50/50 certification). Rule 2 weighting as a one-factor arm on LD4 C–E, with an LD6 regression control.
8. **Milestone 2 additions** (*auth*, as #145 schedules them): §5 items 1–6.

## 9. What is not claimed

- No claim of a lower bound on NNUE capacity for any game.
- No claim that the network-side margins match the teacher's. P2 is needed for that.
- No claim that Rule 2 trains better. It is a sufficient condition for certification of a fixed policy, not a statement about optimization.
- Proposition H is exact for one subtree. For several subtrees it is the BR DP, and the conservative budget split is only sufficient.
- The LD4 numbers are exact for the stated, hash-pinned teachers, in floating point (HiGHS LPs at default tolerances for the face audit). They are not rational certificates.

## References

- Burch, Johanson and Bowling. Solving imperfect information games using decomposition. AAAI 2014, pp. 602–608.
- Brown and Sandholm. Safe and nested subgame solving for imperfect-information games. NeurIPS 2017.
- Kakade and Langford. Approximately optimal approximate reinforcement learning. ICML 2002 (performance-difference lemma).
- Moravčík et al. DeepStack: expert-level artificial intelligence in heads-up no-limit poker. Science 356, 2017.
- Zinkevich, Johanson, Bowling and Piccione. Regret minimization in games with incomplete information. NIPS 2007.
- Repository: #104, #128, #144, #145, #146, #148.
