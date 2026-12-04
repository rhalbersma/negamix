<!-- SPDX-License-Identifier: BSL-1.0 -->
# Directional strategic certification (v2)

**Scope.** This is draft #150, version 2. It revises the v1 note (`5f1eff5`, which stays in history) after the audit requested on 4 December. The aim is a common mathematical foundation for proposal admission (#149), safe re-solving and selective depth-first Negamix search.

There was no neural training and no manuscript change, and #145 and the L-series were not touched. The fixtures are in `research/certification/`, with the manifest in `MANIFEST.json`; they are tabular (CFR+ teachers, HiGHS LPs), single-threaded, nice 19. A manuscript-ready summary is in `docs/certification-synthesis.md`.

**Labels.**
- **[T]** theorem or proposition, proved here.
- **[S]** sufficient condition, proved sound.
- **[C]** counterexample, exact rationals, asserted in `counterexamples.py`.
- **[X]** exact computation on a pinned fixture.
- **[E]** empirical evidence.
- **[H]** hypothesis, with a falsifier.
- **[O]** open question.

**Notation change.** The infoset-level change written D_K in v1 is **δV_K** here, to avoid a clash with the D/D_cum terms of the S1-RS ledger.

## v1 → v2 corrections

| v1 claim | v2 status |
|---|---|
| "The evaluator-free movement bound is never weaker than W1." | **False** for the v1 sum-form bound [X]: its root value exceeds W1 in 19/19 LD4 candidates, by 2.8–6.8×. **True** for the new max-form bound S̃ [T]: S̃ ≤ W1 at every frontier (§1.1). |
| "S_K equals the sum over K's actions of (\|δq\| + children)." | **Wrong.** Terminal changes can cancel inside the pooled δq(s). The correct form is S_K = Σ_a [m(K,a) + Σ children] with m ≥ \|δq\|. Consistency survives as an inequality (§1.2). |
| "Evaluator-free" suggested "cheap". | **Qualified.** S and S̃ traverse every terminal below K, which costs as much as computing the exact difference. The new local bound L_K is incremental: O(changed rows × ancestor depth) (§1.3). |
| "A frontier information set is a per-type CBV at a PBS." | Holds only under the assumptions P1–P5 (§1.4). |
| "A deterministic evaluator's difference error is at most its Lipschitz constant × ‖Δρ‖." | **False** [C] CE-6. What is needed is a *certified Lipschitz bound on the residual*, and an input that encodes the continuation (§2). |
| "t* is a property of the game." | **Qualified.** t* is a property of (game, margin family P, weighting, face X*_p), and v1 used a teacher-selected P. For LD4 seat 1 the game-invariant family P* coincides with that set (243 pairs), so the v1 value 0.02679 stands for (P*, absolute weighting) (§6). |
| Influence × width "up to 7.3× fewer expansions" was given without any suboptimality example. | The data stand. Greedy is **not optimal**: [C] GCE-1 to GCE-3 (§3.6). |
| Units. | All v1 tables are **one-seat** exploitability changes in native units. Under a half-NashConv gate, a single-seat change contributes Δe_p/2 (§1.5). |

---

## 0. Setting and the core theorem (unchanged in substance)

**Setting.**
- The game is two-player zero-sum with perfect recall.
- p is the certified seat; o = 1 − p is the exploiter.
- x and x′ are p's anchor and candidate sequence-form strategies.
- q(x) is o's chance-weighted sequence-value vector, and δq = q(x′) − q(x). δq is exact and linear in x′ − x.
- The anchor best-response DP gives:
  - Q(s), the accumulated sequence values;
  - V_J = max_a Q(J,a), the information-set values;
  - g(J,a) = V_J − Q(J,a) ≥ 0, the **gaps**.

**Theorem A (signed difference recursion) [T].** Define

  δQ(s) = δq(s) + Σ_{K∈ch(s)} δV_K,  δV_J = max_a [δQ(J,a) − g(J,a)].

Then V′_J = V_J + δV_J, and δQ(∅) = BR_o(x′) − BR_o(x) = Δe_p.

The proof is the v1 induction.

**Proposition A′ (plan form) [T].** Let 𝒫 be the exploiter's pure plans. For each plan P, let G_P = Σ_{(J,a)∈P} g(J,a) be its total gap, i.e. its BR-continuation regret against the anchor. Then

  Δe_p = max_{P∈𝒫} [δq(P) − G_P],

where δq(P) = Σ_{s∈P} δq(s).

With a frontier F and bounds β_K on δV_K, the certificate is

  R(β) = max_{P∈𝒫_T} [δq(P) − G_P + Σ_{K∈F∩P} β_K],

with 𝒫_T the trunk plans; "K ∈ P" means that P reaches K.

*Proof.*
- **Unrolling.** At every reached exploiter information set the recursion takes a max over actions of sums over coexisting children. Unrolled, that is a max over pure plans of sums.
- **Per-plan identity.** Complete P by the anchor's best continuation. For any such plan, q′(P) − q(P) − G_P = q′(P) − Q(∅).
- **Conclusion.** Q′(∅) = max_P q′(P), so the max over plans of δq(P) − G_P equals Q′(∅) − Q(∅) = Δe_p. ∎

**Strategic reading.** The candidate deteriorates p by the largest amount, over exploiter plans, by which a plan's gain exceeds what that plan cost the exploiter against the anchor. Sections 3 and 4 build on this form.

---

## 1. Audit of the certificate theorems

### 1.1 Movement bounds versus W1 [T] + [X]

Let

  m(s) = Σ_{z: last exploiter sequence s} c(z)·|π′_p(z) − π_p(z)|·|u(z)|,

with the absolute value taken per terminal, so that |δq(s)| ≤ m(s). Define:
- the **sum form** (v1): S_K = Σ of m over all sequences below K;
- the **max form** (v2): S̃_K = max over exploiter plans below K of ⟨y, m⟩, i.e. a max-DP of m.

**Proposition 1.1 [T].**
- (a) |δV_K| ≤ S̃_K ≤ S_K.
- (b) S̃ is recursion-consistent: S̃_K ≥ max_a [δq(K,a) + Σ_ch S̃ − g(K,a)].
- (c) At the root frontier, and therefore, by (b) and monotone tightening, at **every** frontier, the S̃-certificate is ≤ max_y ⟨y, m⟩ ≤ W1 = 2U Σ_I π_p(par I)·c(I)·TV_I.

*Proof.*
- (a) |δV_K| ≤ max over plans below K of |⟨y, δq⟩| ≤ ⟨y, m⟩.
- (b) S̃_K = max_a [m(K,a) + Σ S̃_ch] ≥ max_a [|δq(K,a)| + Σ S̃_ch], which is ≥ the right-hand side because g ≥ 0.
- (c) Fix a plan y and telescope π′_p(z) − π_p(z) over p's information sets on the path to z, with the anchor as prefix and the candidate as suffix.
  - The term at I is π_p(par I)·|Δσ_I(a)|·π′_p(rest).
  - Summing c·π^y·π′(rest) over the terminals below (I,a) gives at most c(I). ∎

The sum form is **not** dominated by W1, because it sums over all exploiter continuations instead of maximizing over plans.

**LD4 [X]** (`ld4_movement_audit.py`, 19 candidates; all assertions pass):
- The root sum form exceeds W1 in **19/19** candidates, by 2.8–6.8×.
- S̃ ≤ W1 always. On dense noise it is 2–7× tighter; for example, seat 1 at ε = 1e-3 gives S̃ = 2.53 milli against W1 = 18.4.
- S̃ = W1 on the single-public-state rare deviation, where W1 is already tight.
- The v1 depth-k "movement" columns used the sum form. They are still sound upper bounds, but looser than v1 stated.

### 1.2 Consistency proof (corrected) [T]

The correct identities are

  S_K = Σ_a [m(K,a) + Σ_ch S_ch],  S̃_K = max_a [m(K,a) + Σ_ch S̃_ch],

with m ≥ |δq| (inequality, not equality). Both are recursion-consistent by the chain in 1.1(b). Consistency of S̃ is asserted at every information set for all 19 candidates.

### 1.3 Evaluator-free is not cheap; a local bound [T] + [X]

**Cost of S and S̃.** Computing m needs every terminal below K and the candidate's realization there. That is the same traversal that computes δq exactly. Given an anchor DP (a one-off per anchor), the **exact** recursion costs the same. So on tabular games S and S̃ are evaluator-free but not cheaper than being exact; they pay off only where exact descendants are unavailable.

**Proposition 1.3 (local, incremental bound) [T].**

  |δV_K| ≤ S̃_K ≤ L_K := U [ Σ_{h∈K} c(h)·|π′_p(h) − π_p(h)| + Σ_{I below K} π_p(par I)·c_K(I)·2TV_I ],

where c_K(I) is the chance mass of the histories of I that lie below K.

*Proof.* Let h be the entry history into K. Split

  π′(z) − π(z) = (π′(h) − π(h))·π′(rest) + π(h)·(π′(rest) − π(rest)).

The first term sums to the range movement into K. Telescope the second as in 1.1(c). ∎

**Incremental maintenance.**
- **Precomputed per anchor:** the weights π_p(par I)·c_K(I).
- **Range term:** the range movement at K's histories.
- **Row term:** only the changed rows enter. Each changed row updates the ancestors K of its histories, at cost O(changed rows × exploiter depth).

**LD4 [X].**
- The rare-state candidate changes 4 rows: 16 ancestor updates, against 4,080 terminals.
- Dense noise changes 256 rows: 1,792–2,304 updates.
- At the root, L = W1 exactly: L is W1, localized.

L is not proved recursion-consistent. Use it through intersection, min(β_K, L_K, S̃_K where available), which preserves both soundness and monotonicity.

### 1.4 When a frontier information set is a per-type CBV at a public belief state [T]

The identification δV_K = CBV′_d(β′) − CBV_d(β) requires all of the following.

- **P1.** Perfect recall; two-player zero-sum.
- **P2 (public alignment).** There is a public partition such that every exploiter information set K lies in a single public state s, and K is exactly the set of histories in s with exploiter private observation sequence d, its *type*.
  - This holds in factored-observation games with public actions: LD4, Kuhn, Leduc.
  - It fails when hidden actions make an information set straddle public states. The frontier object must then be the information set itself. Theorem A still applies, but a single-PBS value head does not.
- **P3 (counterfactual units).** The CBV:
  - includes chance, joint over the hidden types (possibly correlated, e.g. cards drawn without replacement);
  - includes p's reach;
  - excludes the exploiter's reach.
  A head that predicts normalized per-type values must be scaled by the type's counterfactual mass Σ_t c(t,d)·π_p(t).
- **P4 (continuation).** CBV_d is a best response to **p's actual continuation below s**, i.e. the deployed network policy or a re-solve. It is not the equilibrium continuation unless that is what is deployed.
- **P5 (coupling).** CBV_d is a function of the whole range vector ρ_p. It is convex and positively homogeneous, a max of linear functions over exploiter plans, and it is **not** separable per p-type (B.3, CE-5).

### 1.5 Units, half-NashConv and simultaneous two-seat proposals [T] + [X]

**Proposition 1.5.** In two-player zero-sum games, NashConv(x₀, x₁) = BR₁(x₀) + BR₀(x₁). Each term depends on one seat only. Hence, for **simultaneous** proposals,

  ΔNashConv = Δe₀ + Δe₁ exactly,  Δ(half-NashConv) = ½(Δe₀ + Δe₁),

with no interaction term. The signed recursion runs per seat with that seat's anchor gaps, and keeps its meaning: how much more the opponent can exploit seat p. This is asserted on LD4 for joint noise at ε = 1e-3 and 1e-2.

**Qualifications.**
- **Profile-dependent rows.** If deployed rows depend on the other seat's candidate, apply the proposition to the realized deployed rows.
- **Matching the gate metric.** The certified quantity must match the gate metric.
  - A single-seat change contributes Δe_p/2 to half-NashConv.
  - The v1 and #150 tables are one-seat values. Comparing them with #149's half-NashConv thresholds requires halving, as #149 already does for W1.
- **An unverified #150 statement.** #150 said that five rare states each leaking 0.30–0.46 milli add up to the observed 1–2 milli failure. That mixes README context scores, whose metric I have not verified, with one-seat units. **It is unverified.**

---

## 2. Neural frontier error semantics

### 2.1 What is sound [T]

Let lo_K ≤ δV_K ≤ hi_K for each frontier node, and g_lo ≤ g ≤ g_hi on the trunk. The recursion is nondecreasing in β and nonincreasing in g. Therefore

  R(lo, g_hi) ≤ Δe_p ≤ R(hi, g_lo).

Sound intervals may be **intersected**. An empty intersection proves that some source was unsound: that is a diagnostic, never a certificate.

| source | interval for δV_K | sound when |
|---|---|---|
| Independent endpoint intervals | CBV ∈ [a, b] and CBV′ ∈ [a′, b′] give δV ∈ [a′ − b, b′ − a] | Each endpoint interval is certified. There is no cancellation: the widths add. |
| Correlated endpoint errors | [f̂′ − f̂ − η, f̂′ − f̂ + η] | \|e′ − e\| ≤ η is certified for the **residual** e = f̂ − f. |
| Certified residual Lipschitz bound | η = L_e·‖Δinput‖ | L_e bounds the Lipschitz constant of the residual, not of f̂. Lip(f̂) + Lip(f), with Lip(f̂) certified (for example by weight-norm or interval propagation), suffices. The input must encode the continuation: if the continuation changes while ρ is unchanged, a ρ-only bound covers nothing. |
| Exact structural movement | \|δV_K\| ≤ S̃_K ≤ L_K | Always (§1). |
| Empirically calibrated uncertainty (held-out, conformal) | — | **Not a certificate.** Coverage is marginal and probabilistic; a union over many frontier nodes needs an explicit risk budget; and a candidate-induced shift at rare-state inputs is exactly the failure mode. It may set search **priority**, or support an explicitly probabilistic admission rule. |

**CE-6 [C].** A constant evaluator is deterministic and has Lipschitz constant 0. It predicts δV = 0 while the true δV is 1. A certified residual bound L_e = 1 gives the sound interval [−1, 1].

**Proposition 2.1 (sufficient condition) [S].** The directional certificate is sound if:
- trunk δq is exact;
- trunk gaps are exact or lower-bounded;
- every frontier endpoint hi_K (and lo_K) **independently encloses the same counterfactual quantity δV_K**.

**Contract (corrects v1 §D.3).** Soundness is per source: every endpoint that is used must be independently valid. Intersection with S̃_K or L_K is optional. It can only tighten a bound, and it can never repair an unsound evaluator endpoint. S̃_K and L_K are always-available fallbacks, not mandatory terms.

### 2.2 What a neural head would have to output [T]

| representation | what it gives | enough to certify? |
|---|---|---|
| Counterfactual values (CFV) of p's types under a profile (#144 q_σ) | p's regret signals (S1) | **No.** These are values for p, not exploiter best-response values. |
| Equilibrium CFVs of the exploiter's types | Equal the CBV only on exploiter types in the support of an equilibrium continuation, and only when p deploys the equilibrium continuation | **No, off support.** There CBV ≥ CFV, and the levels depend on the selection (#144 LSS, z_J). |
| **CBVs of exploiter types against p's deployed continuation**, with certified intervals or residual bounds | Frontier objects β, absolute or directional | **Yes**, under P1–P5 and §2.1. |
| Regret-only, gauge-reduced (H-G, P_T q) | Within-information-set differences | **Not for frontier objects**: the levels are lost (#146 §6). The exploiter's within-set *BR-continuation* differences are exactly the trunk gaps g, so a BR-regret head could supply g_lo. Equilibrium regrets differ off support and are not gaps. |

An ordinary value-head prediction is **not** a certified CBV interval, and nothing here assumes one.

---

## 3. Influence, reductions and re-search

### 3.1 Active plans, ties and the benefit bound [T]

By A′, R(β) = max_{P∈𝒫_T} [c_P + ⟨1_P, β⟩]. Let A(β) be the set of active (maximizing) plans. Then ∂R(β) = conv{1_P : P ∈ A(β)}; v1's influence was 1_P for a single active P.

**Proposition 3.1.** For β′ ≤ β,

  R(β) − R(β′) ≤ min_{P∈A(β)} Σ_{K∈P} (β_K − β′_K).

*Proof.* For each active P, R(β′) ≥ c_P + ⟨1_P, β′⟩ = R(β) − ⟨1_P, β − β′⟩. ∎

**Ties.** A reduction of R must hit every active plan. The tie-aware single-node influence is min_{P∈A} 1[K ∈ P], which is 0 when the tied plans avoid K (GCE-2).

### 3.2 Deferral versus permanent pruning [T]

**Zero influence is deferral, not pruning.** If K lies in no active plan, resolving K cannot lower R *at the current bounds*. It may matter later.

**Reactivation.** Define K's **certificate slack**

  σ_K = R(β) − max_{P∋K} [c_P + ⟨1_P, β⟩] ≥ 0.

K becomes active exactly when tightening elsewhere lowers R by σ_K. In GCE-3, K's possible reduction is 0 before a sibling's bound drops and −1/4 after. σ_K is computed by the recursion with K's chain forced, the same structure as a steering margin (#150 Proposition H). Certificate slack is a margin in the certificate's own recursion.

**Permanent pruning for a decision.** "R ≤ τ" requires c_P + ⟨1_P, β⟩ ≤ τ for every plan P. Bounds only shrink under intersection. So once

  max_{P∋K} [c_P + ⟨1_P, β^hi⟩] ≤ τ,

K is **permanently irrelevant** to this decision, until the anchor (the gaps and δq) or τ changes.

**Re-search triggers.**
- **Active-plan change.** A bound update changes the active plan; influences change only on the affected chains.
- **Empty intersection.** An evaluator proved unsound: restart from sound sources.
- **Re-anchoring.** New gaps: recompute everything.

### 3.3 Cost and admissible improvement bounds [S]

**Expansion priority.** Expand by ι_K·w_K/cost_K, where w_K = hi_K − lo_K.

**What any expansion set S can achieve.**

  R_hi − R_hi′ ≤ min_{P∈A} Σ_{K∈S∩P} w_K ≤ R_hi − R_lo.

**Fail-fast.** If R_lo > τ, the candidate is certifiably bad.

**Proposition 3.3 (the two endpoints behave asymmetrically) [T].** R(β) = max_P [c_P + ⟨1_P, β⟩] is convex.
- **Decreasing inputs (upper endpoint).** A supporting hyperplane at an active plan bounds the *decrease* of R. This is Proposition 3.1, and it is first-order admissible.
- **Increasing inputs (lower endpoint, refutation).** A supporting hyperplane only bounds the *increase* from below, R(β′) − R(β) ≥ ⟨1_P, β′ − β⟩ for an active P. A previously inactive plan can switch in.
- **An admissible upper bound on the increase still exists:**

  R(β′) − R(β) ≤ max_{P∈𝒫_T} Σ_{K∈P} (β′_K − β_K)⁺.

  It is the **margin-blind** recursion (all gaps set to 0) applied to the increments. *Proof:* max is subadditive, max_P (a_P + b_P) ≤ max_P a_P + max_P b_P. ∎
- **Consequence for refutation.** Allocation aimed at raising R_lo above τ can use this bound as an admissible priority. Influence × width at the *active* plans is only a proxy. This matches the #149 prototype's practice of using influence × width as an allocation proxy and never the exact observer.

**Optimality is not claimed.** In GCE-1, greedy needs 3 expansions where 2 suffice. Its first-order benefit is optimistic about a wide node whose true value lies near its upper bound.

### 3.4 Windows and local cutoffs, respecting information-set coupling [T]

Certification is a null-window test. Prove δV_J ≤ b_J as follows.

- **At an exploiter information set J.** *Every* action must satisfy δQ(J,a) ≤ b_J + g(J,a). This is an AND over actions, and each window is **widened by its gap**.
- **At a sequence s.** Coexisting children share the window. Child K gets b_J + g(J,a) − δq(s) − Σ_{K′≠K} hi_{K′}.

**Cutoffs.**
- *Success:* Σ hi ≤ window.
- *Refutation:* Σ lo > window, computed with the siblings' lower bounds.

These are Star1-style cutoffs at sum nodes (Ballard 1983). Windows are assigned per **exploiter information set**: every hidden history of J shares J's window. Splitting J loses soundness or tightness (CE-1).

### 3.5 Search skeleton and its perfect-information limit [T] + qualifications

```
certify(anchor gaps g, trunk δq, frontier F with [lo, hi], threshold τ):
  loop:
    R_hi, R_lo, active plans  ← recursion (A′) on F
    if R_hi ≤ τ: return ACCEPT          ;  if R_lo > τ: return REJECT
    prune K ∈ F with max_{P∋K} upper ≤ τ          (permanent for this τ and anchor)
    choose K ∈ F with ι_K > 0 maximizing ι_K w_K / cost_K   (heuristic)
    expand K: exact δq on K's segment; children → F with [lo, hi] = ∩ sound sources
    update windows along K's chain (Star1-style); recompute influences on changed chains
```

**Perfect-information limit.**
- With no hidden information for p, exploiter information sets are single histories.
- **p fixed** (certification): sum nodes are expectations over chance and p's candidate, so the skeleton is best-first **expectimax with bounded leaves**, in the spirit of Star1 and B*.
- **p also searching** (minimizing per history): p's nodes become OR nodes for "≤ τ", and the skeleton reduces to **null-window alpha–beta / bounded minimax**.

**Qualification for imperfect information.** p chooses per p information set, coupled across histories and exploiter information sets, so there is no per-node OR for p. p's optimization must be a re-solve (LP or CFR) at roots, certified by §4. The skeleton covers the exploiter side exactly, and p's side only as a fixed policy.

### 3.6 Information-sensitive extensions versus surprise and suspense [T] + [H]

**Certificate uncertainty** at K is ι_K·w_K. It depends on the evaluator's epistemic width and on the active-plan structure (margins, the exploiter's information). Bayesian surprise and ex-ante suspense (Ely, Frankel and Kamenica 2015) are properties of the belief process under a profile. **They are not equivalent**, in either direction:

- **Suspense without strategic uncertainty.** A pending chance reveal with large belief variance contributes nothing to certification when it sits below gap-dominated plans (ι = 0) or is evaluated exactly (w = 0).
- **Strategic uncertainty without suspense.** With frozen beliefs (a deterministic public continuation), an uncertified evaluator interval at an active exploiter information set still has ι·w > 0.

**H-C3 [H].** Evaluator residuals grow where per-type CBVs vary steeply with ρ, which is where suspense is high. Suspense may then serve as a *prior* for w, never as a substitute for ι.
*Falsifier:* suspense does not predict residual size on P5 injections or on archived evaluators.

**Greedy counterexamples [C].**
- **GCE-1.** Greedy is suboptimal: 3 expansions where 2 suffice.
- **GCE-2.** Tie-aware single-node influence is 0 for both tied nodes, yet the pair certifies. Selection needs set-wise or arbitrary-subgradient influence.
- **GCE-3.** A node becomes reactivated, so zero influence cannot be pruning.

On LD4 (v1 data, unchanged) [X], influence × width was never worse than the alternatives, and up to 7.3× better, across 19 candidates.

---

## 4. Safe re-solving

### 4.1 The exact joint condition [T]

Let p replace its continuation below public-subgame roots whose exploiter frontier information sets are K ∈ ℛ, with the trunk unchanged (δq = 0 on trunk sequences).

**Theorem 4.1.**

  Δe_p = max_{P∈𝒫_T} [Σ_{K∈ℛ∩P} δV_K − G_P].

The re-solve is no worse than the anchor iff, for every trunk exploiter plan P,

  Σ_{K∈ℛ∩P} δV_K ≤ G_P,

and it stays within a budget ε iff every left side is at most G_P + ε.

**Shared versus mutually exclusive.**
- Roots that one plan reaches **together** (through chance or p's branching) add on the left.
- Roots on **alternative** exploiter actions belong to different plans.
- For a single path, G_P is the steering margin M of #150 Proposition H.
- CE-3 is #149's shared margin.

### 4.2 Relation to existing methods

These are stated as sufficient conditions, and no novelty is claimed.

| method | condition it enforces | relation to 4.1 |
|---|---|---|
| Safe re-solving (Burch, Johanson and Bowling 2014; DeepStack, Moravčík et al. 2017) | δV_K ≤ 0 for every root type (CBV gadget) | Sufficient, since G_P ≥ 0. Composes without coordination (§4.3). |
| Max-margin subgame refinement (Moravčík et al., AAAI 2016) | maximize min_K (−δV_K) | Sufficient when the optimum is ≥ 0, which is always feasible (the blueprint itself). |
| Reach subgame solving, gifts (Brown and Sandholm, NeurIPS 2017) | δV_K ≤ allotted gift, from the exploiter's earlier regrets | 4.1 is the exact joint feasible set for a fixed blueprint with exact gaps. **The paper's precise gift-sharing rule has not been checked against 4.1**, so no claim beyond "4.1 characterizes joint safety" is made until it is. |
| Nested / continual re-solving | repeated application at deeper roots | §4.3 |

### 4.3 Repetition, re-anchoring and composition [T] + [C]

**Theorem 4.3 (telescoping).** Let x⁽ᵏ⁾ re-solve below roots ℛ_k, with its certificate computed using the gaps of x⁽ᵏ⁻¹⁾ (**re-anchoring**). If R⁽ᵏ⁾ ≤ b_k for every step, then

  e(x⁽ⁿ⁾) ≤ e(x⁽⁰⁾) + Σ b_k.

**CE-7 [C]: reusing the blueprint's gaps double-spends margins.** Take two successive re-solves. Each consumes the blueprint's full margin M, and each is certified "≤ 0 against the blueprint's gaps". The total increase is still M > 0. After the first step, the gap along that path is 0, and the second step must be certified against that.

**Online deployment.**
- Re-solving defines the strategy at every public state that *could* be reached, and the exploiter chooses where to go. Safety therefore needs 4.1 jointly over all roots at a given depth.
- Per-root ordinary safety (b = 0) composes without coordination.
- Gifts need an allocation **fixed by the anchor alone** that satisfies every plan inequality. Dividing each gap g(J,a) among the coexisting roots below it is one sufficient rule [S].

**Approximate frontier CBVs.** Use hi_K from §2 together with g_lo; the certificate stays sound.

### 4.4 Relation to the S1-RS ledger [S]

The ledger W·NC ≤ R₀ + R₁ + ΣwΓ + D_cum + W·E bounds the NashConv of S1's deployed profile *a priori*. Its D_cum is the completion defect, which is unrelated to δV. The directional certificate is an *a-posteriori* change bound, and the two compose additively:

  NC(after the certified changes) ≤ ledger bound(anchor) + Σ_k (certified Δe of the seat changed at step k).

Evaluator error enters through the δV intervals of §2, not through E. No deeper integration is claimed.

---

## 5. P2: network-side strategic sensitivity

P1's negative result for #150 H1 is preserved (v1 §D.1, `results/p1_margins.json`).

**H-P2 [H].** Learning difficulty depends on the *interaction* between the network's actual error structure (localization, coordination, context) and the game's strategic sensitivity (margins, shared budgets), not on either alone.

**Analyzer: `p2_sensitivity.py`.** It is implemented for LD4. It consumes exports, so no torch is needed. For each checkpoint, context and seat it reports:
- the exact signed one-seat change and the half-NashConv change;
- W1, the own-reach-weighted TV, and the realization-weighted TV (the occupancy-merit proxy);
- the teacher-only rare-row count;
- the standalone change of each public state, plus a **coordination** term: the joint change minus the sum of the standalones;
- trunk-gap **consumption**: switches (δQ > g), and **shared-margin violations**, where every coexisting child is within the gap but their sum is not. Only gaps above 1e-5 count; smaller gaps are teacher noise on the support.

**Successful controls [X]** (`results/p2_teacher_snapshots.json`). The archived PDCFR+ snapshots, each scored against the final teacher:

| snapshot | half-NC change | seat 0: exact / W1 | seat 1: exact / W1 | seat-1 max gap consumption | shared violations |
|---|---|---|---|---|---|
| 1e-3 | 9.19e-4 | 1.29e-3 / 1.03e-2 | 5.49e-4 / 2.01e-2 | 4.36 (2 switches) | 0 |
| 1e-4 | 9.57e-5 | 1.05e-4 / 7.0e-4 | 8.66e-5 / 1.96e-3 | 0.34 | 0 |
| 1e-5 | 8.87e-6 | 1.41e-5 / 1.13e-4 | 3.61e-6 / 1.93e-4 | 0.04 | 0 |
| 1e-6 (identical to final) | 0 | 0 | 0 | 0 | 0 |

**First network-side residuals [E].** These were measured by the maintainer in #149 (comment 7415554775) on three archived #128 LD4 neural checkpoints. They are reported here, not reproduced.
- The profile-value head misses some pooled exploiter CBVs by about **0.016 native**, even under teacher inputs.
- After the own-range repair, the seed-0 own-context maximum CBV error is still about **0.0176**.
- These residuals are of the same order as the LD4 rare-state deterrence margins (8–18 milli). So without residual bounds, a value head of this accuracy could not certify deterrence there.
- They are calibration data, not certified bounds (§2.1).

**What the controls show.**
- On real archived policies, W1 overstates the exact change by 7–53×.
- Realization-weighted TV happened to exceed the exact change on these snapshots. It carries no guarantee: #150 §3.4 gives a witness where a realization-weighted loss of 1.2e-5 accompanies an exploitability increase of 0.94.
- Seat 1's deterioration is localized at the high-reach public state [2], with coordination ≈ 0.

### 5.1 Export request to Codex

This is read-only checkpoint evaluation; no training.

**Format.** One npz per checkpoint, containing:
- `groups`: the generic row order, rows × 2;
- one `(rows × A)` array of deployed behavioural rows per context (`teacher`, `own`, `learned`);
- `label`.

LP3, LP13, LD6 and Mia need a generic export keyed by `(seat, public tuple, private)`, matching `efg.py`. I will extend the analyzer once those exist.

**Checkpoints.**
- **LD4:**
  - the B parents;
  - the C-repro rejected candidates (regenerated deterministically);
  - C-lp1 certified, both seeds;
  - D-lp1 seed 42 rejected;
  - D-lp4 and E-lp4 certified.
- **LP3, LP13, LD6:** certified C–E endpoints, as successful controls.
- **Mia:** the Phase A failure, plus any accepted candidate.

**Pre-registered tests.**
- (a) Rejected fits show switches or shared-margin violations at the rare states (observations 1, 3, 67, 129, 131), in the own or learned contexts. Certified fits do not.
- (b) The exact signed change ranks gate outcomes better than W1, occupancy merit and teacher-only rare counts.
- (c) Coordination is large in rejected fits.

*Falsifier for H-P2:* certified and rejected checkpoints do not differ on (a) or (c).

---

## 6. Maximum-margin equilibrium selection (refined)

### 6.1 Specification [T]

A margin program is specified by:
- **the face** X*_p, seat p's equilibrium set in realization space;
- **the family** P of exploiter path sequences into p's decision public states;
- **the margins** M_τ(x) = u_o(x, y*) − F_τ(x), concave on X*_p (v1 Proposition D);
- **the weighting:**
  - absolute: M_τ ≥ t;
  - relative: M_τ ≥ t·m_τ, with m_τ = max over X*_p of M_τ;
  - or sum.

**The game-invariant family** is P* = {τ : m_τ > 0}, the strictly deterrable steering paths. t*(P*, weighting) is an invariant of (game, seat, weighting). For a teacher-selected P it is **not** invariant.

**LD4, seat 1 [X]** (`ld4_margin_selection.py`; 256 single-copy LPs, then the joint LPs):
- |P*| = 243, which coincides with the PDCFR+ teacher's strict set: no teacher pair lies outside it.
- m_τ ranges over [1/16, 5/16], median 1/8.

| selection on P* | t | min margin | min relative | zero margins | reached rows (pure) | mean row TV to teacher |
|---|---|---|---|---|---|---|
| PDCFR+ teacher (κ = 0 projection, L1 distance 2.7e-5) | — | 0.00815 | 0.053 | 0 | 224 (125) | 0 |
| max-min, absolute | 0.02679 | 0.02679 | 0.086 | 0 | 92 (65) | 0.210 |
| max-min, relative | 0.1738 | 0.01086 | 0.174 | 0 | 172 (102) | 0.206 |
| max-sum (LSS L1 form, unit weights) | — | 0 | 0 | **113** | 84 (71) | 0.270 |
| lexicographic: absolute max-min, then L1-proximal to the teacher | — | 0.02679 | 0.086 | 0 | 173 (116) | 0.155 |

**Proximal margin-constrained curve.** Minimize ‖x − x_teacher‖₁ subject to M_τ ≥ κ·t_rel*·m_τ:

| κ | L1 distance | min margin | min relative | reached (pure) | mean row TV |
|---|---|---|---|---|---|
| 0 and 0.25 | 2.7e-5 | 0.00815 | 0.053 | 224 (125) | 6–8e-8 |
| 0.5 | 0.63 | 0.00814 | 0.087 | 224 (124) | 0.011 |
| 0.75 | 4.23 | 0.0122 | 0.130 | 194 (108) | 0.031 |
| 1.0 | 20.2 | 0.0148 | 0.174 | 181 (98) | 0.079 |

**Reading.**
- Up to κ = 0.5, the proximal selection keeps the teacher's support, at about 1% row TV, while lifting the worst relative margin by 65%. Beyond that, support erodes.
- The lexicographic max-min → proximal selection recovers much of the support the absolute max-min vertex loses (92 → 173 reached rows), at the same t*.

### 6.2 Continuity, stability and compatibility

**Theorem 6.1 [T].** For κ ∈ [0, 1], let

  C_κ = {x ∈ X*_p : M_τ(x) ≥ κ·t_rel*·m_τ for all τ ∈ P*}.

C_κ is a nonempty compact convex polytope: the projection of a polyhedron in (x, duals). Consequently:
- **(a) Euclidean proximal selection is stable in its anchor.** Π_κ(a) = argmin_{C_κ} ‖x − a‖₂ is unique and **1-Lipschitz in the anchor a**, since it is a projection onto a closed convex set.
- **(b) Continuity in κ.** κ ↦ C_κ is a right-hand-side perturbation of a fixed polyhedral system, so it is Lipschitz in the Hausdorff metric on its domain (Walkup and Wets 1969). Π_κ(a) is then continuous in κ; no rate is claimed.
- **(c) The L1 (LP) form can fail both.** It may be non-unique and discontinuous in a. For example, the L1 projection of the origin onto {x₁ + x₂ = 1} is a whole segment.

**Anchor stability, data for (c) [X].** These are LP-proximal selections at κ = 0.5, anchored at the PDCFR+ snapshots:

| anchors | anchor L1 distance | selection L1 distance | ratio |
|---|---|---|---|
| 1e-5 vs final | 0.0028 | 0.206 | **72×** |
| 1e-4 vs final | 0.029 | 0.396 | 14× |
| 1e-4 vs 1e-5 | 0.027 | 0.273 | 10× |
| 1e-3 vs final | 0.299 | 0.505 | 1.7× |

The L1 selections move far more than their anchors: tiny teacher changes switch the LP vertex. This confirms that **the L2 QP is required** for a stable proximal target. That QP was not run here: no QP solver is available in this environment, and installing one was refused. It is a small request for Codex.

**Behavioural continuity [T].**
- Continuity in realization space gives continuity of behavioural rows only at information sets whose own reach is bounded away from 0.
- Rows at zero-reach information sets are undefined and need completion (#137).
- The absolute max-min vertex cuts the reached rows from 224 to 92. **That is the learnability risk of extreme selections.**

**[O] Continuity in the PBS or the game parameters is not established.**
- X*_p can change dimension.
- #144 EQ3 shows that exact selections cannot be continuous at kinks.
- The Euclidean proximal form is continuous in its *anchor*, not in the game.

**Compatibility with LSS [T].**
- At a PBS frontier, LSS L1 minimizes Σ_J w_J z_J over the rival's exact continuation set. In the zero-reach case this is max-sum margin, which on LD4 (whole game) zeroes 113 of 243 margins.
- **LSS-M** runs max-min (absolute or relative), then max-sum at that floor, then the L2 QP. It is:
  - jointly attainable (one continuation);
  - deterministic and unique (strict convexity at the last stage);
  - stateless.
  This is proved by construction, mirroring LSS.
- The **proximal margin-constrained** variant (#142 proximal plus a floor κ) is unique and anchor-Lipschitz in its L2 form, but stateful. That is #142's trade-off, now with deterrence.

**Recommendations [S].**
- **Teachers:** an L2 proximal margin floor at κ ≈ 0.5, anchored at the existing teacher.
- **Stateless PBS targets:** LSS-M.

**H-D1′ [H].** At matched width and budget, a κ ≈ 0.5 L2-proximal teacher reduces C–E rescue interventions relative to PDCFR+, while the absolute max-min vertex teacher increases them. Testing this needs authorization after the 50/50 campaign.

---

## 7. Certificate interface (revised from v1 §D.3)

These are the contract points, as reviewed against the #149 prototype.

- **Frontier, seat and sign.**
  - The frontier is an antichain of **opponent information sets**.
  - Exactly one seat is replaced per certificate; for two seats, use Proposition 1.5.
  - Results are in native opponent-best-response units and are **signed**, even when the threshold is absolute.
- **Validity.** Every frontier endpoint must independently enclose δV_K. Intersection is optional tightening (§2.1). Each source carries interval provenance, translated to δV_K before propagation.
- **Gaps.** Upper certificates use g_lo and lower certificates use g_hi.
- **Absolute decisions.** With anchor value interval [e_lo, e_hi]:
  - accept iff e_hi + R_hi ≤ τ;
  - reject iff e_lo + R_lo > τ;
  - otherwise the result is undecided. Monotone non-deterioration (R_hi ≤ 0) needs no anchor interval.
- **Clamping.** Where a retained per-information-set bound clamps the recomputed recursion (min(retained, recursion)) and the clamp is strict, the clamped node is the active term. Its descendants then have zero local influence, which is the subgradient of the min at a strict clamp (Proposition 3.1 applies with the clamp as a frontier leaf). At equality, either subgradient is valid.
- **Re-anchoring.** After every acceptance, recompute the gaps (CE-7).

The #149 prototype's conventions (one replaced seat, signed native-BR units, lower anchor endpoint for rejection and upper for acceptance, provenance-carrying sources, zero descendant influence under a strict clamp) agree with these points.

## 8. Ledger

| item | status |
|---|---|
| Theorem A; Propositions A′, 1.1, 1.3, 1.5, 2.1 (soundness), 3.1, 3.2; Theorems 4.1, 4.3, 6.1(a) and (c) | proved |
| v1 sum-form dominance over W1 | **refuted**: 19/19 LD4 candidates |
| Sufficient sources in 2.1; 3.3 priority and fail-fast; 4.3 gap-division gifts; 4.4 ledger composition; §6 recommendations | sufficient conditions |
| CE-1 to CE-7, GCE-1 to GCE-3 | exact counterexamples |
| LD4 movement audit, P1, P2 snapshot controls, margin selection, proximal curve, anchor stability | exact computations |
| 6.1(b) Hausdorff continuity | follows from the cited results; rate open |
| H-C1, H-C2, H-C3, H-P2, H-D1′ | hypotheses with falsifiers |
| #150 H1 | **not supported** (preserved) |
| Continuity of exact selections in the PBS; optimality of certificate-guided allocation; correspondence with reach-gift sharing | open |

## References

- Ballard, B. The *-minimax search procedure for trees containing chance nodes. Artificial Intelligence 21, 1983.
- Berliner, H. The B* tree search algorithm. Artificial Intelligence 12, 1979.
- Brown, N. and Sandholm, T. Safe and nested subgame solving for imperfect-information games. NeurIPS 2017.
- Brown, N., Bakhtin, A., Lerer, A. and Gong, Q. Combining deep reinforcement learning and search for imperfect-information games (ReBeL). NeurIPS 2020.
- Burch, N., Johanson, M. and Bowling, M. Solving imperfect information games using decomposition. AAAI 2014, pp. 602–608.
- Ely, J., Frankel, A. and Kamenica, E. Suspense and surprise. Journal of Political Economy 123(1), 2015.
- Moravčík, M., Schmid, M., Ha, K., Hladík, M. and Gaukrodger, S. Refining subgames in large imperfect information games. AAAI 2016.
- Moravčík, M. et al. DeepStack. Science 356, 2017.
- Walkup, D. and Wets, R. A Lipschitzian characterization of convex polyhedra. Proc. AMS 23, 1969.
- Repository: #137, #142, #144, #146, #149 (a57a4c6), #150 v1 (`5f1eff5`).
