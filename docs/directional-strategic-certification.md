<!-- SPDX-License-Identifier: BSL-1.0 -->
# Directional strategic certification for neural policy updates

**Status.** This note is part of draft #150 and continues `docs/neural-representation-complexity.md`. It responds to the exact admission experiments in #149 at a57a4c6. Those experiments found that occupancy merit is unsafe, that W1 is conservative but potentially prohibitive, and that exact joint deterrence margins are informative.

It involves no neural training, no manuscript change and no interference with #145. The fixtures are in `research/certification/`, with the manifest in `research/certification/MANIFEST.json`. All of them are tabular: CFR+ teachers and HiGHS LPs, single-threaded, under nice 19.

**Labels:**
- **[T]** — theorem or proposition with a proof here;
- **[S]** — a sufficient condition, proved sound but not necessary;
- **[C]** — a counterexample: exact, rational, asserted in `counterexamples.py`;
- **[X]** — an exact computation on a stated, hash-pinned fixture;
- **[E]** — empirical evidence;
- **[H]** — a conjecture or hypothesis, with its falsifier.

## Summary

| # | Result | Status |
|---|---|---|
| A1 | **Signed difference recursion.** D_J = max_a [Δ(J,a) − g(J,a)], with Δ(s) = δq(s) + Σ_{K∈ch(s)} D_K. It equals BR(x′) − BR(x) **exactly**. | [T] |
| A2 | **Properties of A1.** It is signed: it recognizes improvements. It charges coexistent gains jointly before the hinge, and takes the maximum over mutually exclusive exploiter actions: the #149 shared margin. Its maxima are taken per exploiter information set: imperfect information. Proposition H (#150) is its single-path, nonnegative case. | [T] |
| A3 | **Ordering.** exact Δe ≤ margin-blind (g = 0) = max_y ⟨y, δq⟩ ≤ W1. Replacing any δq or D_K by a bound keeps the result a bound. | [T] |
| A4 | **LD4, 19 candidate updates** of the C–E teacher (6 for seat 0, 13 for seat 1). | [X] |
|    | — The recursion matches the exact value to 1e-12. | |
|    | — Rare-state deviations up to α = 0.02 are certified **exactly 0**, where W1 charges 8–32 milli. | |
|    | — Improvements of a degraded anchor are certified **negative** (−7.7 to −65 milli), where both W1 and the margin-blind bound are **positive**. | |
| B1 | **Soundness.** Any frontier (an antichain of exploiter information sets, arbitrarily unbalanced) with upper bounds β_K ≥ D_K gives an upper certificate. | [T] |
| B2 | **Monotone tightening.** Expansion never loosens if the evaluator is recursion-consistent. It never loosens with intersection, without conditions. Inconsistent intervals can loosen. | [T] + [C] CE-2 |
| B3 | **Coupling.** Frontiers at exploiter information sets (equivalently, per-type CBVs at a public belief state) are coupled. Per-history frontier bounds are sound but overstate by the exploiter's value of information. Splitting an information set loses coupling unless the residual is indexed by plan. | [T] + [C] CE-1, CE-5; [X] |
|    | — LD4: the decoupled overstatement is 0.52–0.82 native at depth 1–2, and 0.017–0.056 at depth 3–4. Both are far above the 1 milli gate. | |
| B4 | **Evaluator-free movement bound.** \|D_K\| ≤ S_K = Σ_{z below K} c\|δπ_p\|\|u\|. It is recursion-consistent, so the certificate tightens monotonically to exact. | [T], [X] |
| C1 | **Allocation.** The root bound R is convex and monotone in the frontier bounds. Resolving a set S of frontier nodes can lower R by at most Σ_{K∈S} infl_K·(β_K − D_K). Nodes with zero influence cannot help, individually or jointly: they can be reduced. | [T] |
| C2 | **LD4: influence × width** reaches tolerance 1e-4 in 8–416 expansions. That is up to 7.3× fewer than the best of width-only, breadth-first or random allocation, and never more, in all 19 candidates. | [X] |
| C3 | **Re-solving.** The difference recursion gives the exact joint feasible set of CBV increases at re-solve roots: a generalization of safe and reach subgame solving. | [T], with a literature caveat |
| D1 | **P1 census.** Teacher-side binding-rare structure does **not** separate LD4 from certified-easy games. KP3, KP13 and LP3 have comparable rare-binding fractions and leaks. Public-state-rare binding pairs: KP3/KP13 none; LP3 26; LP13 550; LD4 134. | [X]; **#150 H1 is not supported** |
| D2 | **Max-margin selection.** Margins are concave on the equilibrium set, so the max-min margin is an LP with a unique value t*. | [T] |
|    | — LD4 seat 1: t* = 0.02679, against 0.00815 for the teacher. | [X] |
|    | — The max-**sum** form (LSS L1) leaves 113/243 margins at **zero**. | [X] |
|    | — A proximal L1 ball of radius 1 around the teacher raises the minimum margin by 75%, at mean row TV 0.012. | [X] |

---

## A. Directional bounds

### A.0 Setting

- Seat p is certified, and o = 1 − p is the exploiter.
- The anchor x and the candidate x′ are p's sequence-form strategies.
- q = q(x) is the exploiter's sequence-value vector, chance-weighted (`efg.values`), and δq = q(x′) − q(x).
- δq is linear in x′ − x. It is computed exactly in one pass over the terminals, from the candidate's rows, without any best response.

The anchor best-response DP gives:
- accumulated values Q(s);
- information-set values V_J = max_a Q(J,a);
- **gaps** g(J,a) = V_J − Q(J,a) ≥ 0.

The gaps are the anchor's local deterrence margins. By #150 Proposition H, the steering margin M_τ is their sum along a path.

### A.1 Theorem (signed difference recursion) [T]

Define, bottom-up over the exploiter's information sets,

  Δ(s) = δq(s) + Σ_{K ∈ ch(s)} D_K,  D_J = max_a [Δ(J,a) − g(J,a)].

Then Q′(s) = Q(s) + Δ(s) for every sequence s, V′_J = V_J + D_J, and Δ(∅) = BR_o(x′) − BR_o(x).

*Proof.* Induct from the leaves.
- Q′(s) = q′(s) + Σ_K V′_K = Q(s) + δq(s) + Σ_K (V′_K − V_K).
- V′_J = max_a (Q(J,a) + Δ(J,a)) = V_J + max_a (Δ(J,a) − (V_J − Q(J,a))). ∎

**Properties.**
- **(i) Exact.** With exact δq, A.1 *is* the exact best-response difference, and nothing is relaxed.
- **(ii) Signed.** At an active action a* (g = 0), D_J ≥ Δ(J,a*). That can be negative, so an improvement is recognized. Example: CE-4 gives −1/10, where the margin-blind bound gives +1/20 and the unsigned bound +3/20.
- **(iii) Shared margins.** Everything that coexists under one exploiter sequence is summed in Δ before the hinge at its information set: chance outcomes, certified-seat actions and sibling exploiter information sets. Mutually exclusive exploiter actions meet only through the max. Example: CE-3 reproduces #149 exactly. The standalone changes give 0 and the joint change gives 1/10, while per-subtree tests against the whole margin wrongly accept both; exclusive continuations give 0.
- **(iv) Imperfect information.** The maximum is per exploiter information set. The exploiter cannot condition on p's hidden histories, and the recursion never lets it.
- **(v) Special case.** Proposition H of #150 is the case of a change below a single path with Δ ≥ 0: D = [Δ − Σ g]₊.

### A.2 Corollary (monotone bounds and an ordering) [T]

The recursion is nondecreasing in every δq(s) and every D_K. Hence:
- if δq̄ ≥ δq, or D̄_K ≥ D_K, the result is an upper bound;
- with lower bounds, it is a lower bound.

The chain of bounds is

  Δe ≤ D^blind := (A.1 with g ≡ 0) = max_y ⟨y, δq⟩ ≤ 2U Σ_I w_exp(I)·TV_I (W1).

The first inequality holds because the recursion is monotone in g, which enters with a negative sign. The equality: with g = 0 the recursion is the best-response DP of δq alone. The last inequality is Lemma W1 (#150).

**LD4 [X]** (`ld4_certificates.py`; 19 candidates, both seats; equal to the exact value on all of them, asserted to 1e-12):

| family | exact Δe | directional A.1 | margin-blind | W1 |
|---|---|---|---|---|
| obs-1 coordinated deviation, α = 0.005 / 0.01 / 0.02 | 0 / 0 / 0 | 0 / 0 / 0 | 6.9 / 13.8 / 27.6 milli | 8.1 / 16.1 / 32.3 milli |
| α = 0.05 / 0.1 / 1 | 1.22 milli / 29.4 milli / 0.937 | equal | 68.9 milli / 0.138 / 1.378 | 80.6 milli / 0.161 / 1.613 |
| dense row noise ε = 1e-3 (seat 1) | 0.626 milli | equal | 1.53 milli | 18.4 milli |
| improvement of an ε = 0.05 degraded anchor (seat 1), recovery 25 / 50 / 100% | −7.7 / −15.5 / −31.1 milli | equal | +2.5 / +5.0 / +10.1 milli | +229 / +457 / +914 milli |

The improvement rows are the point of "directional". Every unsigned or margin-blind rule rejects an improving update, or charges it the full movement. The signed recursion certifies it as an improvement, using only the anchor's gaps and the candidate's δq.

### A.3 Admission rules [S]

There are two sound admission rules.
- **Absolute.** Accept if e_anchor^upper + Δ̄ ≤ τ.
- **Monotone non-deterioration.** Accept if Δ̄ ≤ 0. This needs no absolute anchor score.

Along a chain of accepted updates, the changes telescope:
- **Re-anchoring after each acceptance** requires one exact anchor DP per acceptance, to get the new gaps.
- **Against a fixed verified anchor**, as in #149's cumulative tests, the candidate is always compared with that anchor.

The two-seat half-NashConv change is ½(Δe₀ + Δe₁).

---

## B. Recursive certificates

### B.0 Frontiers and frontier objects

- **Frontier.** A *frontier* F is an antichain of exploiter information sets.
- **Trunk.** The *trunk* is everything above F. Trunk sequences carry exact δq: chance and certified-seat decisions are linear, and trunk terminals are evaluated.
- **Frontier object.** Each K ∈ F carries a bound β_K on D_K, or on V′_K in the absolute form.

In public-belief-state terms, K = (public state s, exploiter type d). D_K is the change of the exploiter's counterfactual best-response value (CBV) for type d at the PBS (s, ρ_p), which is the per-type frontier value of #144. A value head that outputs per-type CBVs with error intervals therefore produces exactly the frontier objects the recursion needs.

### B.1 Theorem (soundness under selective, unbalanced expansion) [T]

For every antichain F, however unbalanced, and every β_K ≥ D_K, the trunk recursion with D_K replaced by β_K gives R(F, β) ≥ Δe.

With exact β it gives R(F, β) = Δe.

*Proof.* By A.1 applied to the trunk, the trunk recursion with exact D_K at F equals Δ(∅). The rest is monotonicity (A.2). ∎

**Fixture check [X].** On LD4 this is asserted for public-depth frontiers k = 1–4 and along all 76 selective-expansion traces (19 candidates × 4 rules). Expansions are one exploiter information set at a time.

### B.2 Expansion and monotone tightening [T] + [C]

*Expanding* K ∈ F replaces β_K by the recursion at K: K's own exact δq, plus the children's bounds β_{ch}.

- **Consistency gives monotonicity.** If the evaluator is recursion-consistent, β_K ≥ max_a [δq(K,a) + Σ β_ch(K,a) − g(K,a)], then the expansion does not increase R. This follows from monotonicity.
- **Without consistency it can loosen.** CE-2: the parent bound is 0, and two coexistent children each have the valid bound ½. After expansion the bound is 1.
- **Intersection always works.** Keep β_K ← min(β_K, recursion). Both are valid upper bounds, so the minimum is sound, and the bound never loosens.
- **Evaluator-free bound (B4) [T].** S_K = Σ_{z below K} c(z)·|π′_p(z) − π_p(z)|·|u(z)| bounds |D_K|, because D_K is at most the largest change over exploiter plans. It is consistent, because S_K equals the sum over K's actions of (|δq| + children S) and g ≥ 0. Certificates built on S therefore tighten monotonically to exact under any expansion order (asserted on all LD4 traces). S needs only the candidate's rows below K: no best response and no value network.

### B.3 Coupled private information [T] + [C] + [X]

For an exploiter information set K with hidden certified-seat histories h ∈ K,

  V′_K = max_plan Σ_{h∈K} c(h) π_p(h) v_h(plan) ≤ Σ_{h∈K} c(h) π_p(h) max_plan v_h(plan) =: V′^dec_K.

The decoupled form, which maximizes each hidden history independently, is sound but overstates by the exploiter's **value of information** about p's private type below K. Example: CE-5 gives 1/3 at a single fold/call decision.

**LD4 [X]: absolute candidate best-response bounds, decoupled minus coupled frontier, both exact.**

| frontier | seat-0 candidates | seat-1 candidates |
|---|---|---|
| depth 1 | 0.78–0.82 native | 0.52–0.65 |
| depth 2 | 0.012–0.019 | 0.52–0.65 |
| depth 3 | 0.012–0.019 | 0.017–0.056 |
| depth 4 | ≤ 2.6e-5 | 0.017–0.056 |

The seat-1 ranges exclude the pure α = 1 deviation, whose gap is 0 at every depth.

(For seat 1, the exploiter's information sets occur only at even depths, so k = 1, 2 and k = 3, 4 coincide.) Decoupled frontiers are useless at a 1 milli gate unless the frontier is nearly at the leaves.

**Splitting an information set (CE-1).**
- Suppose one hidden history of K is expanded exactly while its sibling keeps a per-history residual bound.
- The root bound **loosens** from 0 to 1, although nothing became less exact.
- Coupling is kept only if the residual is **plan-indexed**: a vector over K's continuation plans, i.e. a sequence-form object. Then the bound stays 0.

Hence:

- **Proposition [T].** Public-state-aligned expansion (whole exploiter information sets, equivalently whole PBSs per exploiter type) with coupled frontier objects is sound, and monotone under B.2. History-granular expansion is sound only with decoupled or plan-indexed residuals. With decoupled residuals it can loosen.

### B.4 Propagation through chance, decisions, information sets and public belief states [T]

| construct | rule in the recursion | remarks |
|---|---|---|
| Chance (private or public) | Sum inside δq and Δ, weighted by the chance mass | Public chance splits a PBS into several frontier objects, whose bounds add. Never maximize over chance. |
| Certified-seat decisions (fixed candidate) | Linear, inside δq | Signed changes enter here. Local performance-difference form: δq is a sum over I of π′_p(par I)⟨σ′_I − σ_I, w_I⟩. |
| Exploiter decisions | Hinge maximum per information set, with anchor gaps | Never per history (B.3). |
| PBS frontier | Per-exploiter-type CBV change β_{s,d}, coupled over p's types by construction | An upper envelope of per-type CBVs as a function of ρ_p suffices. Convexity and positive homogeneity give D ≤ Σ_t (Δρ_t)⁺ max_k w_{kt} − (Δρ_t)⁻ min_k w_{kt}, where the w_k are the plan-indexed value vectors. |
| Range-only changes (the policy below K unchanged) | Evaluator error common to anchor and candidate cancels, except through ρ | [S]: if the evaluator is deterministic in its inputs, its difference error is bounded by its Lipschitz constant in ρ times ‖Δρ‖₁. |

---

## C. Connection to Negamix search

### C.1 Safe neural proposal admission during training [S]

1. Compute the trunk δq exactly from the candidate's rows.
2. Take the anchor gaps from the incumbent's DP.
3. Take the frontier β from either the evaluator-free S_K (always available) or a value head's per-type CBV change, with error intervals intersected with S_K.

Accept per A.3. The certificate is sound for any frontier; only its tightness depends on the evaluator.

**Practical point for #149.** The rare-branch admission failure there is A.1 with the shared margin. Its oracle *is* A.1 on that fixture. The evaluator-free S_K version gives a non-oracle admission rule that is never weaker than W1, by A.3. It is exact once the relevant information sets are expanded.

### C.2 Safe depth-limited re-solving during deployment [T] + caveat

Let the certified seat re-solve below a set of roots. The re-solved continuation is safe, i.e. no worse than the blueprint, iff the root recursion with D_K := (re-solved CBV − blueprint CBV) is ≤ 0.

Consequences:
- **Ordinary safe re-solving** is the sufficient special case D_K ≤ 0 for every root type (Burch–Johanson–Bowling 2014; Moravčík et al. 2017).
- **Reach / max-margin gifts** (Brown and Sandholm, NeurIPS 2017) allow D_K ≤ allocated gift. A.1 states the **exact joint** condition:
  - coexistent root subgames share the gap at their common ancestor;
  - mutually exclusive ones each get the whole gap.
  Gift splitting, as practised there, is one sufficient allocation.

*Caveat.* I have not checked every variant in the subgame-solving literature. The claim here is only that A.1 gives an exact characterization for a fixed blueprint and exact gaps.

### C.3 Selective search driven by strategic uncertainty [T] + [X]

R(F, β) is a composition of sums and maxima of affine functions, so it is **convex and monotone** in β. For any subgradient ι ∈ ∂R (the influences: 1 along the active argmax chain from the root, 0 elsewhere), and any reduction of the bounds on a set S of frontier nodes,

  R(β) − R(β′) ≤ Σ_{K∈S} ι_K (β_K − β′_K) ≤ Σ_{K∈S} ι_K·width_K.

**Rules that follow.**
- **(Reduction) [T].** Frontier nodes with ι_K = 0 cannot tighten the certificate, individually or jointly, until the active set changes. They are exactly the nodes whose uncertainty is absorbed by deterrence margins.
- **(Extension / priority) [S].** Expand argmax_K ι_K·width_K / cost_K. This is a greedy rule. Its benefit bound is rigorous, but optimality is **not** claimed.
- **(Two-sided stopping) [T].**
  - Run the recursion with lower bounds as well.
  - If R_lo > τ, the candidate is certifiably bad.
  - If R_hi ≤ τ, it is certified.
  - Otherwise search continues, and if Σ ι·width < R_hi − τ, no expansion of the current frontier alone can certify it. This is the logic of B* (Berliner 1979), applied to strategic certificates.

**LD4 [X], tolerance 1e-4.** Starting from the root-level frontier with evaluator-free bounds S_K, these are the expansions needed:

| candidate | influence × width | width | breadth-first | random |
|---|---|---|---|---|
| seat-1 noise ε = 1e-4 / 1e-3 / 1e-2 | 17 / 26 / 50 | 88 / 189 / 396 | 69 / 205 / 352 | 339 / 405 / 406 |
| obs-1 deviation α = 0.05 / 0.1 | 51 / 78 | 185 / 195 | 229 / 411 | 502 / 502 |
| seat-1 improvement, 25% / 100% | 65 / 119 | 393 / 476 | 349 / 396 | 406 / 466 |
| seat-0 noise ε = 1e-2 | 131 | 279 | 324 | 500 |

Influence × width was never worse than any other rule, in all 19 candidates. Its advantage over the best alternative was 1.0–7.3×. Every trace decreased monotonically (B.2).

### C.4 Information-sensitive extensions and reductions [H]

- **Width** is the exploiter-facing movement of hidden histories below K.
- **Influence** encodes the exploiter's information structure, i.e. which information-set maxima are active, and the margins, i.e. which gaps absorb change.

**H-C1.** In depth-first Negamix search, extending nodes by ι·width and reducing nodes with ι = 0 reaches a fixed certificate quality with fewer node evaluations than depth- or history-count-based extensions. *Falsifier:* matched-node-count experiments on LP13 and LD4 re-solving show no gain.

**H-C2.** Certificate uncertainty is a principled search-budget allocation rule in the sense of C.3: it allocates by a rigorous bound on the attainable certificate improvement. It is not shown to be optimal. *Falsifier:* a rule that ignores ι dominates it on certificate quality per evaluation across the P5 injection suite.

---

## D. Existing obligations

### D.1 P1 cross-game margins [X] (`p1_margins.py`)

Teachers are tabular CFR+ (alternating, linearly averaged) at fixed budgets. The pairs are opponent path sequences into genuine decisions. "Rare" means reach < 1e-4; "leak" is (T − M)/units.

| game | histories | NashConv / units | pairs | rare-binding | fraction score | max leak | public-rare binding pairs (public states) | their max leak |
|---|---|---|---|---|---|---|---|---|
| MP, RPS, RPS* | 7–13 | 0–1.9e-4 | 2–3 | 0 | 0 | 0 | 0 | 0 |
| KP3 | 55 | 1.3e-5 | 9 | 2 | 0.19 | 0.61 | 0 | 0 |
| KP13 | 1,405 | 4.6e-7 | 39 | 9 | 0.21 | 0.16 | 0 | 0 |
| LP3 | 1,936 | 2.8e-6 | 249 | 75 | 0.24 | 0.58 | 26 (9) | 0.56 |
| LP13 | 166,336 | 4.6e-5 | 4,329 | 1,813 | 0.32 | 0.45 | 550 (47) | 0.009 |
| LD4 | 8,177 | 3.2e-6 | 508 | 171 | 0.22 | 0.31 | 134 (49) | 0.30 |

**Reading.**
- **#150 H1 is not supported.** The teacher-side binding-rare score does not separate LD4 from the certified-easy KP3, KP13 and LP3.
- **The refined "public-rare" statistic does better, but not cleanly.**
  - What it measures: binding pairs whose whole public state is avoided by every steering type, so the network never sees that public state on-path.
  - It separates the Kuhn games (0) from LD4 (134 pairs, leak up to 0.30).
  - LP3 also has 26 such pairs with leak up to 0.56, yet certified.
- **[H]** Teacher-side structure is at most necessary, not sufficient. The discriminating factor is network-side coverage of those inputs, which P2 tests on archived checkpoints (read-only, torch).
- **[E]** This matches the LD4 C README's own mechanism. The rows were unsupervised under learned ranges, a recipe property, not a game property.

**Not computed here.**
- **LD6.** It needs a builder that handles re-rolls (353k histories). `ld6_reference.enumerate_game` exists, but it lacks the history tree this census needs.
- **Mia.** Its turn and sender/receiver representation is not a plain EFG enumerator here.

Both are proposed for Codex through the interface in D.3. Teacher caveat: the CFR+ budgets differ (LP13 reaches only 4.6e-5). By Proposition Q, reach-based "rare" counts shrink as NashConv shrinks.

### D.2 Maximum-margin equilibrium selection [T] + [X] (`maxmargin.py`, `ld4_maxmargin.py`)

**Proposition D (concavity) [T].** Let x range over seat p's equilibrium set X*_p. Then BR_o(x) = u_o(x, y*) for any opponent equilibrium y*, by exchangeability. Because each private type has positive chance, the same holds per exploiter type.

So M_τ(x) = u_o(x, y*) − F_τ(x), where F_τ is the forced best response, a maximum of linear functions. M_τ is therefore **concave** on X*_p, and:
- max-min margin and max-sum margin over X*_p are LPs, through the dual of each forced BR;
- the optimal max-min value t* is a property of the game;
- the selected point is unique after a strictly convex tie-break (as in LSS L2).

**LD4 [X]** (P = the teacher's strictly deterred pairs, M > 10·NashConv).

| seat 1, 243 pairs | min margin | median | zero margins | min M/T | reached rows (pure) | mean row TV to teacher |
|---|---|---|---|---|---|---|
| PDCFR+ teacher | 0.00815 | 0.0247 | 0 | 0.033 | 231 (124) | 0 |
| LP vertex | 0 | 0 | 187 | 0 | 92 (70) | 0.25 |
| **max-min** | **0.02679** | 0.0268 | 0 | 0.081 | 92 (65) | 0.21 |
| max-sum (LSS L1 form) | 0 | 0.0625 | **113** | 0 | 84 (71) | 0.27 |
| max-min in L1 ball, radius 0.05 / 0.2 / 1 around the teacher | 0.0093 / 0.0104 / 0.0142 | ≈0.025–0.027 | 0 | 0.030–0.044 | ≈220 (≈125) | 0.010 / 0.007 / 0.012 |

Seat 0 (19 pairs): the teacher's minimum is 0.0363, the max-min value is t* = 1/16, and the max-sum form leaves 4 zero margins.

**Compatibility.**
- **With LSS [T] + [X].** LSS L1 minimizes a weighted *sum* of off-support best-response values z_J. In the zero-reach (exact-teacher) case, that is exactly the max-sum-margin objective. It is jointly attainable, but on LD4 the sum form sacrifices **113 of 243** margins to zero. That is the LP-vertex pathology that makes realization-weighted supervision fail (#150 §3.4).
  - *Recommendation [S]:* use a lexicographic L1: first max-min margin, then max-sum, then the L2 QP. It is still LP/LP/QP, stateless and deterministic.
  - Whether the max-min stage is continuous in the PBS is open. Expect kinks, as in EQ3.
- **With proximal selection [X].** Inside an L1 ball of radius 1 (realization space) around the teacher, the minimum margin rises 75% (0.0081 → 0.0142). The mean row TV is only 0.012 and the support structure is unchanged (≈220 reached rows). Margin-constrained proximal selection, "nearest equilibrium with M ≥ κ", is therefore compatible with both goals.
- **With neural learnability [H].**
  - Pure max-min is an LP vertex. It reaches only 92 of p's rows (versus 231) and is far from the teacher (L1 62.5). The network would face mostly pure, off-support targets.
  - Ball-constrained margin maximization keeps the teacher's support and smoothness while widening every deterrence set. Under #150 Rule 2, the minimum TV tolerance grows from 0.065 to 0.114.
  - **H-D1:** at matched width and budget, a ball-constrained max-margin teacher (radius ≈ 1) reduces C–E rescue interventions relative to the PDCFR+ teacher, and the pure max-min teacher increases them. *Falsifier:* P4-style paired runs (needs authorization).

### D.3 Certificate interface (proposed to Codex)

This is the interface that lets a training-side controller (#149) and search consume the same certificate without sharing code.

```
CertificateRequest {
  game, seat p, anchor_id (+ sha256), candidate_id (+ sha256),
  trunk: list of exploiter infoset ids (exact),
  delta_q: sparse {exploiter_sequence: value}   # exact on trunk sequences (candidate - anchor)
  anchor_gaps: {exploiter_sequence: g >= 0}     # from the anchor DP on the trunk
  frontier: [{infoset K, lo, hi, source: "movement" | "evaluator" | "exact"}]
  threshold tau, anchor_upper (optional)
}
CertificateResult {
  R_hi, R_lo, decision: accept | reject | undecided,
  influence: {K: 0 | 1}, priority: {K: influence * (hi - lo)},
  notes: ["coupled frontier", "intersection applied", ...]
}
```

**Invariants:**
- frontiers are exploiter information sets, never histories;
- `hi` must dominate the movement bound or be intersected with it;
- lo ≤ exact ≤ hi is asserted on fixtures;
- units are native, one seat;
- half-NashConv is computed by the caller.

The reference implementation is `research/certification/certify.py` (`difference_dp`, `influence`, `depth_frontier`), with `efg.py` for the sequence form.

---

## Status ledger

| item | status |
|---|---|
| A.1, A.2, B.1, B.2 (consistency/intersection), B4, B.3 inequality, C.3 subgradient bound, D concavity | proved |
| A.3 admission rules, C.1, lexicographic max-min LSS variant, PBS Lipschitz rule | sufficient conditions |
| CE-1 to CE-5 | exact counterexamples |
| LD4 certificate tables, expansion counts, P1 census, max-margin LPs | exact computations on pinned fixtures |
| C.2 relation to reach subgame solving | proved for a fixed blueprint; literature mapping not exhaustive |
| H-C1, H-C2, H-D1, P2's network-side discriminator | conjectures with falsifiers |
| #150 H1 (teacher-side binding-rare score predicts difficulty) | **not supported** by P1 |

## References

- Berliner, H. The B* tree search algorithm: a best-first proof procedure. Artificial Intelligence 12, 1979.
- Brown, N. and Sandholm, T. Safe and nested subgame solving for imperfect-information games. NeurIPS 2017.
- Burch, N., Johanson, M. and Bowling, M. Solving imperfect information games using decomposition. AAAI 2014, pp. 602–608.
- Moravčík, M. et al. DeepStack. Science 356, 2017.
- Repository: #144 (frontier values, LSS), #146 (gauge, H-G), #149 a57a4c6 (admission experiments), #150.
