<!-- SPDX-License-Identifier: BSL-1.0 -->
# Directional strategic certification: manuscript-ready synthesis

This is a draft for later inclusion in the manuscript. **It does not modify the manuscript.** Full proofs, data and counterexamples are in `docs/directional-strategic-certification.md` (v2); the fixtures are in `research/certification/`.

## Definitions

**Game and players.** A two-player zero-sum extensive-form game with perfect recall. Seat p is certified; o = 1 − p is the exploiter.

**Strategies and values.**
- Anchor x and candidate x′ are sequence-form strategies of p.
- q(x) is o's sequence-value vector, with chance weighting, and δq = q(x′) − q(x).

**Anchor quantities.** From the anchor's best-response DP:
- Q(s) are the accumulated sequence values;
- V_J = max_a Q(J,a) are the information-set values;
- g(J,a) = V_J − Q(J,a) ≥ 0 are the anchor gaps.

**Plans.** For an exploiter pure plan P, G_P = Σ_{(J,a)∈P} g(J,a) is its total gap, and δq(P) = Σ_{s∈P} δq(s).

**Exploitability.** e_p(x) = BR_o(x) − v_o, and NashConv = e₀ + e₁.

## Results

**Theorem 1 (signed difference recursion).** Define, bottom-up,

  δQ(s) = δq(s) + Σ_{K∈ch(s)} δV_K,  δV_J = max_a [δQ(J,a) − g(J,a)].

Then δQ(∅) = e_p(x′) − e_p(x).

Equivalently (plan form): e_p(x′) − e_p(x) = max_P [δq(P) − G_P].

**Corollary 2 (directional bounds).**
- **Monotonicity.** The recursion is nondecreasing in δq and in any δV_K, and nonincreasing in g. Replacing frontier δV_K by sound upper bounds, and g by lower bounds, gives an upper bound; the mirror substitution gives a lower bound.
- **Chain of bounds.** e_p(x′) − e_p(x) ≤ max_y ⟨y, δq⟩ ≤ W1 = 2U Σ_I π_p(par I)·c(I)·TV(σ′_I, σ_I).
- **Strategic properties of the recursion.**
  - It is signed, so it certifies improvements as negative changes.
  - It charges coexisting gains jointly before the hinge.
  - It maximizes over mutually exclusive exploiter actions.
  - It takes maxima only per exploiter information set.

**Proposition 3 (two seats).** NashConv(x₀, x₁) = BR₁(x₀) + BR₀(x₁), so simultaneous proposals certify per seat, exactly, with no interaction term. Half-NashConv changes by ½(Δe₀ + Δe₁).

**Theorem 4 (recursive certificates).** Let the frontier F be any antichain of exploiter information sets, however unbalanced, with bounds β_K ≥ δV_K. Then the trunk recursion R(F, β) is an upper bound on the change, with equality when the bounds are exact.

Expanding K never increases R if either:
- the bounds are recursion-consistent, or
- the old and new bounds are intersected (this needs no assumption).

**Proposition 5 (structural movement bounds).** Let m(s) = Σ_{z ending in s} c(z)·|δπ_p(z)|·|u(z)|. Then:
- **Max form.** |δV_K| ≤ S̃_K := max over plans below K of ⟨y, m⟩. S̃ is recursion-consistent, and the S̃-certificate is ≤ W1 at every frontier.
- **Local form.** |δV_K| ≤ L_K := U [Σ_{h∈K} c(h)·|δπ_p(h)| + Σ_{I below K} π_p(par I)·c_K(I)·2TV_I]. L_K can be maintained incrementally from the changed rows.

**Proposition 6 (frontier error semantics).** Directional intervals for δV_K are sound when they come from:
- independent certified endpoint intervals (widths add);
- a certified bound on the variation of the *residual*, e.g. a residual Lipschitz bound with an input that encodes the continuation;
- the structural bounds of Proposition 5.

Intersections of sound intervals are sound. Calibrated empirical uncertainty is not a certificate.

What a head must provide: the exploiter's per-type **counterfactual best-response values** against p's deployed continuation, with certified error. Equilibrium counterfactual values and regret-only (gauge-reduced) outputs are insufficient. The identification of frontier information sets with public-belief-state per-type CBVs needs the public-alignment assumptions P1–P5.

**Proposition 7 (allocation and pruning).** R is convex and piecewise linear: R(β) = max_P [c_P + ⟨1_P, β⟩].
- **Benefit bound.** For any β′ ≤ β, R(β) − R(β′) ≤ min over active plans P of Σ_{K∈P} (β_K − β′_K).
- **Permanent pruning.** K can be pruned permanently for the decision "R ≤ τ" once every plan through K has an upper value ≤ τ.
- **Deferral.** Zero influence alone means deferral only: certificate slack σ_K can be consumed by later tightening, which reactivates K.
- **Search form.** Null-window search assigns windows per exploiter information set, widened by the gaps. With p fixed, in the perfect-information limit, this is expectimax with Star1-type cutoffs; if p also searches, it is alpha–beta.

**Theorem 8 (safe re-solving).** Re-solving below roots ℛ with an unchanged trunk is no worse than the anchor iff

  Σ_{K∈ℛ∩P} δV_K ≤ G_P  for every trunk exploiter plan P.

- Ordinary gadget safety (δV_K ≤ 0) and max-margin refinement are sufficient special cases.
- Successive re-solves compose by telescoping only if each is certified against the gaps of its own immediate anchor (re-anchoring).
- The relation to reach gifts (Brown–Sandholm 2017) is stated only as a sufficient condition, pending a check of their sharing rule.

**Theorem 9 (margin selection).** Margins M_τ(x) = u_o(x, y*) − F_τ(x) are concave on the equilibrium face X*_p. Hence:
- max-min and max-sum margins are LPs;
- for the strictly deterrable family P*, t* is an invariant of (game, seat, weighting);
- the margin-floor sets C_κ are polytopes, and Euclidean proximal selection onto C_κ is unique and 1-Lipschitz in the anchor.

## Counterexamples

| | What it shows |
|---|---|
| CE-1 | Splitting an information set loses coupling and loosens the bound. |
| CE-2 | Inconsistent intervals loosen the bound on expansion. |
| CE-3 | Shared margins must be charged jointly. |
| CE-4 | The recursion recognizes an improvement. |
| CE-5 | Decoupled frontiers overstate the bound by the exploiter's value of information. |
| CE-6 | A deterministic Lipschitz evaluator does not bound differences. |
| CE-7 | Reusing the blueprint's gaps double-spends margins. |
| GCE-1 | Greedy influence × width is suboptimal. |
| GCE-2 | Tied maximizers need set-wise selection. |
| GCE-3 | A zero-influence branch can be reactivated. |

## Exact evidence (LD4 and the P1 games)

**Recursion and bounds.**
- The recursion is exact on 19 candidate updates.
- Rare-state deviations up to α = 0.02 are certified at 0, where W1 charges 8–32 milli (one seat).
- Improvements are certified negative.
- Decoupled frontiers overstate by 0.017–0.82 native.

**Movement bounds and allocation.**
- The v1 sum-form movement bound exceeds W1 in 19/19 cases; the max form never does.
- Influence × width allocation needed up to 7.3× fewer expansions than the alternatives.

**Margin structure across games.**
- Cross-game teacher-side margin statistics do **not** separate LD4 from certified-easy games (negative result).
- On LD4:
  - the max-sum (LSS L1) form zeroes 113 of 243 margins;
  - L1-proximal selections are unstable: anchor moves of 0.0028 produce selection moves of 0.206;
  - a κ = 0.5 proximal margin floor keeps the teacher's support with ~1% row change.

## Open problems

- Continuity of exact selections in the public belief state (EQ3 suggests that this is impossible in general).
- Optimality or approximation ratios for certificate-guided allocation.
- The exact relation to reach-gift sharing.
- Network-side tests of H-P2 (P2, needs checkpoint exports).
- Whether suspense predicts evaluator residuals (H-C3).
