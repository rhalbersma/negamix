# Safe residual refinement around a frozen blueprint

SPDX-License-Identifier: BSL-1.0

This milestone follows the decision-first roadmap (PR #45). It is meant to be
read alongside Codex's PRs #46 (cheap continuation operators), #47 (local
residual dynamics) and #48 (recursive computation prices). The objective is
*refinement, not relearning*: given a strong frozen blueprint, spend test-time
compute to improve the deployed root decision, prevent blunders and certify
that the deployed policy is not consequentially worse, while keeping an
asymptotically convergent fallback. Codex owns sensitivity and computational
allocation (PRs #40–44). This milestone owns the safety, tolerance and
residual-correction side.

Code: `training/residual.py` (generators, gadgets, deployment rules),
`training/residual_inputs.py` (fixtures), `training/run_residual.py`,
`training/run_residual_safety.py`, `training/report_residual.py`, tests in
`training/test_residual.py`. Results: `results/residual-refinement/`.

RESULTS_SUMMARY

## 1. Setting and notation

Loss convention as in `docs/pinned-root.md`. The resolving seat h deploys a
root policy p on its first decision rows R (one row per private type).

* F(x) is the opponent's best-response payoff against a complete h-strategy
  x. In PR #45's hero convention, v(x) = −F(x).
* φ(p) = min over x ∈ X(p) of F(x), where X(p) is the set of complete
  strategies whose root rows equal p, and φ* = min over p of φ(p).
* Δ(p) = φ(p) − φ* ≥ 0 is the *intrinsic pinned-root loss*. It equals D(p)
  in PR #45.
* E(x) = F(x) − φ* is the *complete-strategy loss*. E(x) ≥ Δ(x_R).

Witnesses:

* an h-strategy x with root p gives u_p = F(x) ≥ φ(p);
* an opponent strategy y gives l_p = min over x ∈ X(p) of y'Ax ≤ φ(p);
* a full-game opponent y gives l* ≤ φ*.

All bounds in the code are best-so-far over every witness seen.

φ is convex in p. Pinning root rows fixes the root sequences of the
realization plan linearly, and φ is the value of a parametric LP in its
right-hand side. Equivalently, v = −φ is concave, as in Codex's PR #42. Along
a realization-space segment x_t = (1 − t)x_0 + t·x_1 between witnesses, the
root is p_t = (1 − t)p_0 + t·p_1. Convexity of F then gives

    φ(p_t) ≤ F(x_t) ≤ (1 − t)F(x_0) + t·F(x_1).                      (chord)

## 2. A — Safe subgame solving revisited

### 2.1 The augmented games

Let S be a subgame below a trunk T, and fix the trunk at the blueprint σ.

**Resolve (Burch, Johanson and Bowling 2014).** For each opponent top
information set I of S, let alt(I) be the opponent's counterfactual
best-response value against σ, conditioned on reaching I. The gadget works
as follows:

1. Chance picks a top history h with probability proportional to π_{−o}(h)
   (chance times hero reach).
2. The opponent, at a gadget node in its information set I(h), either
   terminates for alt(I) or follows into S.

Any equilibrium hero strategy σ'_S of the gadget satisfies CBV_{σ'}(I) ≤
alt(I) for every reached I. Hence E(σ') ≤ E(σ): the whole game is no more
exploitable.

**Maxmargin (Brown and Sandholm 2017).** The opponent first chooses I with no
chance weighting. All its payoffs below I are reduced by alt(I). The hero
then maximises the minimum normalised margin

    M(I) = alt(I) − CBV_{σ'}(I).

**Reach-Maxmargin** adds "gifts": earlier opponent mistakes on the path to S
raise the alternatives. Gifts must be split among subgames that share them.

**Estimate-based resolving** uses blueprint values instead of best-response
values for alt. It is not safe.

Implementation: `resolve_gadget(game, region, blueprint, kind)` builds both
gadgets as ordinary compiled trees, keeping hero information sets by key, so
CFR, best responses and the independent LP oracle all apply unchanged.
`margins` measures M(I) exactly in the original game.

### 2.2 Correspondence with continuation contracts

In milestone 1 a child region receives *vector caps* on the opponent's
counterfactual values at its entry sequences σ_o. These are the opponent
sequences outside the region into which region values aggregate.

**Proposition A1 (cap hierarchy).** Fix the trunk.

* Let 𝓡 be the set of subgame strategies satisfying Resolve's per-infoset
  constraints.
* Let 𝓣 be the set satisfying tight entry-sequence caps, i.e. caps equal to
  the blueprint's aggregated values with no slack.
* Let 𝓖 be the set satisfying gap caps, i.e. tight caps plus the max-backup
  slack of earlier opponent decisions, split at shared sequences.

Then 𝓡 ⊆ 𝓣 ⊆ 𝓖, and every member of 𝓖 has F no larger than the blueprint
composition.

*Proof.* The opponent's value at an entry sequence σ_o is the sum, over the
top information sets I whose parent sequence is σ_o, of the reach-weighted
CBV(I). Per-infoset constraints therefore imply the aggregate caps, so
𝓡 ⊆ 𝓣. Gap caps only add nonnegative slack, so 𝓣 ⊆ 𝓖. Soundness of 𝓖 is
milestone 1's composition theorem: values aggregate monotonically through
opponent max nodes, and split slack never lets the summed excess reach a
maximising action. ∎

Consequences:

1. Resolve is strictly more conservative than necessary. It forbids trading
   margin between sibling top information sets with the same opponent parent
   sequence. In Kuhn and Leduc all opponent tops below the hero's root share
   the empty parent sequence, so the entry cap is a single scalar per region.
2. Maxmargin maximises the minimum per-infoset slack. A scout certificate
   instead maximises the region's aggregate value subject to the caps; a
   window maximises the margin left for later refinement. Maxmargin's margin
   is the per-infoset analogue of our window slack.
3. Reach gifts are exactly our gap-mode slack. Brown and Sandholm's
   requirement to split gifts is our split requirement. Without it, 144 of
   144 root-relevance probes violated the bound (PR #37, `docs/pinned-root.md`).

### 2.3 Complete-strategy security versus intrinsic pinned-root loss

Safe resolving controls E. The deployed decision is controlled by Δ.

**Proposition A2.** Safe resolving of any subgame strictly below the root
leaves Δ unchanged and can only lower the witness u = F.

*Proof.* The trunk contains the root rows, which stay at p, and Δ depends only
on p. F does not increase by the Resolve guarantee. ∎

In the pinned-root framework, Burch-style resolving is a
*certificate-improvement operator*, not a decision-improvement operator.
Below a deployed root it is what lets later search keep u_p without
re-solving everything (Section 5).

**Proposition A3 (no monotone relation).** Neither objective controls the
other.

* (a) There are blueprints σ for which the complete-safe root re-solve
  p_F = argmin over p of F(p, σ_continuation) has F(p_F) < F(σ) but
  Δ(p_F) > Δ(σ_R).
* (b) There are blueprints for which the pinned-optimal root p* has
  Δ(p*) = 0 but F(p*, σ_continuation) > F(σ).

*Proof.* `test_complete_safe_root_resolve_can_worsen_pinned_loss` builds a
three-information-set game:

* After the root action L, the hero's continuation chooses between +1 and −1.
  The blueprint mixes ½–½ there.
* After the root action R the hero receives ½.
* The blueprint root is ½–½.

With the continuation frozen, R is worth ½ against L's 0, so p_F = R. The
complete loss falls, F: −¼ → −½, but Δ doubles from ¼ to ½. L with a repaired
continuation is worth 1. For (b), see the frozen-blueprint counts in
Section 6.1. ∎

So complete-strategy safety and pinned safety must be certified separately.
Our deployment rules certify the pinned objective. A complete-safe candidate
generator still needs the pinned guard u_c ≤ l_a + ε.

### 2.4 Finite iterates of augmented games are not safe

Burch's and Brown and Sandholm's guarantees hold for *equilibria* of the
gadget. A finite CFR average is only ε_T-optimal in the gadget, and its
margins can be negative. `run_residual_safety.py` measures this on every
subgame of every Kuhn and Leduc fixture (Section 6.1). The exact gadget LP
solutions have nonnegative margins, while CFR+ averages violate them at
practical iteration counts. Safe resolving therefore needs either an exact
solve or a post-hoc check of the margins or caps; our `certify_region` and
`margins` serve this purpose. Without such a check, "safe" resolving is a
heuristic.

### 2.5 Building safety into candidate generation

Three generators are safe by construction in one of the two senses:

* **Chord steps (pinned-safe up to the tolerance).** By (chord), the step
  t* = (lim − u_a)/(u_c − u_a) from the anchor witness toward any candidate
  is certified admissible without a best response. The controller then
  doubles t while exact F stays admissible.
* **Rowwise assembly (pinned witness for free).** The hero treeplex is a
  product over root rows, so taking row k's subtree from the candidate and
  the rest from the anchor is a complete strategy. One best response then
  certifies the single-type change.
* **Root cutting planes with a frozen continuation (complete-safe).**
  `BundleGen` minimises F(p, continuation) over the root simplices. Each best
  response gives the exact value and a valid cut. The blueprint is feasible
  and the best point is kept, so the proposal is never complete-worse than
  the blueprint. By Proposition A3 it can be pinned-worse, so it is deployed
  only through the guard.

## 3. B — Residual refinement methods

All generators start from the blueprint and charge history visits as in
PR #37. A CFR iteration costs two traversals; a best response costs 2|H|.

| name | method | witness |
|---|---|---|
| `cfr+`, `dcfr` | full-depth CFR+/DCFR, regret pseudomass 0.1·σ, fresh averages (PR #37 warm start) | average |
| `cfr+-prior` | statistics-preserving: row step counters start at T₀ = 64; average holds σ with the cumulative weight of T₀ iterations times its own reach; regrets ∝ √T₀ · range · cf-reach · σ | average |
| `mmd-blueprint` | behavioral magnetic mirror descent, magnet = smoothed blueprint (KL trust region; fixed point is a regularised equilibrium) | last iterate |
| `mmd-moving` | MMD with the magnet reset to the iterate every 16 iterations (proximal point) | last iterate |
| `bundle` | trust-region cutting planes on the root rows against the anchor witness's continuation | best point |
| rowwise | per-type assembly of the generator's subtrees into the anchor witness | assembled |
| trust | chord / doubling mixture between the anchor witness and the best candidate | mixture |

Augmented-game resolving is studied in Section 2.4 as a continuation operator.
It does not change the deployed root (Proposition A2).

Blueprint-relative constrained optimisation takes two forms here. MMD with a
blueprint magnet is the soft (KL-penalty) version. The bundle's
infinity-norm trust region around the anchor is the hard version.

## 4. C — Tolerance-based certification

Three questions are kept apart:

* **Q1 — good enough.** Is Δ(p) ≤ ε? Certified by u_p − l* ≤ ε, as in
  `run_root_decide.py`.
* **Q2 — strictly better.** Is φ(c) < φ(a)? Certified by u_c < l_a.
* **Q3 — acceptable.** Is φ(c) ≤ φ(a) + ε? Certified by u_c ≤ l_a + ε.

The controller (`Residual`) keeps the following state:

* a strict-certified **anchor** a: the blueprint, replaced only through Q2;
* the anchor's pinned stream P, which tightens l_a and refines the anchor
  witness;
* optionally a full-game generator G (which supplies l*) and the root bundle
  B;
* the **deployed** policy d. This is the admissible candidate with the
  smallest certified upper bound, or the anchor.

Rules:

| rule | admissible c | guarantee |
|---|---|---|
| strict | none besides the anchor | φ(d_t) is nonincreasing (R2) |
| anchored | u_c ≤ l_a + ε | φ(d_t) ≤ φ(a_t) + ε ≤ φ(σ) + ε |
| absolute | u_c ≤ l* + ε | Δ(d_t) ≤ ε, so φ(d_t) ≤ φ(σ) + ε − Δ(σ) |
| union | either | φ(d_t) ≤ max(φ(a_t) + ε, φ* + ε) ≤ φ(σ) + ε |
| ledger | a tolerated c becomes the anchor if the running sum of u_c − l_prev stays ≤ ε | φ(a_k) ≤ φ(σ) + ε |

**Proposition T1 (anchored tolerance does not accumulate).** Under the
anchored, absolute or union rule, every deployed policy satisfies
φ(d_t) ≤ φ(σ) + ε, however many tolerated acceptances occur.

*Proof.* Each test compares against a fixed reference rather than the
previous deployment. Anchors only change through Q2, so φ(a_t) ≤ φ(σ), and
φ(d_t) ≤ u_{d_t} ≤ max(l_{a_t} + ε, l* + ε) ≤ max(φ(a_t), φ*) + ε. ∎

**Proposition T2 (the ledger telescopes, and is dominated by an anchor).**
Write s_j = u_j − l_{j−1} for the signed charge at the j-th re-anchoring.
Then φ(a_k) − φ(a_0) ≤ Σ s_j, and

    Σ_{j≤k} s_j = (u_k − l_0) + Σ_{j<k} (u_j − l_j) ≥ u_k − l_0.

*Proof.* φ(a_j) ≤ u_j and φ(a_{j−1}) ≥ l_{j−1}; sum and regroup. ∎

The ledger therefore pays every intermediate bracket gap u_j − l_j. An
anchored test against a retained bound l_0 is never less permissive.

* Credits from strict improvements (negative s_j) are sound and can be
  respent.
* The ledger only earns its keep when the old anchor's bound cannot be kept
  in memory.
* Repeated approximate acceptance with per-step tolerance and no ledger
  accumulates up to kε. The anchored and union rules cannot.

**Proposition T3 (convergence of the union rule).** Suppose G is full-depth
CFR+ or DCFR on the whole game and receives a share of work bounded below.
Then for any constant ε > 0, Δ(d_t) ≤ u_{d_t} − l*_t → 0.

*Proof.* The duality gap F(x̄_t) − l*_t → 0, because l* ≥ −BR(ȳ_t). Hence
G's root is eventually always admissible under absolute admission. The
deployed d minimises u among admissible candidates, so
Δ(d) ≤ u_d − φ* ≤ u_c − l* → 0. ∎

This convergent fallback is cheaper than the challenger stream of R5: no
extra pinned stream is needed. The price is that, before convergence,
deterioration up to ε is allowed. With ε = 0 the union rule reduces to strict
replacement plus exact-optimality acceptance, and R5's machinery is needed
again.

**Proposition T4 (chords certify partial steps, never strict improvements
beyond the endpoints).** The chord bound is at least min(u_a, u_c). An
interior point is therefore never certified strictly better than both
witnessed endpoints by the chord alone.

Strict improvement needs a separate lower bound l_a above the chord. Codex's
supporting plane is a lower bound on φ (PR #42). A chord is an upper bound.
Neither alone proves φ(p_t) < φ(a). Together they bracket φ on the segment,
and the bracket width at t is the cost of certifying that step.

**Cheap rejection.** For an opponent witness y, the map
l_y(p) = min over x ∈ X(p) of y'Ax is a lower bound on φ. It is affine in p,
because the hero's best completion against a fixed y backs up by sequence
and stops at the pinned root actions. Codex derived and implemented this in
PR #46 as the rival planes f_y = −l_y in the hero convention.

A plane through (a, l_a) therefore rejects any candidate with
l_y(c) > u_a without evaluating it. Our `BundleGen` is the primal
counterpart. With the hero continuation fixed, F(p, continuation) is a convex
upper envelope of affine cuts, and every evaluated point is a certified
upper witness. A min over rival planes is an optimistic (outer) model of φ.
A bundle over F is a pessimistic (inner) one. Proposals from the inner model
are certified as soon as they are evaluated.

## 5. D — Recursive continuation safety

After deploying d with witness x_d under the limit lim (lim = l_a + ε or
l* + ε), the slack s = lim − u_d ≥ 0 is an *error allowance* for the
continuation.

**Proposition D1 (tolerance composes with continuation contracts).** Let
later search below d keep the opponent's entry-sequence values within
milestone-1 gap windows computed from x_d. Inflate the windows by
nonnegative allowances s_k with Σ s_k ≤ s, split at shared sequences. Then
the complete strategy actually played satisfies F ≤ lim. Hence the root
guarantee φ(d) ≤ φ(σ) + ε extends to complete-strategy security of the play
that follows.

*Proof.* The root value aggregates the children's entry values monotonically.
By the composition theorem the windows bound it by u_d, and summed split
allowances add at most Σ s_k at the root. ∎

Remarks:

* **Economics.** Allowances should go where Codex's sensitivity estimates say
  refinement saves the most per unit work. Regions off the opponent's
  best-response path need none (PR #37 relevance probe: about 80% of Leduc
  continuations were relevant at depth 1).
* **Average versus per-type versus rare errors.** φ aggregates private types
  by their prior. A rare but costly row error can be invisible in Δ if other
  rows compensate. `test_type_losses_are_not_additive` exhibits a Kuhn leak
  with "alone" loss 0 and marginal loss 0.017. The experiments report the
  marginal per-type loss φ(p) − φ(p with row i freed).
* **Per-type certification.** Rowwise assembly certifies that changing one
  type does not hurt *on average*. Certifying a per-type tolerance would need
  per-row pinned bounds, i.e. one pinned stream per row. It is not done here.

## 6. E — Experiments

RESULTS

## 7. Guarantees, heuristics, negative results and open questions

GUARANTEES
