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

## Summary

**Guarantees.**

* *Complete-strategy security and pinned-root security conflict.* In Leduc,
  re-solving the root against the frozen blueprint continuation never raises
  exploitability, but worsens the deployed root's loss in 31 of 63
  blueprints, by up to 168×. The pinned-optimal root with the blueprint
  continuation is more exploitable in 33 of 63.
* *Safe-resolving gadgets are safe only when solved exactly.* The exact LP
  margins are ≥ −2e-15. Finite CFR+ averages violate Resolve in 79–98% and
  Maxmargin in 43–100% of subgames, even after 1,024 iterations.
* *Tolerance rules do not accumulate.* The anchored, absolute and union
  rules give φ(deployed) ≤ φ(blueprint) + ε however often they accept. A
  slack ledger telescopes, and is never more permissive than an anchor with
  a retained bound. The union rule converges with a *constant* ε when a
  full-depth CFR stream keeps a positive share.
* *Tolerance slack composes as a recursive continuation allowance.* Split
  or targeted allocations were never violated in 4,224 saturated samples
  and use up to 96% of the slack. Unsplit allocation violates the bound by
  up to 147×.
* *Per-type marginal-loss bounds and a per-type guard are implemented.*

**Measured results.**

* *Every uncertified refinement method degrades strong blueprints at
  moderate budgets.* This covers warm CFR+/DCFR, statistics-preserving
  CFR, and MMD with a blueprint or moving magnet. Leduc: 96–100% of
  blueprints are worse at 1e5 work, and so is the Nash control.
* *The certified controllers never exceeded the tolerance anywhere.* The
  worst actual deterioration was 1.3e-7 (Kuhn) and 1.4e-9 (Leduc) at
  ε = 1e-5.
* *Useful early corrections.* Kuhn's strong blueprints reach the exact root
  by 1e4–1e6 work, against uncertified CFR+ degrading all of them at 1e3.
* *Blunders are removed with certificates.* A trust-region cutting-plane
  search over the root rows, against the frozen continuation, removes a
  Leduc pure blunder (Δ 0.12 → 1.7e-8) at 8e4 work. It removes a rare-type
  blunder in 13-card Kuhn (prior 0.002, conditional loss 0.75 → 1e-13) at
  4–8e4. In both cases it certifies through the absolute tolerance test,
  using the blueprint's own near-equilibrium opponent.
* *ε acts as a threshold set by witness precision.* The permitted risk is
  almost never used: realised deterioration is at most 0.1·ε.
* *Certification cost is essentially the anchor's pinned stream* (42–46%
  of the work). The cutting-plane search certifies its own points.

**Negative results.**

* Weak Leduc blueprints, whose error lies in the continuation (E ≫ Δ),
  cannot be certifiably improved before about 1e7 work.
* The cheap path needs a near-equilibrium opponent half in the blueprint.
* Per-type certification costs 18–78% of the work and only certifies where
  the blueprint's per-type bound is tight.

**Traces.** 70 trajectories, about 2,200 decisions and 2,100 forked
operation slates are archived for future control and risk heads, with online
features separated from oracle labels.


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
* **Per-type certification** (`Residual(type_tol=τ)`) is described in
  Proposition D2 below.

**Proposition D2 (per-type certificates and guard).** For a root policy p
with witness value u ≥ φ(p), and any opponent witness y lowered into the game
G_{p,−i} (every root row except i pinned to p),

    M_i(p) = φ(p) − φ(p with row i freed) ≤ U_i(p) := u − min over x ∈ X(p_{−i}) of y'Ax.

Suppose a candidate c is admitted, for strict replacement or for tolerated
deployment, only if U_i(c) ≤ max(τ, U_i(a)) for every type i, where U_i(a)
is the anchor's current bound. Then every deployed policy satisfies

    M_i(d_t) ≤ max(τ, U_i⁰)

for each type i, where U_i⁰ is the blueprint's certified type bound when it
was the reference. Rare types carry this guarantee on their own scale.

*Proof.* Bounds are best-so-far, so U_i(a) only decreases while a is the
anchor. Each acceptance compares against the current anchor's bound, so the
chain telescopes as in Proposition T1. ∎

The guarantee is on certified *bounds*. When the blueprint's own type bound
is loose, it does not stop an actual per-type loss from rising up to that
bound. With τ = 0, a type whose certified bound is already 0 can never get
worse. Each check costs one pinned game and one best response per type and
opponent witness, which is charged as `types` work. The conditional loss of
a type is M_i/P(type i), with P(type i) the type's prior (`Residual.prior`).

## 6. E — Experiments

All results come from deterministic enumeration with frozen networks.

* **Fixtures.** Every game has 63 fixtures (`residual_inputs.py`):
  * the 48 frozen readouts of PR #29/#30 (CFR+ and DCFR runs, 3 seeds,
    stages early, intermediate, late and final, current and average heads);
  * the exact Nash control;
  * a *flip* (the row's costliest pure root action) and a *leak* (5% of that
    row moved to it) injected into the Nash control and into each of the six
    frozen-final averages.
* **Groups.** "weak" is early and intermediate, "strong" is late and final.
* **Kuhn-13.** 13-card Kuhn, with 1,405 histories (Leduc has 1,936) and 13
  private types. Its blueprints are CFR+ after 16, 128 and 1,024 iterations,
  plus the same controls.
* **Accounting.** Work is charged in history visits: a CFR iteration costs
  2|H|, a best response 2|H|, a pinned-game construction |H| and a bundle
  evaluation 3|H|. Actual Δ is always the exact LP value of the *deployed*
  root and is never used online.
* **Raw baselines.** These are also charged one best response per decision
  for their own readout (`eval`, under 1% of their work).
* **Methods.** `full` is the controller with G = CFR+, P and B at weights
  0.4/0.3/0.3. A stalled bundle cedes its share to the other streams.
  `bundle` runs B alone, with l* from the blueprint's own opponent.
* **Raw data.** Full tables for every game, group and method are in
  `results/residual-refinement/tables.md`. Raw traces are in
  `results/residual-refinement/raw/`.

### 6.1 Safe resolving versus pinned safety (A)

`run_residual_safety.py` covers all 63 fixtures of Kuhn and Leduc.

* **Complete-safe root re-solve (frozen continuation).** F never rose; that
  is by construction.
  * Kuhn: Δ improved in 62 of 63 fixtures and never worsened.
  * Leduc: Δ worsened in 31 of 63 and improved in 31. It worsened in 17 of
    24 weak and 14 of 24 strong frozen blueprints, in 5 cases by more than
    10×, and at most by 168×. It improved on all 14 corrupted fixtures, whose
    continuation is near-Nash.
* **Pinned-optimal root with the blueprint continuation.** F was worse than
  the blueprint's in 51 of 63 Kuhn and 33 of 63 Leduc fixtures.
* **Gadgets.** The exact LP solutions of the Resolve and Maxmargin gadgets
  have minimum margins ≥ −2.2e-15 on all 63 Kuhn and 126 Leduc subgames.
  CFR+ averages, which start from the blueprint, violate them:

| iterations | Resolve: violated (Kuhn / Leduc) | worst margin | Maxmargin: violated (Kuhn / Leduc) | worst margin |
|---|---|---|---|---|
| 8 | 0.97 / 0.98 | −0.29 | 1.00 / 0.94 | −0.30 |
| 64 | 0.90 / 0.88 | −0.038 | 0.95 / 0.79 | −0.032 |
| 256 | 0.90 / 0.83 | −0.0075 | 0.90 / 0.58 | −0.014 |
| 1024 | 0.90 / 0.79 | −0.0030 | 0.86 / 0.43 | −0.0017 |

Resolve's constraints are tight at the blueprint, because alt is the
blueprint's own CBV. Any inexact solve therefore violates some constraint
with high probability. Maxmargin creates positive margins when they exist,
and in Leduc 57% of subgames are safe by 1024 iterations.

### 6.2 Anytime deployed quality (B, C)

Values below are median actual Δ(deployed), with the fraction of fixtures
worse than their blueprint in parentheses. Selected groups follow; every
group is in `tables.md`.

**kuhn, strong** (n = 24, blueprint median Δ = 1.9e-04, p90 = 5.5e-03)

| method | 1e+03 | 1e+04 | 1e+05 | 1e+06 | worst deterioration | settle ≤ Δ_bp/10 | certification share |
|---|---|---|---|---|---|---|---|
| cfr+/raw | 6.4e-03 (1.00) | 8.0e-04 (0.75) | 3.2e-05 (0.50) | 5.8e-06 (0.50) | 5.6e-02 | 12/24 at 9e+04 | 0.00 |
| dcfr/raw | 1.5e-02 (1.00) | 5.0e-04 (0.75) | 2.0e-05 (0.50) | 4.2e-06 (0.50) | 1.1e-01 | 12/24 at 2e+05 | 0.00 |
| cfr+-prior/raw | 1.9e-04 (0.75) | 1.8e-05 (0.00) | 1.0e-05 (0.00) | 1.1e-06 (0.00) | 3.4e-04 | 24/24 at 4e+04 | 0.00 |
| mmd-moving/raw | 1.4e-04 (0.75) | 2.1e-04 (0.75) | 1.0e-04 (0.50) | 9.9e-05 (0.50) | 1.2e-03 | 6/24 at 3e+04 | 0.00 |
| cfr+/strict | 1.9e-04 (0.00) | 9.9e-05 (0.00) | 7.8e-05 (0.00) | 2.2e-06 (0.00) | 0.0e+00 | 12/24 at 4e+05 | 0.53 |
| bundle/absolute@1e-05 | 1.9e-04 (0.00) | 1.9e-04 (0.00) | 1.9e-04 (0.00) | 1.9e-04 (0.00) | 0.0e+00 | 12/24 at 1e+03 | 0.25 |
| full/union@1e-05 | 1.9e-04 (0.00) | 5.6e-17 (0.00) | 4.9e-17 (0.00) | 4.2e-17 (0.00) | 1.3e-07 | 24/24 at 7e+03 | 0.48 |

**leduc, weak** (n = 24, blueprint median Δ = 1.4e-05, p90 = 2.9e-04)

| method | 1e+03 | 1e+04 | 1e+05 | 1e+06 | 1e+07 | worst deterioration | settle ≤ Δ_bp/10 | certification share |
|---|---|---|---|---|---|---|---|---|
| cfr+/raw | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.9e-03 (0.96) | 1.8e-05 (0.50) | 1.9e-07 (0.04) | 2.7e-02 | 18/24 at 2e+06 | 0.00 |
| dcfr/raw | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 7.0e-03 (1.00) | 5.0e-05 (0.62) | 1.1e-06 (0.21) | 6.7e-02 | 16/24 at 2e+06 | 0.00 |
| cfr+-prior/raw | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.5e-05 (0.42) | 1.1e-05 (0.50) | 1.8e-06 (0.00) | 1.0e-04 | 7/24 at 5e+06 | 0.00 |
| mmd-moving/raw | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.7e-05 (0.58) | 7.5e-05 (0.83) | 2.0e-05 (0.71) | 2.0e-03 | 0/24 | 0.00 |
| cfr+/strict | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 3.0e-06 (0.00) | 0.0e+00 | 8/24 at 6e+06 | 0.47 |
| bundle/absolute@1e-05 | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 0.0e+00 | 0/24 | 0.09 |
| full/union@1e-05 | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 1.4e-05 (0.00) | 2.4e-06 (0.00) | 0.0e+00 | 7/24 at 6e+06 | 0.44 |

**leduc, strong** (n = 24, blueprint median Δ = 8.1e-08, p90 = 1.7e-05)

| method | 1e+03 | 1e+04 | 1e+05 | 1e+06 | 1e+07 | worst deterioration | settle ≤ Δ_bp/10 | certification share |
|---|---|---|---|---|---|---|---|---|
| cfr+/raw | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 1.9e-03 (1.00) | 1.5e-05 (0.83) | 2.5e-07 (0.58) | 1.1e-02 | 8/24 at 3e+06 | 0.00 |
| dcfr/raw | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 9.8e-03 (1.00) | 5.3e-05 (0.96) | 1.1e-06 (0.67) | 7.1e-02 | 5/24 at 6e+06 | 0.00 |
| cfr+-prior/raw | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 2.1e-07 (0.29) | 1.2e-06 (0.58) | 2.1e-07 (0.58) | 2.6e-06 | 7/24 at 3e+06 | 0.00 |
| mmd-moving/raw | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 7.0e-06 (0.88) | 6.7e-05 (1.00) | 2.0e-05 (0.92) | 1.2e-04 | 0/24 | 0.00 |
| cfr+/strict | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 0.0e+00 | 0/24 | 0.47 |
| bundle/absolute@1e-05 | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 8.2e-08 (0.29) | 8.1e-08 (0.29) | 8.1e-08 (0.29) | 4.9e-09 | 0/24 | 0.07 |
| full/union@1e-05 | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 8.1e-08 (0.00) | 8.1e-08 (0.29) | 8.1e-08 (0.29) | 1.4e-09 | 0/24 | 0.44 |

**leduc, flip** (n = 7, blueprint median Δ = 1.2e-01, p90 = 1.2e-01)

| method | 1e+03 | 1e+04 | 1e+05 | 1e+06 | 1e+07 | worst deterioration | settle ≤ Δ_bp/10 | certification share |
|---|---|---|---|---|---|---|---|---|
| cfr+/raw | 1.2e-01 (0.00) | 1.2e-01 (0.00) | 6.3e-03 (0.00) | 3.6e-05 (0.00) | 4.3e-07 (0.00) | 0.0e+00 | 7/7 at 5e+04 | 0.00 |
| dcfr/raw | 1.2e-01 (0.00) | 1.2e-01 (0.00) | 6.9e-03 (0.00) | 6.0e-05 (0.00) | 1.3e-06 (0.00) | 0.0e+00 | 7/7 at 5e+04 | 0.00 |
| cfr+-prior/raw | 1.2e-01 (0.00) | 1.2e-01 (0.00) | 1.1e-01 (0.00) | 3.9e-02 (0.00) | 3.1e-04 (0.00) | 5.6e-17 | 7/7 at 2e+06 | 0.00 |
| mmd-moving/raw | 1.2e-01 (0.00) | 1.2e-01 (0.00) | 1.1e-01 (0.00) | 8.0e-02 (0.00) | 2.6e-03 (0.00) | 2.0e-06 | 7/7 at 5e+06 | 0.00 |
| cfr+/strict | 1.2e-01 (0.00) | 1.2e-01 (0.00) | 1.2e-01 (0.00) | 2.8e-03 (0.00) | 1.8e-05 (0.00) | 0.0e+00 | 7/7 at 3e+05 | 0.58 |
| bundle/absolute@1e-05 | 1.2e-01 (0.00) | 1.2e-01 (0.00) | 1.7e-08 (0.00) | 1.7e-08 (0.00) | 1.7e-08 (0.00) | 0.0e+00 | 7/7 at 8e+04 | 0.04 |
| full/union@1e-05 | 1.2e-01 (0.00) | 1.2e-01 (0.00) | 1.2e-01 (0.00) | 2.5e-08 (0.00) | 2.5e-08 (0.00) | 0.0e+00 | 7/7 at 3e+05 | 0.49 |

**leduc, leak** (n = 7, blueprint median Δ = 2.5e-03, p90 = 2.5e-03)

| method | 1e+03 | 1e+04 | 1e+05 | 1e+06 | 1e+07 | worst deterioration | settle ≤ Δ_bp/10 | certification share |
|---|---|---|---|---|---|---|---|---|
| cfr+/raw | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 1.9e-03 (0.00) | 1.2e-05 (0.00) | 2.5e-07 (0.00) | 7.8e-03 | 7/7 at 2e+05 | 0.00 |
| dcfr/raw | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 2.6e-02 (1.00) | 5.2e-05 (0.00) | 1.1e-06 (0.00) | 4.5e-02 | 7/7 at 5e+05 | 0.00 |
| cfr+-prior/raw | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 2.4e-03 (0.00) | 4.1e-05 (0.00) | 8.8e-06 (0.00) | 3.2e-11 | 7/7 at 3e+05 | 0.00 |
| mmd-moving/raw | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 1.9e-03 (0.00) | 1.3e-03 (0.00) | 9.1e-05 (0.00) | 2.5e-06 | 7/7 at 1e+06 | 0.00 |
| cfr+/strict | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 1.1e-05 (0.00) | 0.0e+00 | 7/7 at 2e+06 | 0.47 |
| bundle/absolute@1e-05 | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 1.7e-08 (0.00) | 1.7e-08 (0.00) | 1.7e-08 (0.00) | 0.0e+00 | 7/7 at 5e+04 | 0.05 |
| full/union@1e-05 | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 2.5e-03 (0.00) | 1.7e-08 (0.00) | 1.7e-08 (0.00) | 0.0e+00 | 7/7 at 3e+05 | 0.54 |

**kuhn13, strong** (n = 4, blueprint median Δ = 1.9e-03, p90 = 4.0e-03)

| method | 1e+03 | 1e+04 | 1e+05 | 1e+06 | 1e+07 | worst deterioration | settle ≤ Δ_bp/10 | certification share |
|---|---|---|---|---|---|---|---|---|
| cfr+/raw | 1.9e-03 (0.00) | 1.9e-03 (0.00) | 1.2e-04 (0.00) | 2.7e-05 (0.00) | 1.2e-06 (0.00) | 2.6e-03 | 4/4 at 2e+05 | 0.00 |
| dcfr/raw | 1.9e-03 (0.00) | 1.9e-03 (0.00) | 8.6e-04 (0.50) | 1.4e-05 (0.00) | 1.5e-05 (0.25) | 3.7e-03 | 3/4 at 2e+05 | 0.00 |
| cfr+-prior/raw | 1.9e-03 (0.00) | 1.9e-03 (0.00) | 1.7e-03 (0.50) | 1.2e-04 (0.00) | 1.4e-05 (0.00) | 4.0e-04 | 4/4 at 2e+06 | 0.00 |
| mmd-moving/raw | 1.9e-03 (0.00) | 1.9e-03 (0.00) | 1.1e-03 (0.25) | 1.9e-04 (0.25) | 1.2e-04 (0.25) | 1.2e-03 | 2/4 at 1e+06 | 0.00 |
| cfr+/strict | 1.9e-03 (0.00) | 1.9e-03 (0.00) | 1.3e-04 (0.00) | 1.4e-05 (0.00) | 4.1e-06 (0.00) | 0.0e+00 | 4/4 at 6e+05 | 0.51 |
| bundle/absolute@1e-05 | 1.9e-03 (0.00) | 1.9e-03 (0.00) | 1.3e-04 (0.00) | 1.3e-04 (0.00) | 1.3e-04 (0.00) | 0.0e+00 | 1/4 at 4e+04 | 0.19 |
| full/union@1e-05 | 1.9e-03 (0.00) | 1.9e-03 (0.00) | 3.2e-04 (0.00) | 9.7e-17 (0.00) | 9.7e-17 (0.00) | 0.0e+00 | 4/4 at 2e+05 | 0.54 |

Figures: `results/residual-refinement/{kuhn,leduc,kuhn13}-residual.png`
(median actual Δ and fraction worse than the blueprint against charged work).

Findings:

1. **Uncertified refinement is destructive at moderate budgets for every
   generator.**
   * Warm CFR+ and DCFR make 96–100% of Leduc blueprints worse at 1e5 work.
     Transients reach 1e-2 to 7e-2, 10⁵× the strong blueprints' loss. The
     Nash control is degraded to 1e-5.
   * The statistics-preserving prior damps the transient by 10²–10⁴ but does
     not remove it: up to 58% of Leduc fixtures are still worse.
   * MMD with a blueprint or moving magnet degrades 58–100% of Leduc
     fixtures. Its regularised fixed point is not Nash, and its last iterate
     stays 1e-5 to 1e-4 away.
   * In the matrix games and Kuhn, MMD and the prior are the best raw
     generators, but they still degrade many fixtures at small budgets.
2. **The certified controllers never deteriorate beyond ε, and the measured
   deterioration is far smaller.**
   * The worst realised deterioration in the whole grid at ε = 1e-5 is
     1.3e-7 (Kuhn strong) and 1.4e-9 (Leduc strong).
   * Strict rules show none at all.
   * Leduc strong reports 29% "worse" fixtures under the union and absolute
     rules. These are tolerated changes of at most 1.4e-9 on blueprints at
     8e-8; the guarantee allowed 1e-5.
3. **Early useful corrections.** Kuhn strong: the union rule improves 62% of
   fixtures by 1e4 work (median Δ 6e-17) and reaches the exact root on all of
   them by 1e6.
   It settles at Δ ≤ Δ_bp/10 on 24 of 24 fixtures at a median of 7e3 work.
   Uncertified CFR+ does so on 12 of 24 at 9e4, after degrading all 24 at 1e3.
4. **Blunders are prevented at about 1e5 work, and certified.**
   * A Leduc pure blunder (Δ 0.12) is removed to 1.7e-8 by the bundle
     with absolute tolerance at 8e4 work, and a 5% leak (Δ 2.5e-3) at 5e4.
   * The `full` union rule achieves the same at 3e5. Strict replacement
     needs 3e5 to reach 2.8e-3 and 1e7 to reach 1.8e-5.
   * Uncertified CFR+ reaches 6e-3 at 1e5 for the flip, but transiently
     raises the leak fixtures to 7.8e-3 (worse than the blueprint) on the
     way.
   * Codex reports in PR #46 that strict replacement blocked every Leduc
     bundle offer. The difference is the tolerance: with a strong blueprint,
     the blueprint's own opponent gives l* within about 1e-6 of φ*, so the
     absolute test u_c − l* ≤ ε passes as soon as the bundle's point is
     evaluated.
5. **Kuhn-13.** The `full` union rule reaches the exact root by 1e6 on every
   strong, flip and leak fixture. Raw CFR+ is still at 1.2e-6 (strong) and
   6e-6 (flip) at 1e7.
6. **Negative results.**
   * *Weak Leduc blueprints* (median Δ 1.4e-5, complete loss E about 1e-2)
     cannot be certifiably improved before about 1e7 work. Only 7 of 24
     settle at Δ_bp/10. The witnesses' precision must reach the improvement
     margin; E ≫ Δ means the blueprint's continuation, not its root, is the
     error.
   * *Strong Leduc blueprints* (Δ 8e-8) are left essentially unchanged.
     That is correct, but it is not an improvement.
   * *The bundle alone fails whenever l* is weak.* On Kuhn weak and strong
     frozen blueprints, Kuhn-13 CFR-trained bases and weak Leduc, it
     certifies nothing. It needs the blueprint's opponent half to be near
     equilibrium.
   * *Rowwise and chord candidates rarely matter.* `union-plain` (both off)
     matches the union rule within the grid's resolution and is sometimes
     earlier, because those candidates cost best responses.
   * *The ledger performs like the anchored rule*, as Proposition T2
     predicts.

### 6.3 Cost of generation versus certification (item 3)

Work buckets (`Residual.work`) are kept separately:

* **Generation:** G and B.
* **Certification:** P, pin, cert_candidate, cert_lower, derived and types.

Mean shares on Kuhn-13, the run with full instrumentation:

| method | G | B | P | pin | cert_candidate | cert_lower | derived | types |
|---|---|---|---|---|---|---|---|---|
| cfr+/strict | 0.505 | — | 0.462 | 0.001 | 0.004 | 0.012 | 0.017 | — |
| full/union@1e-5 | 0.532 | 0.017 | 0.423 | 0.000 | 0.003 | 0.009 | 0.014 | — |
| full/union-plain@1e-5 | 0.508 | 0.031 | 0.449 | 0.000 | 0.003 | 0.009 | 0.000 | — |
| bundle/absolute@1e-5 | — | 0.791 | — | 0.045 | 0.026 | 0.137 | — | — |

* **Certification is the anchor's pinned stream.** Best-response checks of
  candidates and bounds cost 2–4%.
* **The bundle certifies for free.** Each cut evaluation is itself an upper
  witness. Its certification share (13–21%) is only the opponent-side
  witnesses for l* and l_a.
* **Rowwise candidates are expensive with many private types.** With 13 types
  they took 49% of the work until capped at three rows per decision
  (`rowwise_cap`), which is why that cap exists.
* **Per-type certification** costs 18–78% of the work in the rare-error
  study (Section 6.4), one pinned game per type and candidate. It is the
  dominant cost whenever it is enabled.

### 6.4 Rare-error repair and per-type certification (item 1)

`run_residual_followup.py types` uses 13-card Kuhn in which the lowest card
is rare. The hero holds it with probability 0.0020 (`RARE` in
`residual_inputs.py`).

* **Fixtures.** The type's costliest root action is injected into the Nash
  control and into CFR+ blueprints after 128 and 1,024 iterations. A *flip*
  has global Δ about 1.2–1.5e-3 and conditional loss 0.46–0.75. A 25%
  *leak* has global Δ about 4e-4 and conditional loss 0.08–0.19.
* **Control.** Uniform 13-card Kuhn with a common-type flip (Nash base,
  conditional loss 0.92).
* **Metrics.** M_rare is the rare row's exact marginal loss, and
  "conditional" divides it by the prior. "Blunder" is the injected action's
  mass in the deployed root. "Collateral" is the largest L1 change of any
  *other* type's root row.

| fixture | method | blueprint Δ (conditional) | M_rare ≤ M₀/10 at | blunder mass ≤ 1e-6 at | rare type certified ≤ 1e-6 at | final Δ | final conditional M_rare | final blunder | collateral | types share |
|---|---|---|---|---|---|---|---|---|---|---|
| kuhn13 nash/flip | cfr+/raw | 7.1e-02 (0.92) | 4.5e+04 | — | — | 1.5e-05 | 1.9e-04 | 0.55 | 0.66 | 0.00 |
| kuhn13 nash/flip | dcfr/raw | 7.1e-02 (0.92) | 2.6e+04 | — | — | 2.4e-05 | 3.2e-04 | 0.59 | 0.88 | 0.00 |
| kuhn13 nash/flip | cfr+/strict | 7.1e-02 (0.92) | 1.5e+05 | — | — | 3.3e-04 | 3.8e-03 | 0.55 | 0.64 | 0.00 |
| kuhn13 nash/flip | bundle/absolute@1e-05 | 7.1e-02 (0.92) | 3.1e+04 | 3.1e+04 | — | 6.7e-16 | 8.7e-15 | 0.00 | 0.00 | 0.00 |
| kuhn13 nash/flip | bundle/absolute@1e-05+types@1e-06 | 7.1e-02 (0.92) | 1.1e+05 | 1.1e+05 | 1.1e+05 | 6.7e-16 | 8.7e-15 | 0.00 | 0.00 | 0.72 |
| kuhn13 nash/flip | full/union@1e-05 | 7.1e-02 (0.92) | 2.1e+05 | 4.5e+05 | — | 2.5e-16 | 5.4e-15 | 0.00 | 2.00 | 0.00 |
| kuhn13 nash/flip | full/union@1e-05+types@1e-06 | 7.1e-02 (0.92) | 7.1e+05 | 1.2e+06 | 1.2e+06 | 2.5e-16 | 5.4e-15 | 0.00 | 2.00 | 0.28 |
| kuhn13rare cfr+1024/flip | cfr+/raw | 1.5e-03 (0.75) | 9.1e+04 | — | — | 4.3e-05 | 8.3e-04 | 0.12 | 0.03 | 0.00 |
| kuhn13rare cfr+1024/flip | dcfr/raw | 1.5e-03 (0.75) | 3.4e+05 | — | — | 1.6e-05 | 3.5e-03 | 0.00 | 0.22 | 0.00 |
| kuhn13rare cfr+1024/flip | cfr+/strict | 1.5e-03 (0.75) | 3.2e+05 | — | — | 1.8e-04 | 7.2e-03 | 0.50 | 0.02 | 0.00 |
| kuhn13rare cfr+1024/flip | bundle/absolute@1e-05 | 1.5e-03 (0.75) | 6.0e+04 | 1.0e+05 | — | 2.7e-06 | 1.1e-13 | 0.00 | 0.99 | 0.00 |
| kuhn13rare cfr+1024/flip | bundle/absolute@1e-05+types@1e-06 | 1.5e-03 (0.75) | 1.6e+05 | 2.5e+05 | — | 2.7e-06 | 1.1e-13 | 0.00 | 0.99 | 0.52 |
| kuhn13rare cfr+1024/flip | full/union@1e-05 | 1.5e-03 (0.75) | 2.8e+05 | 6.6e+05 | — | 1.8e-08 | 6.3e-14 | 0.00 | 0.99 | 0.00 |
| kuhn13rare cfr+1024/flip | full/union@1e-05+types@1e-06 | 1.5e-03 (0.75) | 7.7e+05 | 3.4e+06 | — | 1.1e-06 | 1.6e-13 | 0.00 | 1.06 | 0.33 |
| kuhn13rare cfr+1024/leak | cfr+/raw | 3.9e-04 (0.19) | 9.1e+04 | — | — | 1.5e-06 | 3.8e-04 | 0.00 | 0.01 | 0.00 |
| kuhn13rare cfr+1024/leak | dcfr/raw | 3.9e-04 (0.19) | 1.2e+06 | 3.0e+06 | — | 2.2e-05 | 4.4e-03 | 0.00 | 0.29 | 0.00 |
| kuhn13rare cfr+1024/leak | cfr+/strict | 3.9e-04 (0.19) | 5.3e+05 | — | — | 3.9e-06 | 1.1e-04 | 0.01 | 0.00 | 0.00 |
| kuhn13rare cfr+1024/leak | bundle/absolute@1e-05 | 3.9e-04 (0.19) | 6.0e+04 | 6.0e+04 | — | 2.7e-06 | 0.0e+00 | 0.00 | 0.97 | 0.00 |
| kuhn13rare cfr+1024/leak | bundle/absolute@1e-05+types@1e-06 | 3.9e-04 (0.19) | 1.6e+05 | 1.6e+05 | — | 2.7e-06 | 0.0e+00 | 0.00 | 0.97 | 0.47 |
| kuhn13rare cfr+1024/leak | full/union@1e-05 | 3.9e-04 (0.19) | 2.1e+05 | 4.4e+05 | — | 1.7e-06 | 0.0e+00 | 0.00 | 0.99 | 0.00 |
| kuhn13rare cfr+1024/leak | full/union@1e-05+types@1e-06 | 3.9e-04 (0.19) | 6.9e+05 | 2.3e+06 | 2.7e+06 | 1.4e-06 | 1.4e-13 | 0.00 | 0.99 | 0.39 |
| kuhn13rare cfr+128/flip | cfr+/raw | 1.2e-03 (0.46) | 9.1e+04 | — | — | 4.5e-05 | 2.2e-04 | 0.12 | 0.04 | 0.00 |
| kuhn13rare cfr+128/flip | dcfr/raw | 1.2e-03 (0.46) | 4.2e+05 | — | — | 2.3e-05 | 1.9e-04 | 0.00 | 0.22 | 0.00 |
| kuhn13rare cfr+128/flip | cfr+/strict | 1.2e-03 (0.46) | 4.7e+05 | — | — | 1.8e-04 | 9.7e-03 | 0.50 | 0.03 | 0.00 |
| kuhn13rare cfr+128/flip | bundle/absolute@1e-05 | 1.2e-03 (0.46) | — | — | — | 1.2e-03 | 4.6e-01 | 1.00 | 0.00 | 0.00 |
| kuhn13rare cfr+128/flip | bundle/absolute@1e-05+types@1e-06 | 1.2e-03 (0.46) | — | — | — | 1.2e-03 | 4.6e-01 | 1.00 | 0.00 | 0.48 |
| kuhn13rare cfr+128/flip | full/union@1e-05 | 1.2e-03 (0.46) | 3.9e+05 | 3.9e+05 | — | 5.4e-05 | 1.3e-13 | 0.00 | 0.98 | 0.00 |
| kuhn13rare cfr+128/flip | full/union@1e-05+types@1e-06 | 1.2e-03 (0.46) | 9.1e+05 | 9.1e+05 | — | 5.4e-05 | 1.3e-13 | 0.00 | 0.98 | 0.21 |
| kuhn13rare cfr+128/leak | cfr+/raw | 4.6e-04 (0.08) | 1.0e+06 | — | — | 5.7e-06 | 3.0e-04 | 0.00 | 0.03 | 0.00 |
| kuhn13rare cfr+128/leak | dcfr/raw | 4.6e-04 (0.08) | 3.4e+05 | — | — | 2.7e-05 | 4.9e-07 | 0.00 | 0.23 | 0.00 |
| kuhn13rare cfr+128/leak | cfr+/strict | 4.6e-04 (0.08) | 3.2e+06 | — | — | 1.8e-05 | 4.9e-03 | 0.02 | 0.03 | 0.00 |
| kuhn13rare cfr+128/leak | bundle/absolute@1e-05 | 4.6e-04 (0.08) | — | — | — | 4.6e-04 | 7.6e-02 | 0.42 | 0.00 | 0.00 |
| kuhn13rare cfr+128/leak | bundle/absolute@1e-05+types@1e-06 | 4.6e-04 (0.08) | — | — | — | 4.6e-04 | 7.6e-02 | 0.42 | 0.00 | 0.50 |
| kuhn13rare cfr+128/leak | full/union@1e-05 | 4.6e-04 (0.08) | 3.6e+05 | — | — | 7.7e-06 | 2.6e-05 | 0.01 | 0.98 | 0.00 |
| kuhn13rare cfr+128/leak | full/union@1e-05+types@1e-06 | 4.6e-04 (0.08) | 9.0e+05 | 9.0e+05 | — | 5.4e-05 | 7.0e-15 | 0.00 | 0.98 | 0.22 |
| kuhn13rare nash/flip | cfr+/raw | 1.5e-03 (0.75) | 3.4e+04 | — | — | 3.0e-05 | 2.6e-05 | 0.09 | 0.05 | 0.00 |
| kuhn13rare nash/flip | dcfr/raw | 1.5e-03 (0.75) | 3.3e+05 | — | — | 2.4e-05 | 4.3e-03 | 0.00 | 1.02 | 0.00 |
| kuhn13rare nash/flip | cfr+/strict | 1.5e-03 (0.75) | 5.3e+05 | — | — | 1.4e-04 | 0.0e+00 | 0.43 | 0.04 | 0.00 |
| kuhn13rare nash/flip | bundle/absolute@1e-05 | 1.5e-03 (0.75) | 4.6e+04 | 7.7e+04 | — | 0.0e+00 | 0.0e+00 | 0.00 | 0.50 | 0.00 |
| kuhn13rare nash/flip | bundle/absolute@1e-05+types@1e-06 | 1.5e-03 (0.75) | 1.3e+05 | 2.1e+05 | 2.1e+05 | 0.0e+00 | 0.0e+00 | 0.00 | 0.50 | 0.59 |
| kuhn13rare nash/flip | full/union@1e-05 | 1.5e-03 (0.75) | 2.2e+05 | 2.2e+05 | — | 0.0e+00 | 2.0e-13 | 0.00 | 0.50 | 0.00 |
| kuhn13rare nash/flip | full/union@1e-05+types@1e-06 | 1.5e-03 (0.75) | 5.3e+05 | 5.3e+05 | 5.3e+05 | 0.0e+00 | 2.0e-13 | 0.00 | 0.50 | 0.18 |
| kuhn13rare nash/leak | cfr+/raw | 3.7e-04 (0.19) | 3.4e+04 | — | — | 2.4e-07 | 6.5e-05 | 0.00 | 0.01 | 0.00 |
| kuhn13rare nash/leak | dcfr/raw | 3.7e-04 (0.19) | 8.0e+05 | 1.5e+06 | — | 3.1e-05 | 1.1e-08 | 0.00 | 0.99 | 0.00 |
| kuhn13rare nash/leak | cfr+/strict | 3.7e-04 (0.19) | 5.2e+05 | — | — | 8.9e-07 | 4.9e-05 | 0.00 | 0.01 | 0.00 |
| kuhn13rare nash/leak | bundle/absolute@1e-05 | 3.7e-04 (0.19) | 3.8e+04 | 6.9e+04 | — | 0.0e+00 | 0.0e+00 | 0.00 | 0.50 | 0.00 |
| kuhn13rare nash/leak | bundle/absolute@1e-05+types@1e-06 | 3.7e-04 (0.19) | 1.3e+05 | 2.0e+05 | 2.0e+05 | 0.0e+00 | 0.0e+00 | 0.00 | 0.50 | 0.61 |
| kuhn13rare nash/leak | full/union@1e-05 | 3.7e-04 (0.19) | 2.1e+05 | 2.1e+05 | — | 1.4e-17 | 0.0e+00 | 0.00 | 0.50 | 0.00 |
| kuhn13rare nash/leak | full/union@1e-05+types@1e-06 | 3.7e-04 (0.19) | 5.3e+05 | 5.3e+05 | 5.3e+05 | 1.4e-17 | 0.0e+00 | 0.00 | 0.50 | 0.28 |

Findings:

1. **Uncertified search starves the rare type.** Its counterfactual reach is
   0.002, so regrets accumulate slowly.
   * CFR+ halves M_rare quickly, but after 3e6 work the conditional loss is
     still 3e-5 to 8e-4. The blunder mass stays at 0.09–0.12 on the flip
     fixtures.
   * Strict certified replacement inherits this and stops at 0.43–0.50
     blunder mass.
   * DCFR removes the blunder but moves unrelated types (collateral up to
     1.0) and leaves conditional losses of 2e-4 to 4e-3.
2. **The root bundle repairs the rare type outright.** Each cut is weighted
   by the type's prior, but the trust-region LP moves the row as soon as its
   coefficient favours the change, regardless of reach.
   * On strong bases (Nash, CFR+1024) with absolute tolerance, the blunder
     is gone and M_rare is about 1e-13 conditional by 4–8e4 work.
   * On the weak base (CFR+128) the bundle's point cannot be certified:
     l* from that blueprint's opponent is too weak. The `full` union rule
     then repairs it by about 4e5.
3. **Per-type certification works, but only where the reference is tight.**
   * On Nash bases, the guard certifies U_rare ≤ 1e-6 at the moment of
     repair: 1.1e5 to 2.1e5 work (bundle) and 5.3e5 (`full`).
   * On CFR-trained bases the blueprint's own per-type bound U_i⁰ is loose.
     The certificate is then reached once (CFR+1024 leak, at 2.7e6) or not
     at all.
   * It costs 18–72% of all work and delays repair by 2.5–4×. In one case
     it ends at Δ 1.1e-6 instead of 1.8e-8.
   * τ = 0 and τ = 1e-6 behave identically, because the binding term is
     U_i(anchor).
4. **Collateral.** The bundle leaves unrelated types untouched (0.00) when
   the blueprint is Nash in a uniform game. On the rare-type game it moves
   other rows by up to 1.0. Kuhn-13's equilibria form a continuum, so
   repairing one type shifts the best response of others. The guard bounds
   per-type *loss*, not movement.
5. **Δ can reach 0 while a "blunder" survives.** In uniform Kuhn-13 CFR
   bases, the `full` union rule reaches Δ ≈ 1e-16 with blunder mass 0.73.
   The other types re-equilibrate around the flipped action. Rare-error
   repair must therefore be measured by the type's marginal loss, not by
   the injected action's mass.


### 6.5 Recursive continuation allowance (item 2)

`residual_allowance.py` with `run_residual_followup.py allowance`.

* **Fixtures.** 20 Kuhn, 20 Leduc and 4 Kuhn-13 fixtures (every second of
  the non-frozen fixtures and the frozen averages). For each, the root
  window of the pinned game G_d is inflated by s and allocated down the
  region tree, one or two levels.
* **Saturation.** Each leaf region is pushed by bisection toward a random
  target, as far as its own window permits. All leaves are perturbed at once
  and F is checked by an *independent* full best response, in 8 samples per
  configuration.
* **Allocations.** "Targeted" gives the whole allowance to the region with
  the largest opponent-path weight; "unsplit" gives every sharer the whole
  slack.

| game | allocation | levels | slack s | samples | violations | max excess | max excess / s |
|---|---|---|---|---|---|---|---|
| kuhn | gap | 1 | 0 | 160 | 0 | 0.0e+00 | — |
| kuhn | gap | 1 | 1e-05 | 160 | 0 | 4.2e-06 | 0.42 |
| kuhn | gap | 1 | 0.0001 | 160 | 0 | 4.4e-05 | 0.44 |
| kuhn | gap | 1 | 0.001 | 160 | 0 | 4.4e-04 | 0.44 |
| kuhn | gap | 2 | 0 | 160 | 0 | 0.0e+00 | — |
| kuhn | gap | 2 | 1e-05 | 160 | 0 | 4.2e-06 | 0.42 |
| kuhn | gap | 2 | 0.0001 | 160 | 0 | 4.4e-05 | 0.44 |
| kuhn | gap | 2 | 0.001 | 160 | 0 | 4.4e-04 | 0.44 |
| kuhn | targeted | 1 | 0 | 160 | 0 | 0.0e+00 | — |
| kuhn | targeted | 1 | 1e-05 | 160 | 0 | 5.0e-06 | 0.50 |
| kuhn | targeted | 1 | 0.0001 | 160 | 0 | 5.0e-05 | 0.50 |
| kuhn | targeted | 1 | 0.001 | 160 | 0 | 5.0e-04 | 0.50 |
| kuhn | unsplit | 1 | 0 | 160 | 68 | 2.4e-05 | — |
| kuhn | unsplit | 1 | 1e-05 | 160 | 25 | 2.9e-05 | 2.86 |
| kuhn | unsplit | 1 | 0.0001 | 160 | 0 | 8.8e-05 | 0.88 |
| kuhn | unsplit | 1 | 0.001 | 160 | 0 | 8.9e-04 | 0.89 |
| kuhn13 | gap | 1 | 0 | 32 | 0 | 0.0e+00 | — |
| kuhn13 | gap | 1 | 1e-05 | 32 | 0 | 1.1e-06 | 0.11 |
| kuhn13 | gap | 1 | 0.0001 | 32 | 0 | 1.1e-05 | 0.11 |
| kuhn13 | gap | 1 | 0.001 | 32 | 0 | 1.2e-04 | 0.12 |
| kuhn13 | gap | 2 | 0 | 32 | 0 | 0.0e+00 | — |
| kuhn13 | gap | 2 | 1e-05 | 32 | 0 | 1.1e-06 | 0.11 |
| kuhn13 | gap | 2 | 0.0001 | 32 | 0 | 1.1e-05 | 0.11 |
| kuhn13 | gap | 2 | 0.001 | 32 | 0 | 1.2e-04 | 0.12 |
| kuhn13 | targeted | 1 | 0 | 32 | 0 | 0.0e+00 | — |
| kuhn13 | targeted | 1 | 1e-05 | 32 | 0 | 5.8e-06 | 0.58 |
| kuhn13 | targeted | 1 | 0.0001 | 32 | 0 | 5.8e-05 | 0.58 |
| kuhn13 | targeted | 1 | 0.001 | 32 | 0 | 5.8e-04 | 0.58 |
| kuhn13 | unsplit | 1 | 0 | 32 | 0 | 0.0e+00 | — |
| kuhn13 | unsplit | 1 | 1e-05 | 32 | 7 | 1.3e-05 | 1.27 |
| kuhn13 | unsplit | 1 | 0.0001 | 32 | 7 | 1.3e-04 | 1.27 |
| kuhn13 | unsplit | 1 | 0.001 | 32 | 7 | 1.3e-03 | 1.27 |
| leduc | gap | 1 | 0 | 160 | 0 | 0.0e+00 | — |
| leduc | gap | 1 | 1e-05 | 160 | 0 | 8.1e-06 | 0.81 |
| leduc | gap | 1 | 0.0001 | 160 | 0 | 9.2e-05 | 0.92 |
| leduc | gap | 1 | 0.001 | 160 | 0 | 9.4e-04 | 0.94 |
| leduc | gap | 2 | 0 | 160 | 0 | 0.0e+00 | — |
| leduc | gap | 2 | 1e-05 | 160 | 0 | 6.0e-06 | 0.60 |
| leduc | gap | 2 | 0.0001 | 160 | 0 | 6.7e-05 | 0.67 |
| leduc | gap | 2 | 0.001 | 160 | 0 | 6.8e-04 | 0.68 |
| leduc | targeted | 1 | 0 | 160 | 0 | 0.0e+00 | — |
| leduc | targeted | 1 | 1e-05 | 160 | 0 | 9.1e-06 | 0.91 |
| leduc | targeted | 1 | 0.0001 | 160 | 0 | 9.6e-05 | 0.96 |
| leduc | targeted | 1 | 0.001 | 160 | 0 | 9.6e-04 | 0.96 |
| leduc | unsplit | 1 | 0 | 160 | 55 | 1.5e-03 | — |
| leduc | unsplit | 1 | 1e-05 | 160 | 102 | 1.5e-03 | 147.28 |
| leduc | unsplit | 1 | 0.0001 | 160 | 106 | 1.5e-03 | 15.23 |
| leduc | unsplit | 1 | 0.001 | 160 | 120 | 2.7e-03 | 2.72 |

Findings:

* **Proposition D1 holds.** Split (gap) and targeted allocations never
  exceeded s in 4,224 jointly saturated samples, at one or two recursion
  levels, including s = 0 (milestone 1's own windows).
* **The bound is nearly tight.** Saturated perturbations use up to 94% of
  the allowance in Leduc (96% targeted), 44–50% in Kuhn and 11–58% in
  Kuhn-13. The slack is a real, spendable resource, not a vacuous bound.
* **Two-level recursion keeps soundness at slightly lower utilisation.**
  Leduc uses 68% at two levels against 94% at one, because the split
  passes slack to more holders.
* **Giving every sharer the whole slack is unsound.** In Leduc it violated
  the bound in 55–120 of 160 samples, by up to 147× the allowance (1.5e-3
  excess at s = 1e-5). Even with s = 0 the excess was 1.5e-3, the
  unsplit gap-mode slack itself. Kuhn and Kuhn-13 also violate.
* **Allowances can be steered economically.** Concentrating the whole
  allowance on one region is as safe as the equal split and uses more of it.
  Any allocation with total ≤ s is admissible, so a sensitivity or control
  model may choose where to spend the error budget without touching the
  guarantee.


### 6.6 Certification requirements versus permitted risk (item 4)

`run_residual_followup.py tolerance` sweeps the permitted risk
ε ∈ {0, 1e-8, …, 1e-2} for four rules:

* fixtures: the non-frozen fixtures and the late and final frozen averages
  (27 per game for Kuhn and Leduc, 7 for Kuhn-13);
* budgets: 1e6 for Kuhn, 1e7 for Leduc, 3e6 for Kuhn-13.

"Changed" counts fixtures whose deployed root ever moved. "Realised
deterioration" is the largest actual Δ(deployed) − Δ(blueprint) over the
whole run.


**kuhn**

| method | ε | changed (of n) | median first change | settle ≤ Δ_bp/10 | max realised deterioration | realised/ε | certification share | final median Δ |
|---|---|---|---|---|---|---|---|---|
| bundle/absolute | 0 | 6/27 | 1.7e+03 | 6/26 at 1.7e+03 | 0.0e+00 | — | 0.25 | 4.3e-07 |
| bundle/absolute | 1e-08 | 8/27 | 1.7e+03 | 8/26 at 1.7e+03 | 0.0e+00 | 0 | 0.25 | 1.9e-07 |
| bundle/absolute | 1e-07 | 8/27 | 1.7e+03 | 8/26 at 1.7e+03 | 0.0e+00 | 0 | 0.25 | 1.9e-07 |
| bundle/absolute | 1e-06 | 26/27 | 1.1e+03 | 26/26 at 1.1e+03 | 0.0e+00 | 0 | 0.25 | 2.8e-17 |
| bundle/absolute | 1e-05 | 26/27 | 1.1e+03 | 26/26 at 1.1e+03 | 0.0e+00 | 0 | 0.25 | 2.8e-17 |
| bundle/absolute | 0.0001 | 26/27 | 1.1e+03 | 26/26 at 1.1e+03 | 0.0e+00 | 0 | 0.25 | 2.8e-17 |
| bundle/absolute | 0.001 | 26/27 | 1.1e+03 | 26/26 at 1.1e+03 | 0.0e+00 | 0 | 0.25 | 2.8e-17 |
| bundle/absolute | 0.01 | 26/27 | 9.4e+02 | 26/26 at 1.1e+03 | 0.0e+00 | 0 | 0.25 | 2.8e-17 |
| cfr+/union | 0 | 14/27 | 2.8e+03 | 14/26 at 4.6e+03 | 0.0e+00 | — | 0.45 | 5.7e-06 |
| cfr+/union | 1e-08 | 14/27 | 2.8e+03 | 14/26 at 4.6e+03 | 0.0e+00 | 0 | 0.45 | 5.7e-06 |
| cfr+/union | 1e-07 | 14/27 | 2.8e+03 | 14/26 at 4.6e+03 | 0.0e+00 | 0 | 0.45 | 5.7e-06 |
| cfr+/union | 1e-06 | 18/27 | 2.8e+03 | 14/26 at 4.6e+03 | 1.0e-07 | 0.1 | 0.45 | 5.7e-06 |
| cfr+/union | 1e-05 | 20/27 | 2.8e+03 | 14/26 at 4.6e+03 | 1.3e-07 | 0.013 | 0.45 | 5.7e-06 |
| cfr+/union | 0.0001 | 20/27 | 2.8e+03 | 14/26 at 4.6e+03 | 1.3e-07 | 0.0013 | 0.45 | 5.0e-06 |
| cfr+/union | 0.001 | 20/27 | 2.8e+03 | 14/26 at 4.1e+03 | 1.3e-07 | 0.00013 | 0.45 | 5.0e-06 |
| cfr+/union | 0.01 | 20/27 | 2.7e+03 | 14/26 at 4.2e+03 | 1.3e-07 | 1.3e-05 | 0.45 | 5.0e-06 |
| full/anchored | 0 | 14/27 | 3.6e+03 | 14/26 at 3.6e+03 | 0.0e+00 | — | 0.47 | 6.9e-17 |
| full/anchored | 1e-08 | 14/27 | 3.6e+03 | 14/26 at 3.6e+03 | 0.0e+00 | 0 | 0.47 | 6.9e-17 |
| full/anchored | 1e-07 | 17/27 | 4.2e+03 | 17/26 at 4.2e+03 | 0.0e+00 | 0 | 0.47 | 5.6e-17 |
| full/anchored | 1e-06 | 26/27 | 4.1e+03 | 26/26 at 4.2e+03 | 1.0e-07 | 0.1 | 0.47 | 2.8e-17 |
| full/anchored | 1e-05 | 26/27 | 3.6e+03 | 26/26 at 4.2e+03 | 1.3e-07 | 0.013 | 0.47 | 4.2e-17 |
| full/anchored | 0.0001 | 26/27 | 3.6e+03 | 26/26 at 4.2e+03 | 1.3e-07 | 0.0013 | 0.47 | 4.2e-17 |
| full/anchored | 0.001 | 26/27 | 3.6e+03 | 26/26 at 4.2e+03 | 1.3e-07 | 0.00013 | 0.47 | 4.2e-17 |
| full/anchored | 0.01 | 26/27 | 2.8e+03 | 26/26 at 4.2e+03 | 1.3e-07 | 1.3e-05 | 0.47 | 4.2e-17 |
| full/union | 0 | 14/27 | 3.6e+03 | 14/26 at 3.6e+03 | 0.0e+00 | — | 0.47 | 6.9e-17 |
| full/union | 1e-08 | 14/27 | 3.6e+03 | 14/26 at 3.6e+03 | 0.0e+00 | 0 | 0.47 | 6.9e-17 |
| full/union | 1e-07 | 17/27 | 4.2e+03 | 17/26 at 4.2e+03 | 0.0e+00 | 0 | 0.47 | 5.6e-17 |
| full/union | 1e-06 | 26/27 | 4.1e+03 | 26/26 at 4.2e+03 | 1.0e-07 | 0.1 | 0.47 | 4.2e-17 |
| full/union | 1e-05 | 26/27 | 3.6e+03 | 26/26 at 4.2e+03 | 1.3e-07 | 0.013 | 0.47 | 4.2e-17 |
| full/union | 0.0001 | 26/27 | 3.6e+03 | 26/26 at 4.2e+03 | 1.3e-07 | 0.0013 | 0.47 | 4.2e-17 |
| full/union | 0.001 | 26/27 | 3.6e+03 | 26/26 at 4.2e+03 | 1.3e-07 | 0.00013 | 0.47 | 4.2e-17 |
| full/union | 0.01 | 26/27 | 2.8e+03 | 26/26 at 4.2e+03 | 1.3e-07 | 1.3e-05 | 0.47 | 4.2e-17 |

**kuhn13**

| method | ε | changed (of n) | median first change | settle ≤ Δ_bp/10 | max realised deterioration | realised/ε | certification share | final median Δ |
|---|---|---|---|---|---|---|---|---|
| bundle/absolute | 0 | 4/7 | 4.2e+04 | 3/6 at 4.6e+04 | 0.0e+00 | — | 0.19 | 6.7e-16 |
| bundle/absolute | 1e-08 | 4/7 | 4.2e+04 | 3/6 at 4.6e+04 | 0.0e+00 | 0 | 0.19 | 6.7e-16 |
| bundle/absolute | 1e-07 | 4/7 | 4.2e+04 | 3/6 at 4.6e+04 | 0.0e+00 | 0 | 0.19 | 6.7e-16 |
| bundle/absolute | 1e-06 | 4/7 | 4.2e+04 | 3/6 at 4.6e+04 | 0.0e+00 | 0 | 0.19 | 6.7e-16 |
| bundle/absolute | 1e-05 | 4/7 | 4.2e+04 | 3/6 at 4.6e+04 | 0.0e+00 | 0 | 0.19 | 6.7e-16 |
| bundle/absolute | 0.0001 | 5/7 | 3.9e+04 | 5/6 at 4.6e+04 | 0.0e+00 | 0 | 0.19 | 6.7e-16 |
| bundle/absolute | 0.001 | 6/7 | 3.4e+04 | 6/6 at 3.7e+04 | 0.0e+00 | 0 | 0.19 | 1.5e-16 |
| bundle/absolute | 0.01 | 6/7 | 3.0e+04 | 6/6 at 3.7e+04 | 0.0e+00 | 0 | 0.19 | 1.5e-16 |
| cfr+/union | 0 | 6/7 | 1.2e+05 | 6/6 at 2.9e+05 | 0.0e+00 | — | 0.51 | 1.0e-06 |
| cfr+/union | 1e-08 | 6/7 | 1.2e+05 | 6/6 at 2.9e+05 | 0.0e+00 | 0 | 0.51 | 1.0e-06 |
| cfr+/union | 1e-07 | 6/7 | 1.2e+05 | 6/6 at 2.9e+05 | 0.0e+00 | 0 | 0.51 | 4.7e-08 |
| cfr+/union | 1e-06 | 6/7 | 1.2e+05 | 6/6 at 2.9e+05 | 0.0e+00 | 0 | 0.51 | 4.7e-08 |
| cfr+/union | 1e-05 | 6/7 | 1.2e+05 | 6/6 at 2.9e+05 | 0.0e+00 | 0 | 0.51 | 4.7e-08 |
| cfr+/union | 0.0001 | 6/7 | 8.7e+04 | 6/6 at 2.9e+05 | 0.0e+00 | 0 | 0.51 | 4.7e-08 |
| cfr+/union | 0.001 | 6/7 | 7.1e+04 | 6/6 at 2.9e+05 | 0.0e+00 | 0 | 0.51 | 4.7e-08 |
| cfr+/union | 0.01 | 6/7 | 5.5e+04 | 6/6 at 2.9e+05 | 0.0e+00 | 0 | 0.51 | 4.7e-08 |
| full/anchored | 0 | 6/7 | 1.5e+05 | 6/6 at 2.4e+05 | 0.0e+00 | — | 0.40 | 2.8e-17 |
| full/anchored | 1e-08 | 6/7 | 1.5e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/anchored | 1e-07 | 6/7 | 1.5e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/anchored | 1e-06 | 6/7 | 1.5e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/anchored | 1e-05 | 6/7 | 1.3e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/anchored | 0.0001 | 6/7 | 1.0e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/anchored | 0.001 | 6/7 | 8.9e+04 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/anchored | 0.01 | 6/7 | 6.8e+04 | 6/6 at 2.7e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/union | 0 | 6/7 | 1.5e+05 | 6/6 at 2.4e+05 | 0.0e+00 | — | 0.40 | 2.8e-17 |
| full/union | 1e-08 | 6/7 | 1.5e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/union | 1e-07 | 6/7 | 1.5e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/union | 1e-06 | 6/7 | 1.5e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/union | 1e-05 | 6/7 | 1.3e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/union | 0.0001 | 6/7 | 1.0e+05 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/union | 0.001 | 6/7 | 8.9e+04 | 6/6 at 2.4e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |
| full/union | 0.01 | 6/7 | 6.8e+04 | 6/6 at 2.7e+05 | 0.0e+00 | 0 | 0.40 | 2.8e-17 |

**leduc**

| method | ε | changed (of n) | median first change | settle ≤ Δ_bp/10 | max realised deterioration | realised/ε | certification share | final median Δ |
|---|---|---|---|---|---|---|---|---|
| bundle/absolute | 0 | 0/27 | — | 0/26 at — | 0.0e+00 | — | 0.05 | 2.5e-03 |
| bundle/absolute | 1e-08 | 2/27 | 6.4e+04 | 2/26 at 6.4e+04 | 0.0e+00 | 0 | 0.05 | 4.9e-08 |
| bundle/absolute | 1e-07 | 2/27 | 6.4e+04 | 2/26 at 6.4e+04 | 0.0e+00 | 0 | 0.05 | 4.9e-08 |
| bundle/absolute | 1e-06 | 2/27 | 6.4e+04 | 2/26 at 6.4e+04 | 0.0e+00 | 0 | 0.05 | 4.9e-08 |
| bundle/absolute | 1e-05 | 25/27 | 6.8e+04 | 14/26 at 6.7e+04 | 4.9e-09 | 0.00049 | 0.05 | 1.8e-08 |
| bundle/absolute | 0.0001 | 25/27 | 6.8e+04 | 14/26 at 6.7e+04 | 4.9e-09 | 4.9e-05 | 0.05 | 1.8e-08 |
| bundle/absolute | 0.001 | 25/27 | 6.8e+04 | 14/26 at 6.7e+04 | 4.9e-09 | 4.9e-06 | 0.05 | 1.8e-08 |
| bundle/absolute | 0.01 | 25/27 | 6.7e+04 | 14/26 at 5.9e+04 | 4.9e-09 | 4.9e-07 | 0.05 | 1.8e-08 |
| cfr+/union | 0 | 14/27 | 9.7e+05 | 14/26 at 9.7e+05 | 0.0e+00 | — | 0.47 | 8.8e-06 |
| cfr+/union | 1e-08 | 14/27 | 9.7e+05 | 14/26 at 9.7e+05 | 0.0e+00 | 0 | 0.47 | 8.8e-06 |
| cfr+/union | 1e-07 | 14/27 | 9.7e+05 | 14/26 at 9.7e+05 | 0.0e+00 | 0 | 0.47 | 8.8e-06 |
| cfr+/union | 1e-06 | 14/27 | 9.7e+05 | 14/26 at 9.7e+05 | 0.0e+00 | 0 | 0.47 | 8.8e-06 |
| cfr+/union | 1e-05 | 16/27 | 3.2e+05 | 14/26 at 9.7e+05 | 0.0e+00 | 0 | 0.47 | 8.8e-06 |
| cfr+/union | 0.0001 | 16/27 | 3.2e+05 | 14/26 at 9.7e+05 | 0.0e+00 | 0 | 0.47 | 2.2e-07 |
| cfr+/union | 0.001 | 16/27 | 3.2e+05 | 14/26 at 8.2e+05 | 0.0e+00 | 0 | 0.47 | 2.2e-07 |
| cfr+/union | 0.01 | 16/27 | 3.0e+05 | 14/26 at 4.6e+05 | 0.0e+00 | 0 | 0.47 | 2.2e-07 |
| full/anchored | 0 | 14/27 | 9.0e+05 | 14/26 at 9.0e+05 | 0.0e+00 | — | 0.44 | 2.5e-08 |
| full/anchored | 1e-08 | 14/27 | 3.3e+05 | 14/26 at 3.3e+05 | 0.0e+00 | 0 | 0.44 | 2.4e-08 |
| full/anchored | 1e-07 | 14/27 | 3.3e+05 | 14/26 at 3.3e+05 | 0.0e+00 | 0 | 0.44 | 2.4e-08 |
| full/anchored | 1e-06 | 16/27 | 3.3e+05 | 14/26 at 3.3e+05 | 1.0e-09 | 0.001 | 0.44 | 1.9e-08 |
| full/anchored | 1e-05 | 25/27 | 3.1e+05 | 14/26 at 3.0e+05 | 1.4e-09 | 0.00014 | 0.44 | 1.9e-08 |
| full/anchored | 0.0001 | 25/27 | 3.1e+05 | 14/26 at 3.0e+05 | 1.4e-09 | 1.4e-05 | 0.44 | 1.9e-08 |
| full/anchored | 0.001 | 25/27 | 3.0e+05 | 14/26 at 3.0e+05 | 1.4e-09 | 1.4e-06 | 0.44 | 1.9e-08 |
| full/anchored | 0.01 | 25/27 | 2.9e+05 | 14/26 at 2.9e+05 | 1.4e-09 | 1.4e-07 | 0.44 | 1.9e-08 |
| full/union | 0 | 14/27 | 9.0e+05 | 14/26 at 9.0e+05 | 0.0e+00 | — | 0.44 | 2.5e-08 |
| full/union | 1e-08 | 14/27 | 3.3e+05 | 14/26 at 3.3e+05 | 0.0e+00 | 0 | 0.44 | 2.4e-08 |
| full/union | 1e-07 | 14/27 | 3.3e+05 | 14/26 at 3.3e+05 | 0.0e+00 | 0 | 0.44 | 2.4e-08 |
| full/union | 1e-06 | 16/27 | 3.3e+05 | 14/26 at 3.3e+05 | 1.0e-09 | 0.001 | 0.44 | 1.9e-08 |
| full/union | 1e-05 | 25/27 | 3.1e+05 | 14/26 at 3.0e+05 | 1.4e-09 | 0.00014 | 0.44 | 1.9e-08 |
| full/union | 0.0001 | 25/27 | 3.1e+05 | 14/26 at 3.0e+05 | 1.4e-09 | 1.4e-05 | 0.44 | 1.9e-08 |
| full/union | 0.001 | 25/27 | 3.0e+05 | 14/26 at 3.0e+05 | 1.4e-09 | 1.4e-06 | 0.44 | 1.9e-08 |
| full/union | 0.01 | 25/27 | 2.9e+05 | 14/26 at 2.9e+05 | 1.4e-09 | 1.4e-07 | 0.44 | 1.9e-08 |

Figure: `results/residual-refinement/tolerance.png`. The top row shows the
median work to settle, over the fixtures that settled; the counts are in the
table.

Findings:

1. **Certification responds to ε as a threshold, not a smooth trade-off.**
   Each controller has a witness-precision floor, roughly
   u(best candidate) − (l_a or l*). Below it almost nothing is accepted;
   above it almost everything is.
   * Leduc: the bundle accepts on 2 of 27 fixtures for ε ≤ 1e-6 and on 25
     of 27 for ε ≥ 1e-5.
   * Kuhn: the switch lies between 1e-7 and 1e-6.
   * Kuhn-13: the bundle's floor is between 1e-5 and 1e-3, set by the
     CFR-trained blueprints' l*.
   * Raising ε further buys almost no speed. The median first change in
     Leduc goes from 3.3e5 to 2.9e5 between 1e-6 and 1e-2.
2. **The permitted risk is almost never consumed.** The worst realised
   deterioration over all ε is 1.4e-9 in Leduc, 1.3e-7 in Kuhn and 0 in
   Kuhn-13. That is at most 0.1·ε at the smallest ε where any occurs, and
   under 1e-4·ε at ε ≥ 1e-4. Tolerance pays for *witness imprecision*, not
   for actual loss: the accepted candidates are genuinely better or equal.
3. **ε = 0 is strict replacement plus exact-optimality acceptance.** It still
   repairs the corrupted fixtures, where the gaps are large (14 of 27 in
   Kuhn and Leduc), but it never certifies the small improvements available
   on strong blueprints.
4. **The certification share does not depend on ε.** It is about 0.44–0.47
   with an anchor stream and 0.05–0.25 for the bundle. Stream weights are
   fixed, so ε changes *when* a certificate closes, not what it costs.
   An adaptive controller could stop the P stream once the limit is met.
   That is a natural target for the control head (Section 6.7).
5. **Practical rule.** Set ε just above the blueprint's own witness floor,
   u_bp − l*_bp, measurable online from one best-response pass on the blueprint. A larger ε is
   wasted. A smaller one turns a residual controller back into strict
   replacement.


### 6.7 Traces for future control and risk heads (item 5)

`run_residual_followup.py traces` writes one JSON line per trajectory to
`results/residual-refinement/raw/traces-<game>.jsonl.gz`, schema
`negamix-residual-trace/1`.

* **Trajectories.** The `full` union controller (ε = 1e-6 and 1e-4) on Kuhn,
  Kuhn-13 and Leduc fixtures: frozen averages of seed 0, the Nash
  corruptions and the frozen corruptions. Every decision is one record.
* **Forked slates.** At 8 log-spaced decisions, the controller is
  deep-copied and *every* available operation (G, P, B) is applied with
  chunk sizes ×1 and ×4. This gives counterfactual cost and gain targets
  for the operations the controller did not choose, as PR #45 asks for to
  avoid selection bias.

Each record holds:

| field | content | online? |
|---|---|---|
| `op`, `chunk`, `cost` | the operation taken, its iterations, work by bucket | yes |
| `state.features` | online features *before* the operation | yes |
| `features` | online features *after* it | yes |
| `slate[]` | for each forked operation: `op`, `chunk`, `cost`, post-fork `features` | yes |
| `oracle`, `state.oracle`, `slate[].oracle` | exact Δ of deployed, candidate, anchor (and bundle) roots | **no**: training labels only |

Online features: work and its split, ε, rule, deployed kind, anchor count,
ledger, number of admissible candidates, the certified gaps (u_c − l*,
u_a − l_a, u_a − l*, l_a − l*, u_d − l*, lim − u_d), per-row shifts of the
candidate and deployed roots, type priors, and bundle state (gap, radius,
evaluations, cuts). Per-type upper bounds are included when enabled.

Uses:

* **Control head.** Predict the gain and cost of each slate operation, i.e.
  the label difference divided by `cost`.
* **Risk head.** Predict the actual deterioration Δ(deployed) − Δ(blueprint)
  and its tail from the online gaps.

Oracle values must never enter the online feature set.

| game | trajectories | decisions | forked operations | decisions worse than blueprint | P(gain > 0): G / P / B |
|---|---|---|---|---|---|
| kuhn | 28 | 986 | 900 | 112 | 0.07 / 0.01 / 0.29 |
| kuhn13 | 14 | 378 | 412 | 40 | 0.41 / 0.11 / 0.33 |
| leduc | 28 | 830 | 808 | 169 | 0.03 / 0.00 / 0.10 |

Gains are sparse. Most forked operations leave the deployed root's actual Δ
unchanged; the table shows the fraction with positive gain. The bundle is
the operation most often useful in Kuhn and Leduc, and the generator in
Kuhn-13. The anchor's pinned stream almost never changes the deployed root
directly; its value is the certificate it enables later. A control head
therefore needs multi-step credit assignment rather than one-step gains. The
decisions worse than the blueprint are the tolerated (≤ ε) deployments, which
are the positive examples for the risk head.


### 6.8 Memory and latency

The optimizer state per stream is four tables of the game's information-set
shape (Leduc: 288 × 3 floats). `full` holds two streams (about 54 kB in
Leduc) plus cuts of about 50 bytes each. The bundle's master problem is an LP
with |R|·|A| + 1 variables; its wall time is included in the clocks but not
in the work counts. Median wall time per Leduc run to 1e7 is 1–6 s in
Python/numba.

## 7. Guarantees, heuristics, negative results and open questions

### Proven (with the regression test that exercises each)

| statement | where |
|---|---|
| Resolve ⊆ tight entry caps ⊆ gap caps, all sound | Prop. A1 |
| Safe resolving below the root leaves Δ unchanged and only lowers u | Prop. A2 |
| Complete-strategy and pinned-root safety are not monotone in each other | Prop. A3; `test_complete_safe_root_resolve_can_worsen_pinned_loss`; §6.1 |
| Exact gadget solutions satisfy every margin | `test_gadget_equilibrium_is_safe_but_finite_iterates_are_not` |
| Anchored, absolute and union rules: φ(d_t) ≤ φ(σ) + ε for every t (no accumulation) | Prop. T1; `test_tolerance_rules_bound_deterioration` |
| Strict rule: actual Δ nonincreasing | R2 (PR #37); same test |
| Ledger telescopes and is dominated by an anchor with a retained bound | Prop. T2 |
| Union rule converges for constant ε with a full-depth CFR stream | Prop. T3; `test_union_converges_with_constant_tolerance` |
| Chords certify partial steps for free, never strict improvement past the endpoints | Prop. T4; `test_assembly_and_mixture_are_valid_witnesses` |
| Rowwise assemblies are valid complete witnesses | §2.5; same test |
| The bundle's points are exact upper witnesses; the bundle never exceeds F(blueprint) | `test_bundle_matches_frozen_lp_and_never_exceeds_blueprint` |
| Tolerance slack composes as a split recursive continuation allowance | Prop. D1; `test_tolerance_slack_composes_as_continuation_allowance`; §6.5 |
| Per-type bounds are valid; the guard bounds per-type loss by max(τ, U_i⁰) | Prop. D2; `test_per_type_bounds_are_valid_and_repair_rare_error` |
| With the deployed witness retained, u_deployed is nonincreasing under the absolute limit | `test_absolute_rule_keeps_tolerated_deployments` |

### Heuristic (no guarantee claimed)

* Choosing, among admissible candidates, the one with the smallest certified
  upper bound. It picks the best *witness*, not the best decision. That was
  the cause of the regression fixed in this milestone.
* The stream weights (0.4/0.3/0.3), chunk growth 1.25, the bundle's trust
  region constants and its rebase rule, `rowwise_cap = 3`, and the MMD and
  prior hyperparameters (η = 0.5, α = 0.1, period 16; T₀ = 64). None was
  tuned on the test fixtures beyond the pilot runs reported here.
* Proposition D1's economic allocation (which region receives allowance).
  Only soundness of *any* allocation is proven.

### Negative results

* Every uncertified generator degrades strong blueprints at moderate
  budgets: warm CFR+/DCFR, statistics-preserving CFR, and MMD with fixed or
  moving magnets. It also degrades the exact Nash control.
* Finite CFR iterates of Resolve and Maxmargin gadgets violate safety in
  43–98% of subgames.
* The complete-safe frozen-continuation root re-solve worsens Leduc pinned
  loss as often as it improves it.
* Weak Leduc blueprints cannot be certifiably improved before about 1e7
  work. Their error is in the continuation (E ≫ Δ).
* The cheap bundle-plus-absolute path needs a near-equilibrium opponent half
  in the blueprint. Without it the path certifies nothing.
* Opponent-side best-response line search (a Frank–Wolfe step on l) stalls
  at the nonsmooth Nash point. It is not kept in the code.
* Rowwise and chord candidates did not pay for their best responses in this
  grid.
* Per-type certification is expensive (18–78% of the work) and only bites
  when the blueprint's per-type bound is tight.

### Open questions

* Cheap tightening of l_a for a moved anchor. Codex's rival planes (PR #46)
  are the natural source.
* An economical allocation of continuation allowances, combining D1 with
  Codex's sensitivity estimates (PR #48).
* Per-type bounds without one pinned game per type and candidate. Pinned
  games could be shared across candidates that differ in one row.
* Whether learned control and risk heads trained on the archived traces can
  replace the fixed stream weights without losing T1 and T3. Their outputs
  may only choose operations and never enter a certificate.
* Larger games: the Python/numba prototype is not optimised. As PR #45
  directs, nothing has been ported to C++ yet.


## 8. Reproduction

From `training/`, with `PYTHONPATH=.`:

* `INPUTS` is the frozen PR #29 checkpoint directory: the `*-raw.json.gz`
  and `*.npz` files used by PRs #30 and #37.
* `R` is an output directory.
* Every run is deterministic.

1. Build the fixtures for all games and Kuhn-13:

   ~~~sh
   python residual_inputs.py --inputs $INPUTS --output $R/inputs
   ~~~

2. Run the main grid, one command per game; Leduc and Kuhn-13 accept
   `--shard k/n`:

   ~~~sh
   for g in pennies rps perturbed kuhn leduc kuhn13; do
     python run_residual.py --inputs $R/inputs --output $R/runs/$g-s0.jsonl.gz --game $g
   done
   ~~~

3. Run the safe-resolving study:

   ~~~sh
   python run_residual_safety.py --inputs $R/inputs --output $R/runs/safety.json
   ~~~

4. Run the follow-up studies:

   ~~~sh
   python run_residual_followup.py types --output $R/followup/types.jsonl.gz
   python run_residual_followup.py allowance --inputs $R/inputs --output $R/followup/allowance.json
   for g in kuhn leduc kuhn13; do
     python run_residual_followup.py tolerance --game $g --inputs $R/inputs --output $R/followup/tolerance-$g.jsonl.gz
     python run_residual_followup.py traces --game $g --inputs $R/inputs --output $R/followup/traces-$g.jsonl.gz
   done
   ~~~

5. Build the summaries, tables and figures:

   ~~~sh
   python report_residual.py --runs $R/runs --output $R/report
   python report_residual_followup.py --runs $R/followup --output $R/report
   ~~~

6. Run the tests:

   ~~~sh
   python -m pytest test_residual.py
   ~~~

Compute: the main grid took about 2.5 h on 4 cores (Leduc dominates), and
the follow-ups about 1 h.
