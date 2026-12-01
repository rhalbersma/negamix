# Compositional nested strategic search

License: Boost Software License 1.0.

## Scope

This milestone extends PR #30's certified root replacement to replacements at arbitrary descendant boundaries of the search tree. It builds on the explicit-history kernel, frozen readouts and response maps from PRs #29–30. PR #26's nested resolving served as a correctness reference only. No strategic network weights changed. Game-specific logic stays in the existing adapters. Regions, messages, certificates, composition, the local optimizer and the budget controls are all generic.

The implementation lives in `training/negamix_nested.py`. The synthetic fixtures are in `training/nested_fixtures.py`, the structural tests in `training/test_negamix_nested.py`, the experiments in `training/run_nested_negamix.py`, `run_nested_selective.py`, `run_nested_ceiling.py`, `nested_reach_probe.py` and `nested_approx_probe.py`, and the summaries in `training/report_nested_negamix.py`. Raw results, `summary.json` and figures are in `results/nested-composition/`.

## Outcome

| Acceptance criterion (immediate milestone) | Result |
| --- | --- |
| Generic descendant search | Passed: any closed region, built by a game-independent closure and union-find; random hidden-action games, matrix games, Kuhn and Leduc |
| Explicit inherited message semantics | Passed: section 3 tables; one message per seat and region |
| Justified local certificate conditions | P1–P3 and P7, with counterexamples for each weaker rule |
| Correct handling of changing ancestor reach | Passed: P4–P5; stale messages and maps raise `StaleCertificate`; revalidation is one sparse contraction |
| Independent global verification | Passed: every deployed policy was scored by exact two-seat best responses; 12,152 certified configurations, worst increase 5.6 × 10⁻¹¹ micro-units |
| Exact Nash preservation | Passed: 728 Nash controls, worst certified score 3.8 × 10⁻¹⁰ micro-units; uncertified nested search moved Nash to as much as 625,780 µBB/hand |
| No silent reuse of invalid certificates | Passed: five deliberate staleness tests |
| No poker-specific strategic machinery | Passed: the same code runs all games and random synthetic games |
| Zero-depth, full-depth and negamax specializations preserved | Passed: PR #29 and #30 suites unchanged; full-depth local optimizer equals the canonical kernel to 10⁻¹²; perfect-information nested search equals negamax |

| Subsequent milestones | Result |
| --- | --- |
| Persistent search | Nondegrading incumbent by construction and audit. Explicit transfer rules. Keeping or discounting search-local regrets beats independent restarts, which plateau. Shown on Kuhn and on Leduc at depth ≥ 2 |
| Iterative deepening | Implemented with per-row state transfer. Mixed: helps early blueprints, hurts some converged ones. Not established as beneficial |
| Strategic scouts | Accept/reject/inconclusive by segment convexity. Settles 82% of Leduc certification decisions. 0.62× evaluations with identical deployed quality. No wall-clock gain at this implementation level |
| Selective search | Partial. Unequal per-branch budgets, certified re-search from unchanged inherited messages, and safety all hold. Optimizer traversals fall to 0.62–0.85× with unchanged median quality. **Total work falls only to 0.95–1.04×** because certification dominates, so the work-reduction criterion is not met |
| Exact local optimization (diagnostic) | A per-region LP under the same windows reaches 0.59–0.76× of what 16 CFR iterations reach per sweep on converged Leduc, and exact equilibrium on Kuhn at depth 2. The finite local optimizer, not the certificate, limits quality |
| Compute amplification over further training | Not established on converged Leduc. Single nested sweeps beat both measured training arms in **work units** on 26–41 of 216 earlier-stage Leduc configurations per readout, and on all three seeds for several converged Kuhn DCFR configurations. No nested configuration beats training in **wall time**, because the prototype's Python orchestration dominates |

## 1. Setting

Consider a finite two-player zero-sum game with perfect recall. Histories are stored explicitly in depth-first preorder, chance is absolute, and an information set pools histories that are indistinguishable to its owner. Fix a resolving seat *i* (the hero) and its opponent *o*. Write *x* for the hero's realization plan and *y* for the opponent's. Sequences use global indices: index 0 is the empty sequence, and `1 + I·width + a` is action *a* at information set *I*.

The opponent's best response to *x* is `BR(x) = max_y yᵀ A x`, where `A` holds the opponent's chance-weighted terminal payoffs. Half NashConv is the average of the two seats' best-response terms, and each term depends only on the other seat's strategy. As in PR #30, the two seats are certified separately.

**Region.** A region *R* is a union of subtrees closed under both players' information sets: every information set lies wholly inside or wholly outside *R*. `close_region` computes the smallest such union containing given roots. A layout of *R* at relative strategic depth *d* is its balanced prefix. The prefix retreats until no information set straddles the cutoff, as in PR #30. Its cutoff frontier is partitioned into the finest closed **child regions** by union-find over information sets shared by cutoff subtrees. Every history then lies in exactly one region's prefix at every depth. Public-state subtrees emerge from this rule; nothing poker-specific is involved.

**Entry sequences.** The hero entry sequences T_R are the hero's last sequences at the roots of *R*. The entry reach `r_τ` is the hero's absolute realization of τ: its own action probabilities only, excluding chance and opponent. The opponent entry sequences S_R are the opponent sequences outside *R* into which values from inside *R* aggregate. They are either the opponent's last sequence at a terminal in *R* when that sequence lies outside, or the parent sequence of a top-level opponent information set in *R*.

## 2. Propositions

The proofs are short and use only the structure of the opponent's best-response backup. That backup sums contributions into opponent sequences and maximizes over actions at each opponent information set. Perfect recall makes the backup a tree over opponent sequences.

**P1 (entry decomposition and monotonicity).** For a region *R* there is a vector of local responses `e^R(x) ∈ ℝ^{S_R}` and a function *G* with `BR(x) = G(e^R(x), x_out)`, where `x_out` is the hero's play outside *R*. The component `e^R_σ` is the opponent's best-response value inside *R* credited to σ. *G* is nondecreasing in every component of `e^R`. Moreover, for any δ ≥ 0, `G(e+δ) − G(e) ≤ Γ(δ) ≤ Σ_σ δ_σ`, where Γ is the outside backup applied to δ alone.

*Proof.* Closure under opponent information sets means each opponent information set in *R* is maximized entirely within *R*. Its value enters the outside backup only through its parent sequence, which is either in *R* or in S_R. Terminals in *R* enter through their opponent sequence in the same way. The outside backup composes additions and maxima, which are monotone and satisfy `max(a+α, b+β) ≤ max(a,b) + max(α,β)`. Induction over the backup gives both claims. ∎

**P2 (fixed-reach replacement, case A).** Suppose a replacement changes the hero's play only inside *R*. Then the entry reach is unchanged. If `e^R(x') ≤ e^R(x)` componentwise, then `BR(x') ≤ BR(x)`. This follows from P1. It generalizes PR #26's opponent-rank caps to arbitrary closed regions and entry sequences, and it reduces to PR #30's root test when *R* is the whole game (S_R = {∅}).

**Componentwise is necessary as a local criterion.** `aggregate_counterexample` has the opponent choose L or R and the hero then act without observing the choice. Replacing X by Y lowers the sum of the two components from 3 to 2.5, but raises the L component above the opponent's current best value of 2, so `BR` rises to 2.5. A summed or averaged local inequality is therefore not a valid descendant certificate. The test `test_aggregate_security_is_insufficient` keeps this case.

**P3 (windows and sibling composition, case C).** Windows are allocated top-down from the incumbent's own backup. Start from a window `W_∅ = BR(x_inc)` at the root.

- At an opponent sequence σ, every contribution adds. The slack `W_σ − v_σ` must be **split** among the holders that may move there: opponent information sets with parent σ, and child regions with σ as an entry.
- At an opponent information set *J*, contributions are maximized. Every action of *J* may rise to `W_J` without changing *J*'s value, so **no split is needed** across different actions.

If every child's local responses stay within its windows, the parent's local responses stay within the parent's windows, and the root stays at or below `W_∅`. Disjoint siblings never change each other's entry reach. So sibling replacements compose directly when every window is tight (no slack), and through the split when windows carry gap slack. `test_sibling_slack_must_be_split` shows that granting each of two siblings the full slack raises `BR` from 3 to 5. `test_windows_compose` checks the allocation algebraically on every game.

Two window modes are implemented, and they give two different invariants:

| Mode | Window issued to children | Window used to certify a region's own prefix | Invariant |
| --- | --- | --- | --- |
| tight | each holder's current value | `min(inherited window, current local response)` | every accepted replacement leaves both seats' `BR` unchanged or lower |
| gap | non-best opponent actions may rise to the information-set maximum; summed slack is split equally | inherited window | `BR` stays at or below its value when the windows were issued; re-anchored every sweep |

The gap invariant is weaker than per-step monotonicity. A first property test found exactly this: in top-down order the root's own improvement was redistributed as child slack. No window was violated, but `BR` rose above the previous step while staying below the sweep anchor. A second review found the same weakness in an early tight variant, which certified the prefix against the window issued *before* its children improved. Certifying against `min(inherited, current)` restores per-step monotonicity. A stress test audited 40,439 acceptances on 60 random games under every variant (both orders, scout, persistence, deepening, reductions, LP) and found no per-step increase. The tests assert the invariant that each mode claims.

**P4 (reach dependence, case B).** For fixed hero play β inside *R*, each local response component `e^R_σ(r, β)` is convex and positively homogeneous of degree one in the entry reach *r*. The region's collapsed map (section 3) is linear in *r*. Consequently:

1. A certificate issued at *r* holds at every `c·r` with *c* > 0, but not in general at other reaches. `guessing_counterexample` certifies a separating signal at reach (0.1, 1) and loses at (1, 0.1): the opponent's value goes from 0.5 under pooling to 0.5025.
2. A certificate at zero reach is vacuous. Rows with zero entry reach are therefore never edited: segment interpolation keeps the incumbent at zero own mass. `test_zero_reach_certificate_is_vacuous` shows that an edit invisible at zero reach becomes harmful once the branch activates.
3. Revalidating at a new reach needs no reconstruction. Contract the cached collapsed map with the new *r* and run the region's local backup, at a cost of one sparse product plus one pass over the region's opponent information sets.
4. Basis envelope. Positive homogeneity and subadditivity give `e^R(r', β') ≤ Σ_τ r'_τ e^R(e_τ, β')`. Opponent replies cached at the old reach give a linear lower bound on the incumbent. Comparing the two is a conservative test, valid on a union of polyhedral cones of reaches.

**P5 (sequential composition, case D).** Suppose every accepted replacement is checked against the **current** incumbent, at the **current** entry reach, under **current** covered continuations. Then any sequence of child, parent and repeated nested replacements keeps the invariant of its window mode. This follows by induction from P2 and P3. A certificate is a one-time proof about a specific transition. Earlier child certificates need not remain valid after an ancestor changes. What must never be reused silently are **cached messages and maps**. `test_changing_reach_invalidates_child_certificate` builds the failure: a parent certifies a reach change using the child's pre-replacement map, which claims 0.5 while the true value is 0.5025. The current composed map rejects that change. Versioning (section 4) raises `StaleCertificate` before such reuse.

**P6 (approximate messages, case E).** Let a region's map be replaced by `Ã`, with entrywise error envelope `E ≥ |A − Ã|`. Because `|max u − max v| ≤ max |u − v|`, the local backup applied to `E x` bounds every component `|e_σ − ẽ_σ|` by `ε_σ(x)`. Two consequences follow:

- *Conservative acceptance* `ẽ(x') + ε(x') ≤ W` is exactly safe.
- *Ledger acceptance* `ẽ(x') ≤ W` can overshoot the window only by `Σ_σ max(0, ẽ_σ + ε_σ − W_σ)`. By P1 this sum bounds the increase in global `BR`, and ledgers add along a sequence of acceptances.

Internal estimates may move nonmonotonically. The certified incumbent's bound is what is monotone, or bounded by the ledger.

**P7 (map composition).** Use global sequence indices for rows (opponent sequences) and columns (hero sequences). Then a parent region's exact map equals its prefix-terminal terms plus the sum of its children's **collapsed** maps: maps whose columns are only the children's hero entry sequences, with the children's current hero play folded into the coefficients. Collapsing is a sparse column reweighting followed by a column merge. Explicit history traversal therefore happens only on prefixes. Each history is traversed once per map build, and recomposition after a local change touches only the changed region's ancestors. `test_composed_maps_match_explicit` checks exact agreement (≤ 1e-15) for every region of every game at depths 1 and 2.

## 3. Recursive search contract

A child invocation receives, for each seat:

| Downward field | Quantity | Reach convention | Exact? | Invalidated by | Composition | Size |
| --- | --- | --- | --- | --- | --- | --- |
| `entries`, `reach` | hero entry sequences and their absolute realization | own action probabilities only | exact | any ancestor hero action change | parent computes from its own entry reach and prefix play | \|T_R\| |
| `opponents`, `window` | permitted local response per opponent entry sequence | chance- and hero-reach-weighted opponent payoff, no opponent reach | exact upper bound | ancestor hero change, any sibling acting outside its own window, parent re-allocation | sum-split at sequences, max at information sets (P3) | \|S_R\| |
| `weight` | indicator of the opponent's current best-response path | — | heuristic objective only | incumbent change | inherited along the best path | \|S_R\| |
| `version` | digest of the four fields above | — | — | any field change | — | 32 bytes |
| depth, budget | strategic depth and iteration budget | — | — | — | independent per child | O(1) |

Chance is absolute in the explicit tree, so no separate public-belief message is needed. The local optimizer additionally needs the opponent's absolute reach at the region roots, i.e. the other seat's `reach` field.

A child returns:

| Upward field | Quantity | Exact? | Invalidated by | Composition | Size |
| --- | --- | --- | --- | --- | --- |
| deployed rows | certified hero play inside the region | exact | — | written into the incumbent | region rows |
| collapsed map, per seat | `C_R`: opponent sequences × hero entry sequences, current play folded in | exact (or pruned, P6) | any change of that seat's play inside *R* | summed into the parent map (P7) | nnz of the eliminated region |
| root values | conditional seat-0 value of each root history under the current local profile | exact | any change of either seat inside *R* | parent's cutoff values for its local optimizer | \|roots\| |
| statistics | traversals, evaluations, accepts, rejects, scout outcomes, re-searches | — | — | summed | O(1) |

The collapsed map is the smallest exact reach-dependent message found here. The local responses are convex in *r* and generally not additive across entry columns. A single vector at one reach is therefore insufficient: PR #26 noted this, and P4 and the probes below quantify it. A further structural compression would eliminate opponent information sets whose subtree touches one entry column, since those are linear in *r*. It is not yet implemented.

**Invocation.** `nested(session, region, messages, incumbent, cutoff_values, budget, …)` runs one region:

1. Issue children's messages from the inherited windows and the region's prefix terms plus the children's collapsed maps.
2. Recurse into the children depth-first.
3. Run alternating CFR+ or signed DCFR on the region prefix, using the children's root values at the cutoffs. A perfect-information prefix uses backward induction instead.
4. Certify each seat's prefix rows. Line-search the realization segment from the incumbent to the candidate under every window component, minimizing the weighted local response.
5. Return the incumbent or the certified replacement, together with the collapsed maps and root values.

Bottom-up order recurses into the children before searching the prefix. Top-down order searches the prefix first.

## 4. Versioning

Every cached object carries a digest of exactly what it depends on:

- a `ResponseMap` covers the hero rows folded into its coefficients;
- a `Message` covers its entries, reach, windows and weights, and is checked against the current incumbent's realization;
- collapsed maps are cached by the digest of the covered rows.

`StaleCertificate` is raised when an ancestor's action probabilities change, when a previously unreachable branch activates, when a covered continuation changes, when an inherited window is altered, and when an invalid collapsed map is reused. `test_stale_detection` covers each case. `test_child_order_is_irrelevant_with_tight_windows` checks that reordering independent child searches yields identical incumbents.

## 5. Persistent search, deepening, scouts and reductions

- **Persistent session.** A per-information-set optimizer table (regrets, average numerators, weights and each row's own iteration index) is shared by all regions and survives across sweeps. The certified incumbent is separate and is the only deployed object. Transfer rules at a sweep boundary: `restart` (independent restarts from the current incumbent), `keep`, or `discount` by γ = 0.5. Rows are disjoint across regions at a fixed depth, so the same table also carries over when the region partition changes with depth (iterative deepening).
- **Scout.** By convexity of each local response along the realization segment, two cheap outcomes exist. If the full candidate already fits every window and lowers the objective, it is accepted after one evaluation. If the right directional derivative of the weighted objective at the incumbent is nonnegative, no point on the segment can improve, and the candidate is rejected after one evaluation. Otherwise the scout is inconclusive and the full line search runs (the re-search).
- **Reduction and re-search.** Children off the opponent's current best-response path (zero window weight) are first searched with a reduced iteration budget. If anything in their subtree is accepted, they are re-searched at full budget with the same inherited message, which stays valid because their entry reach is unchanged. A zero reduced budget prunes them.
- **Trajectory focus.** Only the regions on one played path are searched. The remaining regions contribute cached collapsed maps.

## Results

All experiments use PR #29's frozen readouts: 30 neural runs at the early, intermediate, late and final stages, both readouts, plus the Nash controls from PR #30. Root search (PR #30's certified mechanism, rerun on this host), nested search, persistence, deepening, scouts and trajectory search all run on the same blueprints. Training-equivalent cost comes from 2,048-update continuations of both training arms measured on this host. Two cost measures are reported:

- **Wall time** on this host. This is dominated by Python orchestration in the nested prototype. PR #30's root path uses compiled kernels.
- **Work**: history visits plus sparse-coefficient visits for every phase (setup, optimization, map building, messages, certification, root values). One training update is charged two full-tree seat traversals; neural projection work is not charged, which favors training.

A **win** requires a material improvement (≥ 1% and ≥ 10⁻³ micro-units), an observed equal-quality crossing in both training arms, and lower cost than both. If neither arm crossed within its horizon, the result is reported as a **censored lower bound**: horizon work divided by search work.

### Safety

| Game | Certified configurations | Worst increase (µ) | Nash controls | Worst certified Nash (µ) | Uncertified nested: worse / runs | Worst uncertified (µ) | Uncertified from Nash (µ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matching Pennies | 1,450 | 0 | 58 | 0 | 50 / 50 | 999,684 | 500,000 |
| RPS | 1,450 | 0 | 58 | 0 | 50 / 50 | 999,512 | 500,000 |
| Perturbed RPS | 1,450 | 0 | 58 | 0 | 50 / 50 | 499,360 | 250,000 |
| Kuhn | 3,402 | 5.6 × 10⁻¹¹ | 378 | 4.2 × 10⁻¹¹ | 102 / 108 | 415,710 | 78,900 |
| Standard Leduc | 4,400 | 4.9 × 10⁻¹¹ | 176 | 3.8 × 10⁻¹⁰ | 148 / 150 | 1,526,019 | 625,780 |

Matrix-game units are native payoff units, Kuhn uses one ante as the BB-equivalent, and Leduc uses µBB/hand. The structural suite independently audits every single acceptance for its mode's invariant on random hidden-action games, RPS and Kuhn.

### Quality

Median over runs of the best deployed exploitability, relative to the blueprint (lower is better). "One sweep" is the best single nested pass over depth, budget, window mode and order. "Persistent" is 16 certified sweeps of 4 local iterations. "Deepening" is the schedule 1 → 2 (→ 4) → full depth with 16 local iterations per sweep.

| Blueprint | Root (PR #30) | Nested, one sweep (gap) | Persistent restart | Persistent keep | Persistent discount | Deepening (restart) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kuhn early, current | 0.058 | 0.086 | 0.695 | **0.023** | 0.204 | 0.214 |
| Kuhn early, average | 0.372 | 0.393 | 0.435 | **0.241** | 0.290 | 0.734 |
| Kuhn converged, current | 0.394 | 0.690 | 0.960 | **0.151** | 0.567 | 0.914 |
| Kuhn converged, average | 0.602 | 0.602 | 0.386 | **0.191** | 0.337 | 0.442 |
| Leduc early, current | **0.260** | 0.524 | 0.444 | 0.375 | 0.340 | 0.441 |
| Leduc intermediate, current | 0.743 | 0.589 | 0.451 | **0.391** | 0.416 | 0.539 |
| Leduc late, average | 0.947 | 0.932 | 0.893 | 0.867 | **0.822** | 0.894 |
| Leduc converged, current | 0.668 | 0.605 | 0.618 | **0.479** | 0.496 | 0.524 |
| Leduc converged, average | 0.920 | 0.876 | 0.836 | 0.828 | **0.793** | 0.853 |

Among single-shot mechanisms, PR #30's full-depth root optimization remains strongest on early Leduc current policies and on Kuhn current policies. On every later Leduc blueprint, and on the early Leduc average, a single nested sweep beats root search. On converged Kuhn averages the two tie. Persistent sweeps improve further on every Kuhn and Leduc row except early Leduc current policies. On the matrix games, nesting adds little: on converged blueprints root search reaches 0–0.43× and nested search 0.36–0.81×. As the assignment anticipated, these games are better tests of optimization and persistence than of depth.

### Persistence

Restarting the optimizer at every sweep (`restart`) plateaus after about three sweeps. This reproduces PR #30's observation that independently restarted budgets stall. Keeping or discounting the search-local regrets under the certified incumbent keeps improving. Median ratio to blueprint after 1 and 16 sweeps:

| Blueprint, local depth | Restart | Keep | Discount (γ = 0.5) |
| --- | --- | --- | --- |
| Kuhn converged current, d2 | 0.977 → 0.977 | 0.977 → **0.151** | 0.977 → 0.567 |
| Kuhn converged average, d2 | 0.653 → 0.653 | 0.653 → **0.191** | 0.653 → 0.375 |
| Kuhn early average, d2 | 0.673 → 0.630 | 0.673 → **0.104** | 0.673 → 0.337 |
| Leduc converged current, d2 | 0.785 → 0.636 | 0.785 → 0.504 | 0.785 → **0.495** |
| Leduc converged current, d4 | 0.850 → 0.805 | 0.850 → **0.594** | 0.850 → 0.680 |
| Leduc converged average, d2 | 0.946 → 0.836 | 0.946 → 0.842 | 0.946 → **0.802** |
| Leduc converged average, d1 | 0.957 → 0.894 | 0.957 → 0.889 | 0.957 → **0.865** |

At depth 1 on Leduc the three rules differ little. Every region prefix there is a single decision layer, and the incumbent warm start dominates. Persistence matters more as local depth grows. Old regrets are not always valid after the objective changes. In iterative deepening, carrying regrets across depth changes (keep vs restart) gave mixed results. On Kuhn it helped the early average (0.50 vs 0.73) and the converged current policy (0.56 vs 0.91), but hurt the early current policy (0.49 vs 0.21). On Leduc it was worse at every shown stage: converged current 0.57 vs 0.52, converged average 0.89 vs 0.85. No single transfer rule is uniformly best.

### Compute

On the work measure, a nested sweep at depth 1 on Leduc with 4 local iterations costs about 1.3–1.8 × 10⁵ visits, equivalent to 34–48 training updates. Local optimization accounts for about 11,000 visits (roughly three training updates), map building for 51,000, and certification for most of the rest. With the scout, certification uses 0.62× the evaluations.

| Readout group | Root wins (work) | Nested one-sweep wins (work, gap bottom-up) | Persistent keep wins (work) | Root wins (wall) | Nested wins (wall) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leduc earlier stages, current | 24 / 288 | 26 / 216 | 3 / 54 | 22 / 288 | 0 |
| Leduc earlier stages, average | 8 / 288 | 41 / 216 | 3 / 54 | 15 / 288 | 0 |
| Leduc converged, current | 0 / 96 | 1 / 72 | 0 / 18 | 0 / 96 | 0 |
| Leduc converged, average | 0 / 96 | 0 / 72 | 0 / 18 | 2 / 96 | 0 |
| Kuhn converged, average | 9 / 72 | 3 / 48 (tight: 12 / 48) | 0 / 12 | 7 / 72 | 0 |

Repeated across all three seeds at a fixed configuration, on the work measure:

- Leduc CFR+ early current policies: nested gap at depth 1 with 16 iterations; gap at depth 2 with 4 and 16; tight at depth 2 with 16; scout at depths 1 and 2.
- Kuhn DCFR converged averages: tight nested at depth 1 with 4, 16 and 64 iterations, and gap or tight at depth 2 with 16.

Persistent sweeps reach qualities that training did not reach within its horizon (censored), but they spend more work. Their censored lower bounds are at most about 4.5× on Leduc and 5× on Kuhn. Where training does cross, their median observed work multiplier on converged Leduc is 0.007–0.04 for keep and 0.005–0.17 for discount, so measured training is cheaper.

### Trajectory search

Searching only the regions along one played path, the warm latency per region was 5.5 ms at depth 1 and 8.0 ms at depth 2 on Leduc (medians; 6 and 3 regions per path). The first decision of a session also builds the collapsed maps, which took 166 ms and 90 ms in this prototype. On Kuhn the warm per-region latency was 3–4 ms. Trajectory search changed the deployed policy materially in 55–63% of sampled paths.

### Reach dependence (case B)

After random ancestor reach changes, 12% (random games, 106 certified cases) and 13% (Leduc, 60 cases) of previously certified child replacements became invalid. Uniform rescaling preserved all of them, as P4 predicts. The basis-envelope test certified 20% (random) and 69% (Leduc) of the still-valid cases, with no false accepts. Exact revalidation from the cached collapsed map took a median 28–30 µs, and the envelope test 17–21 µs. At this scale, exact revalidation is cheap enough that validity regions do not pay off.

### Approximate messages (case E)

Pruning composed maps at thresholds 10⁻⁴, 10⁻³, 10⁻² and 10⁻¹ kept 100%, 99%, 93% and 62% of the coefficients. Results over 20 random games and the converged and current Kuhn and Leduc readouts:

- **Conservative envelopes** accepted 97%, 97%, 97% and 79% of what exact certification accepted, with zero best-response increases.
- **Ledger acceptance** accepted 98%, 98%, 98% and 92%. At the coarsest threshold it produced two real best-response increases. Both stayed within the ledger bound, which was loose: the largest realized rise was 7.5 × 10⁻⁴ of the ledger.

### Selective search and the LP diagnostic

**Reduction and re-search.** Children off the opponent's current best-response path were first searched with 1 iteration (or pruned, with 0). They were re-searched at the full budget when their reduced subtree produced a certified acceptance. The runs used 4 persistent sweeps at depths 1 and 2 with budgets 4 and 16, on intermediate and converged readouts of all 30 PR #29 runs. Results relative to uniform budgets on Leduc:

| Rule | Optimizer traversals | Total work | Median quality ratio | Quality range | No worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| reduce to 1, re-search | 0.70–0.85× | 1.00–1.04× | 1.0000 | 0.92–1.07 | 67–79% |
| prune (0), re-search | 0.62–0.70× | 0.95–0.99× | 1.0000 | 0.90–1.07 | 62–79% |

Re-search fired on 3,661 of 9,317 reduced Leduc children at depth 1 and budget 4, and on fewer at larger budgets. Every reduced or re-searched result kept its window invariant. Kuhn showed the same pattern with smaller savings (traversals 0.88–1.0×, identical quality). The reduction touches only local optimization, which is a small share of a nested sweep's work at this scale. Reducing certification and message work is the prerequisite for selective depth to pay off.

**Exact local optimization.** Here the local CFR candidate is replaced by an exact LP. It minimizes the same weighted local response subject to every inherited window. The LP solution then goes through the same certification. This LP is the exact optimum of each region's *local* objective, not of global exploitability, so finite CFR can occasionally beat it. In practice it shows how much quality the finite local optimizer leaves behind. Medians over the 12 readouts per stage (two optimizers, three seeds, two readouts):

| Blueprint | Local depth | Windows | LP, 1 sweep | LP, 4 sweeps | LP / nested CFR (16 iterations) | LP seconds per sweep |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Leduc converged | 1 | tight | 0.740 | 0.647 | 0.76 | 0.67 |
| Leduc converged | 2 | tight | 0.581 | 0.486 | 0.59 | 0.38 |
| Leduc converged | 2 | gap | 0.685 | 0.442 | 0.92 | 0.38 |
| Leduc early | 2 | gap | 0.663 | 0.433 | 0.97 | 0.39 |
| Kuhn converged | 1 | gap | 0.257 | 0.032 | 0.32 | 0.03 |
| Kuhn converged | 2 | tight or gap | ≈ 0 | ≈ 0 | ≈ 0 | 0.02 |

The ratio column compares one LP sweep against the best single nested CFR sweep with 16 iterations at the same depth and window mode. On Kuhn at depth 2 the per-region LP sweep reaches equilibrium to numerical precision. On Leduc, four LP sweeps reach 0.43–0.65× of the blueprint (medians over both readouts). The compositional certificate is therefore not what limits quality. The finite local optimizer under a fixed iteration budget is. The LP uses dense opponent-value variables and HiGHS; it is a diagnostic, not a proposed production solver.

## Negative results and obstacles

- **No compute amplification on converged Leduc.** Nested search is safe, but on converged Leduc it does not reach a given exploitability with less work than continued training. Gains concentrate on earlier blueprints and on converged Kuhn. PR #30's result that strong replicated Leduc gains come from full-depth root optimization of early current policies still holds.
- **Gap windows trade per-step monotonicity for freedom.** The extra freedom improves quality on most blueprints. Tight windows give strict per-step monotonicity at somewhat lower quality.
- **Optimizer state is not reliably transferable across changed objectives.** Deepening with carried regrets is mixed, and no transfer rule wins everywhere.
- **Wall time is dominated by orchestration.** The prototype is Python-level per region. The work counters show that certification and message handling dominate. Local compression removed a 17× global-indexing artifact, and supporting-line search cut certification evaluations a further 3×. Compiled per-region kernels belong to the C++ track.
- **Validity regions over reach are conservative.** At current sizes they do not pay for themselves.
- **The exact reach-dependent message is the whole collapsed map.** Its size grows with the eliminated region. Structural compression (opponent subtrees touching one entry column are linear), shared subexpressions and learned bounded approximations under P6 remain open.

## Recommended next step

Three things are worth doing next, roughly in this order:

1. Move the validated contract to the C++ track: region closure, entry-sequence maps with global labels and local evaluation, tight and gap windows, versioned messages, persistent per-row optimizer tables and the convexity scout. Then measure wall-clock lift-off on the parameterized larger Leduc games, where the eliminated suffixes are large enough for composition to matter.
2. Study objective-aware regret transfer for persistent and deepened search. One option is to rescale stored regrets by the change in each row's counterfactual values instead of a global discount. This would make persistence reliable across depth changes.
3. Strengthen the local optimizer. The LP diagnostic shows substantial headroom per region at fixed windows. Candidates are exact solves for small regions, persistent local iterations with objective-aware transfer, and the coordinated directions from PR #30 applied per region.

Selective expansion beyond the minimal reduce-and-re-search rule should wait for those results.

## Reproduce

From the repository root with the PR #29 Python environment (here Python 3.13, NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.1, PyTorch 2.15.0+cpu). Unzip the PR #29 checkpoint ZIPs and copy the raw JSON files from `results/generic-neural-ladder` into an input directory `inputs`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd training
python test_generic_neural_ladder.py
python test_generic_negamix.py
python test_negamix_nested.py -v
for game in pennies rps perturbed kuhn leduc; do
  python run_nested_negamix.py --inputs ../inputs --game "$game" --output ../nested/$game
done
python run_nested_selective.py --inputs ../inputs --game leduc --output ../nested/leduc-selective.jsonl.gz
python run_nested_selective.py --inputs ../inputs --game kuhn --output ../nested/kuhn-selective.jsonl.gz
python nested_reach_probe.py --inputs ../inputs --output ../nested/reach-probe.json
python nested_approx_probe.py --inputs ../inputs --output ../nested/approx-probe.json
python run_nested_ceiling.py --inputs ../inputs --game leduc --output ../nested/leduc-ceiling.jsonl.gz
python run_nested_ceiling.py --inputs ../inputs --game kuhn --output ../nested/kuhn-ceiling.jsonl.gz
python report_nested_negamix.py --runs ../nested --output ../results/nested-composition
```

The Leduc grid can be split across processes with `--seeds 0`, `--seeds 42` and `--seeds 43`. Each process also repeats the two Nash controls.
