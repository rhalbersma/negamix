# Compositional nested strategic search

License: Boost Software License 1.0.

## Scope

This milestone extends PR #30's certified root replacement to replacements at arbitrary descendant boundaries of the search tree. It builds on the explicit-history kernel, frozen readouts and response maps from PRs #29–30. PR #26's nested resolving served as a correctness reference only. No strategic network weights changed. Game-specific logic stays in the existing adapters. Regions, messages, certificates, composition, the local optimizer and the budget controls are all generic.

The implementation lives in `training/negamix_nested.py`. The synthetic fixtures are in `training/nested_fixtures.py`, the structural tests in `training/test_negamix_nested.py`, and the experiments in `training/run_nested_negamix.py`, `run_nested_selective.py`, `nested_reach_probe.py` and `nested_approx_probe.py`.

RESULTS_SUMMARY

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

RESULTS_DETAIL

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
python report_nested_negamix.py --runs ../nested --output ../results/nested-composition
```

The Leduc grid can be split across processes with `--seeds 0`, `--seeds 42` and `--seeds 43`. Each process also repeats the two Nash controls.
