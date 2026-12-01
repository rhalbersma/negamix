# Pinned root-policy security: certified anytime decisions with convergent fallback

License: Boost Software License 1.0.

## Scope

This milestone develops Sections 6 and 7 of the Negamix research draft (`paper/negamix.tex` on `docs/research-handoff`): *spatial and strategic error, root relevance* and *pin the root policy, not the entire equilibrium*. It builds on the compositional search of PR #37 (`docs/nested-composition.md`). It keeps that work's safety machinery, PR #29's frozen neural readouts and exact deterministic enumeration. No sampling is used.

The finite-budget objective is the security loss of the deployed root policy,

    Δ(p) = v* − v(p),

where v(p) optimizes all later decisions subject only to the pinned root policy p. The asymptotic objective is equilibrium: as the budget grows, Δ of the deployed root policy should go to zero, with full expansion and sufficient strategic learning as a sound fallback.

Code: `training/pinned_root.py` (pinned games, LP oracle, bounds, decomposition), `training/root_decision.py` (certified anytime decisions and streams), `training/root_search.py` (restricted best responses, and certified nested search with threshold requests), and `negamix_nested.py` (request propagation and cutoffs). Experiments are in `run_root_scaling.py`, `run_root_decide.py` and `root_relevance_probe.py`, with reports from `report_root_scaling.py`. Raw results, `summary.json` and figures are in `results/pinned-root/`. Tests are in `test_pinned_root.py`.

## Outcome

| Question | Result |
| --- | --- |
| Root-policy certification | Four witness bounds give accept / reject / unresolved verdicts (R2). The acceptance gap splits exactly into intrinsic loss, strategic error, spatial truncation error and opponent-witness error (R3). A poor descendant never lowers the bound on a root policy. No wrong verdict occurred in 220 test decisions or 1,536 benchmark decisions |
| Recursive threshold tests | Targets propagate as requests (max nodes pass them, sums split deficits). Meeting every request certifies the threshold (R6), and satisfied regions are cut off. Sound and nearly free, but in Leduc the cutoffs saved about 0.5% of work: about 80% of histories lie on the opponent's best-response path, so they cannot be skipped |
| Root relevance | Accumulated max margins with split slack are a sound allowance for unresolved descendant errors (0 of 144 violations). Independent per-region margins moved the root value in **144 of 144** cases. About 70% of Leduc regions (about 80% of histories) are root-relevant |
| Spatial vs strategic effort | Exact E_s/E_c split and a balanced controller (heuristic). Permanent depth reduction creates error floors; deepening to full depth converges. Optimizer state transfers by information-set key across candidates and depths |
| Test-time scaling | Uniform CFR refinement makes the deployed root policy **worse** at moderate budgets: 100% of Leduc blueprints at 10⁵ work, and 67% of converged ones still at 10⁷. Certified replacement never deploys a worse root policy (0% at every budget, game and stage). It is strictly better than uniform at matched work in 54–100% of matrix-game and 56–71% of Kuhn comparisons, but lags in certifying genuine improvements in Leduc |
| Asymptotic soundness | Certified bounds are monotone by construction. Actual Δ is monotone under certified replacement (R4). Convergence holds when the full-depth CFR stream and the incumbent stream keep nonvanishing shares (R5). O(T) evictions and permanent reductions demonstrably break convergence |

## 1. Definitions

Fix the resolving seat *h* (seat 0 here) and its opponent *o*. Write `A` for the opponent's chance-weighted payoff matrix over sequences, and `F(x) = max_y yᵀAx` for the opponent's best response to *h*'s realization plan *x*. Working in the opponent's payoff ("loss") convention, define

    φ* = min_x F(x) = −v*,   φ(p) = min_{x ∈ X(p)} F(x) = −v(p),   Δ(p) = φ(p) − φ*.

The root rows are *h*'s shallowest information sets with no own predecessor (`root_rows`). These are the decision the engine must commit to now, one row per private type.

## 2. Guarantees

Everything in this section is proved, under finite games with perfect recall and exact arithmetic. Floating-point checks use explicit tolerances.

**R1 (pinned-game reduction).** Replace each pinned row's histories by chance nodes with probabilities `p(·|I)`, and drop zero-probability actions with their subtrees. The result is a game `G_p` with `φ(p) = value of G_p`. Strategies of all other information sets transfer by key.

*Proof.* On pinned rows, `x(I,a) = p(a|I)·x(parent(I))` is exactly the realization-weight contribution of a chance node with those probabilities. Every terminal's reach product is unchanged. Other information sets keep their members, because perfect recall puts every *h*-information set below an *h*-action. Dropped histories have zero *h*-reach under p and contribute nothing. ∎

`test_pinned_game_equals_pinned_constraints` checks that this agrees with the independent LP formulation, which adds the linear pin equalities to the sequence form, to ≤ 10⁻¹⁰ on all five ladder games and six random hidden-action games.

**R2 (four-witness bounds).** Each bound comes from one witness:

- **u_p** = F_{G_p}(x_p) for any *h*-witness x_p of `G_p`. Upper bound on φ(p).
- **ℓ\*** = −BR_h(y) for any opponent witness y of G. Lower bound on φ\*.
- **ℓ_p** = −BR_{h, G_p}(y_p) for any opponent witness y_p of `G_p`. Lower bound on φ(p).
- **u\*** = F(x) for any *h*-witness x of G. Upper bound on φ\*; also u\* ≤ u_p.

Together they give

    max(0, ℓ_p − u*)  ≤  Δ(p)  ≤  u_p − ℓ*,

which is the paper's (17) with L = −u\*, U = −ℓ\*, L_p = −u_p and U_p = −ℓ_p. Both bounds are exact when all four witnesses are optimal, by minimax in G and in `G_p`.

The lower bound evaluates *h*'s best response in `G_p`, where *h* is free below the root. **A poor descendant policy therefore never lowers the bound on a root policy.** Rejection needs an opponent witness that punishes every completion of p. `test_bounds_sandwich_and_are_tight_at_optimal_witnesses` and `test_decisions_are_never_wrong` check these claims, the latter with no wrong verdict over 220 decisions.

**R3 (exact error decomposition).** For one witness pair and a frontier F (a balanced depth), let φ_F(p) be φ(p) with *h*'s rows below F pinned to the witness. Then

    u_p − ℓ*  =  Δ(p)  +  (u_p − φ_F(p))  +  (φ_F(p) − φ(p))  +  (φ* − ℓ*),

where the four terms are, in order: the intrinsic root-policy loss, the strategic optimization error, the spatial truncation error, and the opponent witness error. All are nonnegative, because the feasible sets are nested: `X_F(p) ⊆ X(p) ⊆ X`, and the witness lies in `X_F(p)`. `test_error_decomposition_is_exact` checks this. For the dynamics, Theorem 6.2's fixed-profile split NashConv = E_s + E_c is computed exactly by `restricted_best_responses`, checked by `test_restricted_split_matches_nashconv`.

**R4 (certified root replacement).** Replace the incumbent p by a candidate p′ only if `u_{p′} < ℓ_p`. Then φ(p′) ≤ u_{p′} < ℓ_p ≤ φ(p), so Δ(p′) < Δ(p). **The actual security loss of the deployed root policy never increases**, not just its bound. The unknown φ\* does not enter the test. Absolute decisions against a tolerance ε use R2: accept if `u_p − ℓ* ≤ ε`, reject if `ℓ_p − u* > ε`, and otherwise leave the question unresolved. `test_certified_replacement_never_increases_actual_loss` checks monotonicity of the oracle Δ for all three certified controllers.

**R5 (asymptotic convergence).** Let stream A be persistent alternating CFR+ or DCFR on the full game G, with average profile `(x̄_t, ȳ_t)` and NashConv `NC_t → 0`.

1. *Follow.* Deploying `p_t = x̄_t[root]` gives the certified bound `Δ(p_t) ≤ F(x̄_t) + BR_h(ȳ_t) = NC_t → 0`, because x̄_t is itself a witness in `X(p_t)`.
2. *Certified replacement.* Suppose stream A and a stream P (persistent CFR on `G_{p_inc}`) each receive an infinite amount of work. Then Δ of the deployed root policy converges to zero, monotonically by R4.

*Proof of 2.* Fix δ > 0 and choose t₀ with NC_t < δ/2 for t ≥ t₀. If a replacement happens at some t ≥ t₀, then `Δ(p_new) ≤ u_{p′} − φ* ≤ F(x̄_t) − φ* ≤ NC_t < δ`, and R4 keeps it below δ afterwards. Otherwise the incumbent stays fixed after t₀. Then stream P converges on that fixed game, so `ℓ_inc → φ(p_inc)`, while `u_{p′} = F(x̄_t) → φ*`. If `Δ(p_inc) ≥ δ`, eventually `u_{p′} < ℓ_inc` and a replacement fires, a contradiction. Hence `Δ(p_inc) < δ`. ∎

The same argument holds with a challenger stream (CFR on a frozen candidate's pinned game, refreshed whenever A's work doubles) in place of, or alongside, x̄ as the candidate witness.

**R6 (threshold requests decompose the decision).** Requests are a decomposition of the threshold. Propagate a target τ for a seat's opponent best response top-down: an opponent information set passes its target to every action (max node), and a summed sequence splits its deficit among its holders. If every child region meets its request, the root value is at most τ. The proof is the window algebra of PR #37's P3 with targets in place of windows. A region whose current values already meet its request can therefore be skipped without affecting the decision (a **threshold cutoff**). Requests only steer effort; safety is still carried by the windows.

**R7 (root relevance and interacting errors).** In the opponent's max–sum backup, a region whose entries are off the opponent's best-response path cannot lower u_p immediately. Its accumulated max-backup margins, with summed slack split, are exactly the gap windows of PR #37. Any unresolved error within them leaves u_p unchanged (PR #37, P1 and P3). Independent per-region margins are not sound: two regions under a shared sequence can each be within their margin and still jointly move the root (the paper's two increments of 0.6 against a margin of 1).

## 3. Conditions for asymptotic compatibility

| Mechanism | Compatible with convergence when | Fails when (measured below) |
| --- | --- | --- |
| Certified replacement, requests, cutoffs | always, if a convergent stream keeps a nonvanishing share (R5) | — |
| Optimizer persistence | standard CFR+/DCFR theory | — |
| Eviction / memory resets | o(T) resets (paper §3.4); here at doubling intervals | a reset every chunk (O(T) resets) |
| Spatial reductions | depth eventually reaches full and stays (deepening) | permanent depth reduction (error floor) |
| Pruning / skipped updates | skipped rows have deviation caps ≤ K/√t or zero opponent reach (paper §3.4); or the fallback stream is untouched | permanent skipping of relevant rows |
| Threshold cutoffs inside a stream | the tolerance schedule ε_k → 0, or the fallback stream is untouched | a fixed ε used as the only effort control |

The design principle is to apply root-directed controls only to witness and certification streams, never to the stream that carries convergence. Every heuristic can then reorder the work toward the decision without weakening R5.

## 4. Heuristics, labelled as such

- **Allocation between streams** (`directed`): each chunk goes to the stream whose decision-relevant bound (u_{p′} for A, ℓ_inc for P) moved most per unit work recently, with a 25% floor share for each stream.
- **Spatial versus strategic** (`balanced`, nested search): deepen when the exact E_s exceeds E_c at the current frontier, otherwise double local iterations. E_s and E_c are exact for the current profile, but their use as a predictor of future improvement is a heuristic.
- **Request deficit split**: deficits are split equally among holders. Any split is sound for the decomposition in R6; the equal choice is arbitrary.

## 5. Results

All experiments use PR #29's frozen readouts: 30 neural runs over five games, at the early, intermediate, late and final stages, both readouts. That is 48 blueprints per game. Actual Δ always comes from the exact LP oracle, which is not charged. Work counts history and coefficient visits: one CFR iteration costs two full-tree traversals, one best-response pass two, and one pinning one.

### Validation fixtures (`test_pinned_root.py`)

- **Root optimal despite exploitable descendants.** On Kuhn and Leduc, take the LP-optimal root rows with random continuation rows. The complete policy is highly exploitable (> 0.05 per hand) while Δ = 0 to 10⁻⁹. With the poor continuation as the only witness the verdict is unresolved. A better continuation witness for the *same* root accepts at ε = 10⁻⁶.
- **Global exploitability improves without improving the root.** A pinned stream on Leduc lowers the complete policy's NashConv by more than 0.1 per hand while Δ is unchanged to 10⁻¹².
- **Root security improves without complete-policy improvement.** Instances found on Kuhn and random games: switching a pure, unreached-branch root to the optimal root lowers Δ while the complete policy (with the continuation tuned for the old root) becomes more exploitable.
- **Cheap threshold test.** A root choice between a safe terminal and a risky 400-history subtree (every outcome −6) is rejected from untrained witnesses at ε = 1, with no descendant work.

### Deciding the blueprint's own root policy

Work until a certified verdict, capped at 10⁷ (Leduc) and 3 × 10⁶ (Kuhn). Every verdict was correct.

| ε | Kuhn: no search | Kuhn: uniform CFR | Kuhn: + pinned stream | Leduc: no search | Leduc: uniform CFR | Leduc: + pinned stream |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10⁻² | 36/48 | 48/48 | 48/48 | 38/48 | 48/48 | 48/48 |
| 10⁻³ | 24/48 | 27/48 | **48/48** (18 rejections) | 18/48 | 38/48 | **47/48** |
| 10⁻⁴ | 21/48 | 24/48 | **48/48** (24 rejections) | 18/48 | 21/48 | 23/48 (3 rejections) |
| 10⁻⁵ | 12/48 | 18/48 | **42/48** (24 rejections) | 12/48 | 12/48 | 18/48 (6 rejections) |

Rejection needs an opponent witness that punishes every completion of p. Uniform CFR's opponent average is not optimized against p and produced only 3 rejections in total; the pinned stream produced 66 across both games. Many coarse verdicts need no search at all, which is the cheap threshold test working. Kuhn's median work to a verdict with the pinned stream was 2.6 × 10³ to 1.9 × 10⁴.

### Test-time scaling

**One-shot search** (PR #30 style, frozen blueprint continuation values) across depth × iterations, Leduc, median Δ:

| Blueprint group | Depth | 4 iterations | 64 | 1,024 | Worse than blueprint at 1,024 |
| --- | --- | ---: | ---: | ---: | ---: |
| earlier (blueprint 1.1 × 10⁻⁵) | 1 | 1.1 × 10⁻⁴ | 8.1 × 10⁻³ | 4.4 × 10⁻² | 100% |
| | 2 | 1.7 × 10⁻⁵ | 1.1 × 10⁻⁴ | 1.2 × 10⁻⁵ | 67% |
| | 4 | 1.6 × 10⁻³ | 7.0 × 10⁻⁴ | 1.1 × 10⁻⁴ | 100% |
| | full | 2.3 × 10⁻³ | 2.0 × 10⁻⁴ | 7.9 × 10⁻⁷ | 36% |
| converged (blueprint 6.5 × 10⁻⁸) | 2 | 1.0 × 10⁻⁶ | 5.5 × 10⁻⁵ | 2.7 × 10⁻⁶ | 67% |
| | full | 6.4 × 10⁻⁴ | 3.3 × 10⁻⁴ | 1.1 × 10⁻⁶ | 67% |

Spatial truncation dominates at fixed depth. Depth 1 diverges (the root policy is optimized against a frozen continuation), and depths 2 and 4 plateau above the blueprint. Only full depth converges, and it first degrades the root policy for about 64 iterations ([plot](../results/pinned-root/oneshot-grid.png)).

**Anytime methods**, Leduc, median actual Δ of the deployed root policy and the fraction of blueprints worse than their own blueprint:

| Method | 10⁵ work | 10⁶ | 10⁷ |
| --- | --- | --- | --- |
| uniform follow (earlier) | 3.2 × 10⁻³, 100% worse | 2.7 × 10⁻⁵, 69% | **3.7 × 10⁻⁷**, 25% |
| certified (earlier) | 1.1 × 10⁻⁵, 0% | 1.1 × 10⁻⁵, 0% | 2.0 × 10⁻⁶, 0% |
| directed (earlier) | 1.1 × 10⁻⁵, 0% | 1.1 × 10⁻⁵, 0% | 1.7 × 10⁻⁶, 0% |
| uniform follow (converged) | 3.0 × 10⁻³, 100% worse | 2.8 × 10⁻⁵, 92% | 3.3 × 10⁻⁷, 67% |
| certified (converged) | 6.5 × 10⁻⁸, 0% | 6.5 × 10⁻⁸, 0% | 6.5 × 10⁻⁸, 0% |

Paired against uniform follow at the same budget, the certified controllers were no worse in 100% of Leduc blueprints up to 10⁵ work, 75% at 10⁶ and 35% at 10⁷. They were strictly better in 54–100% of matrix-game blueprints at every budget, and in 56–71% of Kuhn blueprints at 10⁴–10⁶. Uniform follow ends at 2.2 × 10⁻⁴ on Matching Pennies at 10⁵ work, with half its deployed root policies still worse than the blueprint, while the certified controllers reach 1.3–5.7 × 10⁻⁶. [Anytime curves](../results/pinned-root/root-scaling.png).

**Convergence compatibility** (uniform follow with stress variants, Leduc, earlier blueprints, median Δ at 10⁷ / fraction worse):

| Stream variant | Result |
| --- | --- |
| persistent | 3.7 × 10⁻⁷, 25% |
| eviction every chunk (O(T) resets) | 7.5 × 10⁻³, 100%: stalls above the blueprint |
| eviction at doubling intervals (o(T) resets) | 2.4 × 10⁻⁵, 67%: converging, slower |
| permanent depth 2 | 1.0 × 10⁻⁵, 61%: floor |
| deepening to full depth | 1.1 × 10⁻⁶, 36%: converges, with a mid-budget dip |

The same ordering holds on Kuhn and the matrix games. Eviction every chunk left 81–100% of blueprints worse at every budget.

**Certification lag.** Certifying p′ ≻ p by a margin m needs pinned-game witnesses within m of optimal. In Leduc the root decision depends on about 80% of the tree, so certification costs roughly as much as solving to accuracy m. Uniform follow reached a 280× better root policy than the early blueprint by 3 × 10⁶ work, but the challenger stream certified only one such replacement within 10⁷. Choosing among candidates by the smallest *absolute* certified upper bound is not a substitute for R4: certified nested search that did so deployed a worse root policy on 10 of 48 Leduc blueprints.

### Root relevance and threshold requests

On the pinned games of all 48 Kuhn and Leduc blueprints (`root_relevance_probe.py`), 79% of Kuhn and 68–72% of Leduc child regions lie on the opponent's best-response path, covering 79–82% of histories. Split gap windows never moved u_p (0 of 144). Assigning each region its full individual margin always did (144 of 144). In certified nested search, threshold requests produced 405 (Kuhn) and 4,944 (Leduc) cutoffs. Bounds, deployed policies and wall time were identical to search without requests, and in a matched Leduc run the cutoffs saved 0.5% of work. At ε = 0, every on-path region has a deficit, and off-path regions are rarely improvable.

## 6. Interpretation

- **Monotone certified bounds** are guaranteed by construction, and so is monotone actual Δ under the relative replacement test R4. The experiments found no exception: 0% of blueprints ever got worse under any certified controller.
- **Empirical improvement of actual root loss** is fastest with uncertified uniform refinement in Leduc at large budgets. At small and moderate budgets that same refinement routinely deploys a much worse root policy than the blueprint, by up to four orders of magnitude.
- **Theoretical convergence** is carried by the full-depth stream (R5). Every root-directed mechanism here acts only on witness and certification streams, so none of them weakens it.

The practical recommendation is to run a certified controller by default and accept the adoption lag. Uniform test-time search should be deployed only behind the replacement test.

The results also locate where root-directed selectivity could pay off: in games where a large fraction of the tree is off the root's best-response path. Kuhn and Leduc are not such games. The parameterized larger games of the C++ and scaling track are the next test.

## 7. Open problems

- **Cheaper replacement certificates.** The relative test needs two pinned-game witnesses within the decision margin. Concavity of v(p) suggests certifying along segments using supergradients from pinned opponent witnesses, but this was not tried.
- **Typewise and tail-risk certificates.** Δ is weighted over private types and can hide a large loss at a rare type, as the paper notes.
- **Requests with ε_k → 0 schedules.** The tolerance schedule, and how deficits are split among holders, are untuned.
- **Realized continuation quality.** Δ assumes optimal later play. A complete engine must pair the root certificate with PR #37's continuation contracts at every later move.

## Reproduce

Stage the PR #29 checkpoint ZIPs and raw JSON in an input directory `inputs`, as for PR #37.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd training
python test_pinned_root.py -v
python test_negamix_nested.py
for game in pennies rps perturbed kuhn leduc; do
  python run_root_scaling.py --inputs ../inputs --game "$game" --output ../root/$game
done
python root_relevance_probe.py --inputs ../inputs --output ../root/relevance.json
python run_root_decide.py --inputs ../inputs --game kuhn --output ../root/kuhn-decide.jsonl.gz
python run_root_decide.py --inputs ../inputs --game leduc --output ../root/leduc-decide.jsonl.gz
python report_root_scaling.py --runs ../root --output ../results/pinned-root
```

The Leduc runs can be split with `--seeds 0`, `--seeds 42` and `--seeds 43`.
