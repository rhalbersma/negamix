# Pinned root-policy security: certified anytime decisions with convergent fallback

License: Boost Software License 1.0.

## Scope

This milestone develops Sections 6 and 7 of the Negamix research draft (`paper/negamix.tex` on `docs/research-handoff`): *spatial and strategic error, root relevance* and *pin the root policy, not the entire equilibrium*. It builds on the compositional search of PR #37 (`docs/nested-composition.md`). It keeps that work's safety machinery, PR #29's frozen neural readouts and exact deterministic enumeration. No sampling is used.

The finite-budget objective is the security loss of the deployed root policy,

    Δ(p) = v* − v(p),

where v(p) optimizes all later decisions subject only to the pinned root policy p. The asymptotic objective is equilibrium: as the budget grows, Δ of the deployed root policy should go to zero, with full expansion and sufficient strategic learning as a sound fallback.

Code: `training/pinned_root.py` (pinned games, LP oracle, bounds, decomposition), `training/root_decision.py` (certified anytime decisions and streams), `training/root_search.py` (restricted best responses, and certified nested search with threshold requests), and `negamix_nested.py` (request propagation and cutoffs). Experiments are in `run_root_scaling.py` and `root_relevance_probe.py`, with reports from `report_root_scaling.py`. Tests are in `test_pinned_root.py`.

RESULTS_SUMMARY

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

RESULTS_DETAIL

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
python report_root_scaling.py --runs ../root --output ../results/pinned-root
```

The Leduc runs can be split with `--seeds 0`, `--seeds 42` and `--seeds 43`.
