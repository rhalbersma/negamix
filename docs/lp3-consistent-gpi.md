<!-- SPDX-License-Identifier: BSL-1.0 -->
# LP3 consistent GPI: per-round composition, then a strategically consistent frontier-value target

Data and tables: [`results/lp3-consistent-gpi/`](../results/lp3-consistent-gpi/README.md). Code:
`training/pvb_rl_loop.py` (`--compose`, `--value-target br0|brall`, `--lambda-outcome`, `--eval-deployments`),
`training/pvb_rl_search.py` (`Search.best_response_backup`), `training/lp3_target_contract_sl.py` (SL only).
Tests: `training/test_lp3_consistent_gpi.py`. Builds on the LP3 solver audit (`docs/lp3-solver-audit.md`, draft
PR #157) and PR #156 (`docs/pvb-rl-reboot.md`).

## Question

Does consistent re-solving, followed by strategically consistent frontier-value learning, make autonomous LP3 GPI
converge toward the existing exploitability gates?

## Answer

**No, not at this budget (6,400 games, k = 8, seeds 0 and 42).** No arm crosses 0.1 even once, and the best
sustained level of any deployed policy (the max over its best window of 32 consecutive evaluations) is 0.38–0.53.
The gates (0.1 / 0.01 / 0.001 sustained) are not approached and nothing is certified. The two changes do different
things:

* **Composition alone (Phase 1) fixes deployment and halves compute. It does not make the network better.**
  * The deployed policy improves a lot. Under per-step composition, the policy the actor actually plays (one
    sampled iterate per step) is 1.26–1.28 exploitable, worse than random-init per-round deployment (0.57).
    Per-round deployment of the same kind of network is 0.60 (average) or 0.85 (sampled iterate) late in
    training.
  * Training under per-round composition does **not** improve the network. Late zero-ply is 0.34 / 0.33 against
    0.31 per-step, and the per-step-trained network, deployed per-round, is the best Phase-1 deployment
    (0.375 late; 0.28 at k = 32 post hoc).
  * Per-round self-play needs 1.85 searches per game instead of 4.9: 0.55× the train wall time and 0.6× the NNUE
    rows for the same games.
  * Average and sampled-iterate per-round variants are not separable: the seeds disagree on which is better.
* **Target semantics.**
  * *Zero-range clause.* Under per-round average deployment the contract's zero-range clause is never
    exercised: the average profile has no exactly-zero ranges, so `br0` reduces to the average-profile backup.
    It does not reach the beliefs where the audit found the V-head wrong, which are the iterate beliefs queried
    inside the search.
  * *Per-factor effects*, one factor at a time, late deployed means: iteravg → average-profile backup
    0.603 → 0.413; removing the terminal-return anchor 0.413 → 0.542 (worse); best-response CFVs for all types
    (`brall`) 0.542 → 0.429. All three differences are within the seed spread (per-seed sustained levels differ
    by up to 0.4), so none is established.
  * *Per-step composition.* With the Phase-2 target and per-step composition, the deployed policy stays at 1.37
    (target alone does not fix composition).
* **Root-only supervision was the pre-registered ablation, and it gave the best deployed policies.**
  * Late deployed means are 0.279 (`br0`) and 0.314 (`brall`). Best sustained levels are 0.375–0.53, the only
    arms below 0.6.
  * The final checkpoint at k = 128 is 0.10–0.13. That value is post hoc and from a single checkpoint, so it is
    not a sustained result.
  * Their P-heads never learn (zero-ply 1.1), and that is not a contradiction: with cold-start search, the
    network enters per-round LP3 deployment **only** through V at the round-1 search's frontier. Those frontier
    PBSs are exactly the round-2 subgame roots, and root-only records supervise V precisely there, with values
    from full-depth (model-based, network-free) round-2 searches.
  * Internal-node records (the pre-registered primary) spend the shared network's capacity on states that
    deployment never queries, and that dilutes the frontier fit.
  * This is a frontier-consistency effect, but it is **LP3-specific**: round 2 is solved exactly in search, so
    root-only learning here is model-based value learning, not neural bootstrapping. It does not show that the
    same recipe works when the frontier is itself bootstrapped.

**What this changes.** The audit's conclusion (case B: the binding error is the frontier value at the PBSs the
search queries) is reinforced by RL. The arms that fit V exactly where deployment reads it are the only ones whose
deployed exploitability stays low. The k effect on final models is mixed and post hoc:

* `round_br0_l0_root` improves from 0.28 to 0.12 between k = 32 and k = 128;
* `round_brall_l0_root` gets worse at k = 128 (0.47);
* per-step-trained networks improve at k = 32 (0.24–0.28);
* round-trained root+internal networks do not improve.

The next lever is therefore not more iterations or a different terminal mixture. It is to supply targets at the
beliefs the search actually queries: the frontier PBSs of every iterate, including zero-range types. The
equilibrium-oriented best-response target of the contract is the natural target there, and it was not run.

## Reporting, separated

| question | comparison | result (late deployed, mean of 2 seeds) |
|---|---|---|
| composition alone | P1 per-step sampled vs P1 per-round average / sampled | 1.278 → 0.603 / 0.849 deployed; zero-ply 0.308 → 0.338 / 0.326 |
| target semantics alone | P1 per-step vs P2 `step_br0_l0` (per-step composition) | 1.278 → 1.372 deployed; zero-ply 0.308 → 0.345; per-round deployment of the network 0.375 → 0.361 |
| both combined (primary) | P1 per-step vs P2 `round_br0_l0` (root+internal) | 1.278 → 0.542 deployed; zero-ply 0.308 → 0.454 |
| both combined, root-only | P2 `round_br0_l0_root` | 0.279 deployed (zero-ply 1.11) |
| both combined, `brall` | P2 `round_brall_l0` / `_root` | 0.429 / 0.314 |

Matched games: every arm has 6,400 games. Matched wall time and matched NNUE rows are in
`results/lp3-consistent-gpi/tables.md`. At 360 s of training, root-only per-round reaches 0.29 / 0.37 deployed,
root+internal per-round 0.50–0.76, and per-step 1.36–1.43.

## Phase 1 implementation

* `--compose round` (`pvb_rl_loop.play`) runs one search when the public round changes (the initial state and the
  first round-2 public state). Its deployed rows are played on every public state of the round. Both seats'
  range factors are multiplied by that same deployed profile, and the next round's search starts from those
  ranges.
* The deployed profile is the realization average (`--target avg --play chosen`) or the single iterate pi^T,
  with Pr(T = t) = t^5 / Σ t^5, drawn once per round search and held for the whole round (`--play sampled`).
* Each record carries `provenance.composition` (`per-step` / `per-round`), `deployed` (`average` /
  `sampled-iterate` / `last-iterate`), `sampled_T`, `search_id` and `value_target`.
* `--compose step` is the unchanged #156 path. It reproduces experiment E's log bitwise for all 50 generations of
  both seeds.
* Unchanged: the PVB architecture, the detached losses and their code, the replay buffer, Adam, the PDCFR+ C++
  retained kernel and its negative-regret bookkeeping.
* Evaluation (`--eval-deployments`) scores every arm on the same menu: zero-ply, the #156 search policy,
  per-step sampled, per-round average and per-round sampled (4 draws). Evaluation uses an rng of its own.
  `train_wall` excludes evaluation.
* The per-round deployment equals the audit's `Deployer.deploy_rounds` exactly
  (`test_round_deployment_matches_audit_deployer`). A per-round LP3 deployment runs 16 searches: 1 depth-limited
  plus 15 round-2 subgame roots. The audit README's "1 depth-limited plus 9 round-2 searches" miscounts the
  round-2 roots, while its row and wall figures are for the 16 searches actually run.

## Tests

`python -m unittest test_lp3_consistent_gpi test_pvb_rl test_lp3_solver_audit` gives 26 tests, all passing.
`test_pvb_rl` includes E0 full-depth parity and the C++ retained versus numba bitwise test; the native module was
built in this worktree.

| test | checks |
|---|---|
| `test_one_search_per_round_and_beliefs_from_deployed_profile` | one search per round reached; every played row is the round search's average row; each round root's beliefs (all types, both seats) are the product of the deployed rows along the actual actions |
| `test_sampled_iterate_held_for_the_round` | one T per round search; pi^T's rows are played on every public state of the round |
| `test_per_step_ablation_searches_every_public_step` | the #156 arm searches every public step |
| `test_provenance_tags` | composition, deployed-policy semantics, T and search id on every record |
| `test_round_deployment_matches_audit_deployer` | loop deployment equals the audited per-round and per-step deployers |
| `test_best_response_values_match_audit_and_bound_policy_values` | in-search best response equals `LocalTree.values(best=True)`; br ≥ policy value; br0 changes only zero-range types |
| `test_br_equals_policy_value_for_positive_range_at_equilibrium` | the contract's positive-range clause at a near-exact equilibrium |
| `test_lambda_outcome_override` | outcome-weight override |

## SL diagnostics of the contract (labelled SL; privileged fixture solvers)

The diagnostics use 168 fixed PBSs (round-1 states and round-2 subgame roots), with 4 equilibrium selections each:
the HiGHS LP vertex, and PDCFR+ averages (512 iterations) from a cold start and from 2 random starts.

* **Positive-range types: effectively unique.** The contract value spreads by 3.4e-4 on average, with a maximum
  of 0.016. That maximum is in round 1, where 512 iterations leave a residual.
* **Zero-range types: the best-response convention is much better defined than policy evaluation, but not
  unique.** The best-response spread is 0.040 on average (max 0.385). The policy-value spread of the same
  profiles is 0.244 (max 1.12). The two conventions differ by 0.43 on average under the LP selection.

  The residual best-response spread comes from opponent rows that matter only after the zero-range type deviates.
  Equilibrium leaves those rows weakly constrained, and finite PDCFR+ leaves them unconverged. The selection rule
  above (solver-induced) is therefore a real choice, of size about 0.04.
* **Fit.** The unchanged PVB NNUE fits the contract targets with train MAE 0.010 (positive range) and 0.009–0.012
  (zero range). On held-out beliefs it reaches 0.074–0.075 and 0.100–0.101. Zero-range targets are learnable, and
  generalization to new beliefs from 147 fixtures is moderate.

## Limitations

* Two seeds and 6,400 games per arm; late-window means differ between seeds by up to 0.4. Single-factor effects
  in Phase 2 are not distinguishable from seed noise.
* The Phase-2 base (per-round average) was fixed before Phase 1 had separated the two variants.
* The root-only advantage depends on LP3's structure: there is one depth-limited round, and its frontier is
  solved exactly in the next round's search.
* The k = 32 and k = 128 numbers come from a post-hoc evaluation of the final checkpoints only.

## Not run

See `results/lp3-consistent-gpi/README.md`, "Not run". The main items are:

* records at iterate beliefs, which would make the zero-range clause active in per-round RL;
* the per-round sampled-iterate base with the Phase-2 targets;
* training k ≠ 8;
* more seeds and games;
* a V-head reference audit of the new models;
* gadget re-solving;
* larger games.


## V-head target contract

### Objects

* A **public belief state** (PBS) is β = (o, r_0, r_1): a public state o and the range factors r_s(k) ≥ 0 of
  each seat s over its private types k (own reach of the deployed profile). The joint type distribution is
  proportional to c_o(k_0, k_1) r_0(k_0) r_1(k_1), with c_o the chance compatibility.
* G(β) is the remaining game below o, started from β. Σ*(β) is its set of Nash equilibria (two-player
  zero-sum, so a non-empty convex polytope of interchangeable equilibria).
* For a profile σ of G(β), the **conditional counterfactual value** of seat s, type k is

  v_s^σ(β, k) = Σ_{h ∈ o, type_s(h)=k} c(h) r_{1−s}(type_{1−s}(h)) u_s^σ(h) / m_s(β, k),
  m_s(β, k) = Σ_{h ∈ o, type_s(h)=k} c(h) r_{1−s}(type_{1−s}(h)).

  It is defined whenever the opponent mass m_s(β, k) > 0 (the loop's `vmask`) and does **not** depend on r_s(k).
  Units: 1/scale (`Benchmark.scale`), as everywhere in the PVB code.

### The target

The PVB V-head target at β is the **equilibrium continuation conditional value vector**

  V*_s(β, k) = max over σ'_s of v_s^{(σ'_s, σ*_{1−s})}(β, k),  for σ* ∈ Σ*(β) the selected equilibrium,

i.e. each own type's best-response CFV against the opponent's equilibrium strategy in the remaining game.

* **Positive-range types (r_s(k) > 0).** In any equilibrium every positive-mass type already best-responds, so
  V*_s(β, k) = v_s^{σ*}(β, k): the target is the equilibrium CFV. The scalar Σ_k r_s(k) m_s(β, k) V*_s(β, k) is
  unique over Σ*(β). The per-type vector is **not** unique in general (opponent equilibrium strategies may trade
  value between own types at a constant total). The audit measured a spread of 0.000 on LP3 frontier PBSs, and the
  SL diagnostics below re-measure it on fixed fixtures rather than assume it.
* **Zero-range types (r_s(k) = 0, m_s(β, k) > 0).** Equilibrium leaves the type's own rows unconstrained, so
  v^{σ*}(k) is not determined by Σ*(β). **Convention:** the target is the best-response CFV against the opponent's
  equilibrium strategy (the same formula). Justification:
  1. It does not depend on the arbitrary own rows of an unreached type, only on the opponent's equilibrium play.
  2. It is the limit of the positive-range clause: as r_s(k) → 0+, a positive-mass type best-responds, so its
     equilibrium CFV is this best-response value (along a continuous equilibrium selection).
  3. It is the value the re-solve's regrets need: the regret of an action that leads to a type-k-unreachable
     state compares against what a deviator would earn there, which is a best-response value (the quantity
     DeepStack/ReBeL-style gadgets use for the opponent's CFVs), not the value of whatever rows the type happens
     to carry.
* **Equilibrium selection.** Where Σ*(β) induces several vectors, the contract selects the one induced by the
  search's own solver: the PDCFR+ realization-weighted average (t^5), from the cold uniform start used in the RL
  arms. This is an algorithmic selection, chosen because it is the only one an autonomous learner can reproduce;
  the SL diagnostics measure how much it differs from other selections (the LP vertex of HiGHS, PDCFR+ from random
  starts). A different selection (for example the equilibrium that minimizes zero-range best-response values, a
  maximally punishing refinement computable by LP) would be equally well defined; it is not used because it needs
  a privileged solver.

### What the target is not

* **Not policy evaluation V^π.** V^π_s(β, k) = v_s^π(β, k) of the current policy (P-head, or the deployed
  re-solving policy). It equals V* only where π is an equilibrium of G(β) on positive-range types; for zero-range
  types it evaluates π's arbitrary rows. The audit found the #156 V-head tracks V^π there (bias ≈ 0 vs V^P-head,
  −0.15 vs V*).
* **Not realised re-solving returns.** #156's outcome anchor (weight 0.25, about 20% of value targets) regresses
  u_s(own type) on the realised terminal payoff under re-solved play: an unbiased sample of V^{π_deployed} for the
  dealt types only, never of the best-response value of an unplayed type.
* **Not ReBeL's iteration-averaged values (`iteravg`) as such.** Σ_t w_t v^{π^t} averages the values of the
  iterates; for positive-range types it tends to the equilibrium CFV as the average converges, but for zero-range
  types it averages the iterates' arbitrary rows, again a policy-evaluation quantity.

### Autonomous approximation used in RL-N (`--value-target br0`, `--lambda-outcome 0`)

Inside each round search (NNUE frontier values V_θ, k PDCFR+ iterations, cold start), with σ̄ the realization
average after k iterations:

* every interior public state o' of the search (root and internal records) gets
  * v_s^{σ̄}(o', k) for own types with positive range under σ̄ (one consistent backup, frontier re-evaluated at
    σ̄'s beliefs),
  * the best-response CFV against σ̄_{1−s} for own types with zero range (`Search.best_response_backup`: an exact
    infoset best response built from the deepest public level up, frontier values held at σ̄'s beliefs, which a
    measure-zero deviation does not move);
* no terminal-return mixing (λ_outcome = 0); the outcome anchor is kept only in ablation arms;
* `brall` (best-response CFV for every type) is the alternative for positive-range types; at an exact local
  equilibrium the two coincide (`test_br_equals_policy_value_for_positive_range_at_equilibrium`).

Nothing in this target reads an LP solution, an exact best response of the full game, or an oracle continuation:
the best response is computed inside the depth-limited search, against the search's own profile, with the
network's own frontier values. Its two approximation errors are the search's local non-convergence after k
iterations and the frontier error of V_θ.
