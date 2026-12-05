<!-- SPDX-License-Identifier: BSL-1.0 -->
# LP3 consistent GPI: per-round composition, then a strategically consistent frontier-value target

Data and tables: [`results/lp3-consistent-gpi/`](../results/lp3-consistent-gpi/README.md). Code:
`training/pvb_rl_loop.py` (`--compose`, `--value-target br0|brall`, `--lambda-outcome`, `--eval-deployments`),
`training/pvb_rl_search.py` (`Search.best_response_backup`), `training/lp3_target_contract_sl.py` (SL only).
Tests: `training/test_lp3_consistent_gpi.py`. Builds on the LP3 solver audit (`docs/lp3-solver-audit.md`, draft
PR #157) and PR #156 (`docs/pvb-rl-reboot.md`).

<!-- RESULTS-PLACEHOLDER -->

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
