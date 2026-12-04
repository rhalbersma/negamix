<!-- SPDX-License-Identifier: BSL-1.0 -->
# A common learning-pipeline skeleton for ReBeL and SoG (L-series)

This is a design, not yet code. It defines generic, independently testable components that can host ReBeL (`rebel-audit.md`) and Student of Games without a monolithic self-play loop.

The machine-readable provenance schema is `provenance-schema.v1.json`.

## 1. Principles

- **Protocols.** Components are Python protocols first, in the flat `training/` style. Native C++23 is used only where concepts already exist: `GameRules`, `RangeEvaluator` and `Work` (see `negamix-mapping.md`).
- **No component owns a loop.** The orchestrator is a thin composition of protocols, so each piece can be unit-tested and swapped on its own.
- **Two kinds of zero.** Own realization reach x_i(t) = 0 is not the same as opponent counterfactual mass M_i(t) = 0.
  - x_i(t) = 0 with M_i(t) > 0 can still carry a meaningful deviation value and is **not** masked automatically.
  - M_i(t) = 0 makes the conditional value undefined: mask it and keep the unnormalized counterfactual mass at zero.
  - Each kind is tested separately.
- **Leaf contract.** The leaf contract is the native one (ne `search/evaluators.hpp:1-27`):
  - typed conditional values v_i[t] = B_i[t]/M_i[t], in seat units;
  - invariant under rescaling either range;
  - masked where M_i[t] = 0.

  Upstream's form is a normalized per-hand expected value, multiplied by the opponent's reach mass (audit §5). It is the same quantity up to units. [inferred]
- **Four independent sampling processes.** Environment sampling, solver-iteration sampling, search sampling and replay sampling are separate components with separate RNG streams.
- **Targets are never last-iterate values.** This follows upstream and the LP3 period-2 finding on #125:
  - value targets average over **played** iterates;
  - deployment and belief propagation use the played iterate at the sampled step.

  Here "played" means **the profile actually passed to the leaf evaluator at that half-step**. For predictive schedules (PDCFR+) that is the predicted policy, the one that was traversed. Only profiles that were never played are excluded, such as the post-final update.

## 2. RNG streams

Each actor spawns `np.random.SeedSequence(entropy, spawn_key=(actor,))` into five generators. Each component receives only its own stream. Every stream records `(entropy, spawn_key, draws)`.

| Stream | Draws |
|---|---|
| `env` | deals or hand draws, the explorer seat, ε-exploration, action sampling and the leaf walk |
| `iteration` | the stopping half-step t |
| `search` | SoG world and PUCT draws, and reservoir query choice |
| `replay` | minibatch indices (trainer side) |
| `model` | network initialization |

## 3. Protocols

```text
PBS (frozen dataclass): game, obs:int, ranges: f64[2,T] raw own reach; digest(norm)->str; joint_mass()->float
BeliefUpdater:   root(game)->PBS ; child(pbs, action:int, behaviour: Profile)->PBS      # b'_actor ∝ b_actor·σ(a|·)
TrajectorySampler: walk(subgame, pbs, behaviour: Profile, explore: Explore, rng_env)->(leaf_obs, path)
SubgameBuilder:  build(pbs, horizon: Horizon)->Subgame        # rows, parents, leaf public states, entry types
Schedule:        name, params; update(...)                    # 'lcfr-upstream' | cfr_optimizer.SCHEDULES | 'fp'
Solver:          reset(subgame, pbs, warm: WarmStart|None); half_step(seat)->None; t:int
                 played(t)->Profile        # the profile passed to the leaf evaluator at half-step t (immutable view)
                 average()->Profile ; value_target()->TypedValues[2]   # weighted mean over played profiles
                 work()->Work
IterationSampler: draw(T, rng_iteration)->int ; weights(T)->f64[T]   # 'uniform_closed' | 'linear_even' | 'same_as_value'
LeafEvaluator:   version:str ; evaluate(queries: list[LeafQuery])->list[TypedValues]  # LeafQuery = (obs, range0, range1, mass0, mass1)
Oracle(LeafEvaluator): exact subgame value at a leaf PBS (LP, or full-depth solve to a stated gap); version='oracle:…'
ValueModel(LeafEvaluator), PolicyModel: predict(batch) ; version
Example:         inputs, targets, provenance: Provenance (schema v1)
ReplayBuffer:    add(Example); sample(n, rng_replay)->Batch; stats()->{size, inserted, consumed, reuse}
Trainer:         fit(batch)->metrics ; publish()->NetworkVersion
Registry:        register(version, parent, sha256, trainer_step) ; get(id)
Assembler:       sampled_to_leaf(game, solver_factory, evaluator, sampler, rng_iteration)->FullProfile
                 mixture(profiles: list[FullProfile])->FullProfile   # Σ reach_k σ_k / Σ reach_k (upstream adds 1e-6 to the denominator)
ExactEvaluator:  exploitability(FullProfile)->{half_nashconv, br: [2], per_type}
Actor:           episode(registry_view, staleness_bound:int)->list[Example]
```

**ReBeL actor.**
- Composition: BeliefUpdater + SubgameBuilder (horizon in plies) + Solver + IterationSampler + LeafEvaluator.
- TrajectorySampler walks `played(t)` to a leaf.
- The next PBS is `BeliefUpdater.child` applied with `played(t)`.
- The example is `(query(root), value_target())`.

**SoG actor.**
- Replaces the Solver with a GrowingTreeSolver.
- Adds `QuerySampler(search, rng_search) -> PBS`.
- Routes each query to either an Oracle job or a **recursive** job, i.e. a solve that uses the current network as leaves.

**Upstream configuration as an instance of these protocols** (audit §4–§9):
- `Schedule = lcfr-upstream`: regret floor 1e-80, σ⁰ in the average, and the unplayed final strategy in the average.
- `IterationSampler = uniform_closed` in self-play and `linear_even` in eval.
- `value_target` = the linear mean over all played iterates, with `iterates=upstream`.
- Replay: FIFO, uniform sampling.
- Unlike upstream, Negamix pins one network version per solve (I11).

## 4. Training-example provenance (schema v1)

Required fields:
- **game:** name, adapter and rules digest.
- **public state:** observation, public path, seat and depth.
- **belief:** representation (factored or joint), the raw ranges or their digest plus the normalization rule, the joint mass and the zero-reach rule.
- **target:**
  - value kind (conditional, counterfactual or expected), perspective, normalization, units and scale;
  - semantics: one of `mean_played_iterates`, `br_vs_average`, `onpolicy_average`, `oracle_exact` or `fp_br_mean`;
  - `value_average {weights, iterates: played_only | upstream, count}`;
  - a per-traverser flag, a mask, the policy kind and the rows.
- **solver:**
  - kind and parameters, including the regret floor;
  - alternating or simultaneous;
  - number of half-steps;
  - `sampled {half_step, distribution, played_check}`, where `played_check` is the digest of the profile array passed to the evaluator;
  - `same_weights` (bool);
  - horizon (kind, depth, cut digest);
  - leaf mode (CFR-D, CFR-AVG or oracle) and leaf evaluator;
  - warm start, residual gap and `Work`.
- **networks:** the leaf value version (pinned for the whole solve), the warm-start version, the trainer step at generation, and the staleness.
- **origin:**
  - kind: one of `selfplay_root`, `subgame_leaf`, `recursive_query`, `exploration`, `heldout_fixture` or `oracle_dataset`;
  - parent id;
  - `recursion_depth`, where 0 means oracle-labelled;
  - an explored flag;
  - a belief-distribution tag.
- **generation:** step, actor, episode and ply.
- **rng:** the state of all five streams.
- **code:** revisions.
- **`example_id`:** the sha256 of the canonical JSON (the `calibration_state.canonical` convention).

## 5. Invariants (each is a unit test)

1. **I1 Stream isolation.** A recording stub shows each component draws only from its own stream.
   - Changing the `replay` seed with the trainer frozen leaves the example stream bitwise identical.
   - Changing the `iteration` seed leaves the per-solve `env` draw counts unchanged.
2. **I2 Bayes parity.** `BeliefUpdater.child`, applied along every public path, matches `posterior_factors(inputs(p))` (LD4) or `posterior` (KP3) to ≤1e-15, under the declared zero-mass rule.
3. **I3 Range invariance.** Scaling either range leaves `LeafEvaluator` outputs unchanged. Entries with M = 0 are masked.
4. **I4 Full-depth parity.** On the full game, the Solver equals `cfr_optimizer` and cc `Procedural::round` bitwise for the schedules they share.
5. **I5 Played iterate, with two named sampler modes.** `played(t)` is bitwise the array the leaf evaluator received at half-step t.
   - `upstream_inclusive` (parity): t ∈ {0,…,T}, so t = T can deploy the post-final strategy that no leaf query ever used (upstream `recursive_solving.cc:168-169`). The paper instead samples t ∈ {0,…,T−1}.
   - `played_only` (research control): the support is limited to played half-steps.
   - A test must show the two modes differ (they differ only at t = T). Odd t, where the players have unequal update counts, gets its own test.
   - Upstream self-play (uniform t) and upstream eval (linear, even t) are separate named samplers and must never be silently identified.
6. **I6 Targets are never last-iterate values.**
   - `value_target` is a weighted mean over at least 2 played profiles.
   - Perturbing only the last played profile's root values moves the target by at most w_T/Σw times the perturbation.
   - A synthetic period-2 sequence of root values ±a gives a target within a·w_T/Σw of the mean.
7. **I7 Same weights.** With `same_weights=True`:
   - Σ_t w_t v_t/Σw = `value_target`;
   - E_{t∼sampler}[root realization plan of `played(t)`] = Σ w_t x_t/Σw.

   Both are checked by exact enumeration to ≤1e-14. For upstream's `uniform_closed` and `linear_even` samplers the identities are reported, not asserted.
8. **I8 Root values: two distinct oracle checks.** The earlier statement "root values at the average equal the typed best response" is false in general, because an on-policy evaluation under the average is not a best response.
   - **I8a (on-policy).** `root_values(onpolicy_average)` equals an independent full-tree evaluation of the average profile.
   - **I8b (best response).** `root_values(br_vs_average)` equals `typed_best_response` (ne `backup.hpp:94`).
   - Each target records which of the two it is. Masses must be consistent in both checks.
9. **I9 Assembler with an exact oracle.** On KP3 it equals explicit enumeration of the sampled-iterate mixture.
10. **I10 Provenance.** Every example validates against schema v1, and the Trainer rejects any batch that mixes value semantics or perspectives.
11. **I11 Version pinning.** Each solve uses one network version, with no mid-solve swaps (which upstream allows, audit §11). Staleness is at most K.
