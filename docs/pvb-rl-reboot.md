<!-- SPDX-License-Identifier: BSL-1.0 -->
# PVB RL reboot: architecture and experimental contract

**Branch:** `claude/pvb-rl-reboot`, based on #145 (`c162ce8`, A–E 50/50 certified) plus a merge of
`claude/s10d-retention` (`35f413b`).
**Principle:** the NNUE approximates; the traversal evaluates; PDCFR+ performs the strategic optimization; self-play
generates the experience.
**Experimental variable:** the learning loop. The solver is not a variable.

Results live in `results/rl-reboot/`, and the experiment log is §9.

## 1. Reuse inventory

| Component | Source | Use here |
|---|---|---|
| PDCFR+ seat update (predictive recurrence, discount d_t = t^2.3/(t^2.3+1), t^5 average fade, clipped regret) | `training/cfr_optimizer.py` (`SCHEDULES['pdcfr+']`, kind 3), certified in #145 A–E | numba **control** kernel, unchanged |
| Brown/Noam negative-regret retention (signed R~, play from [R~]+, nu = 1) | `claude/s10d-retention` (`35f413b`, **merged**): `cpp/include/negamix/retained_optimizer.hpp`, `negamix_cpp.retained.apply_seat` | **primary** kernel of every search |
| Exact game tables: public states, chance compatibility C, legality, depth, public features | `training/belief_bootstrap_game.py` `Benchmark` (as used by the A–E pipeline) | the only game encoding (`PublicGame` is a thin view) |
| Compiled history tree, exact BR, exploitability | `generic_neural_tree.py`, `four_quadrant_cfr.exploit` | evaluation only (privileged observer) |
| Three-headed PVB NNUE (256 accumulator, 64 width, joint input, belief/value/policy heads, masked softmax) | `training/negamix_nnue.py` `NegamixNNUE` | RL-N model, unchanged dimensions, `initialize(30000+seed)` |
| Losses | `negamix_nnue.distribution_kl`, `weighted_mean` | KL policy and belief; Huber value |
| C++ native depth-limited search, frozen NNUE (S6), search-conditioned NNUE (S7) | `claude/native-search-s1…s8` (#83/#89/#90/#92/#107) | **not merged**. Its boundary contract is built around the exact acceptance and correction of a stored continuation (oracle checks). This loop needs a pure frozen-evaluator boundary. S7's negative result (imitating selected ε-equilibria does not give exact acceptance) and S7e (warm starts are the one positive lever) informed §5. A native port of `pvb_rl_search` is the next scaling step. |
| Depth-limited CFR reference, L-series kernel | `claude/l-series-3d` (#143), `claude/l-series` | not merged; `pvb_rl_search` is an independent small reference tested against full-tree PDCFR+ |
| C++ procedural backend | `claude/cpp-procedural` (already in base) | builds the `negamix_cpp` module used for the retained kernel |
| Autonomous (0,0) diagnostics, NeuRD, MMD | `claude/autonomous-kp3`, `kp3-variance-reduction`, `kp3-first-principles`, `neurd-operators` (#151–155) | diagnostics only; (0,0) is ablation A's reference. No MMD, magnet or NeuRD here. |

Not reused: no LP policy, no exact full-game CFV, no external CFR trajectory and no A–E checkpoint enters any RL run.

## 2. Architecture

New modules:
* `training/pvb_rl_search.py`: `PublicGame` and `Search`;
* `training/pvb_rl_loop.py`: models, self-play, fitting, evaluation and the CLI;
* `training/test_pvb_rl.py`: the §7 tests.

**A. Evaluation (one search).** The search starts from root public state S with exact range factors r[2,T]. These are
the products of the search strategies actually played along the trajectory, which both seats know.
1. Every history of S is expanded depth-first.
2. A decision history whose public depth is ≥ depth(S) + d is a **frontier** history. Terminals are evaluated exactly.
   Chance is exact and does not count as depth.
3. The reach of each history is (r0(type0)·π0, r1(type1)·π1) × absolute chance mass.
4. Frontier public belief states take their range factors from the exact reaches of the current search strategy.
   The frozen evaluator returns conditional continuation values u_s(k) for each seat and type; the backup uses
   u_s(own type) as the value of the history for seat s.
5. Counterfactual action values are q(I,a) = Σ chance · opponent reach · v(child), the convention of
   `generic_neural_tree.evaluate`.

Here d = 1 is one-ply expected TD with a CFR backup. It is the same code path as every other d, not a separate
architecture.

**B. Improvement.** There are k iterations of alternating seat updates (seat 0, then seat 1), each with a fresh
forward reach pass, a fresh frontier evaluation and q.
* The update is `negamix_cpp.retained.apply_seat(..., 'pdcfr+', t, t, nu=1)`.
* With `check=True` the numba clipped control runs beside it. Every iteration asserts bitwise equality of play,
  average and innovation, and that [R~]+ equals the clipped regret.
* Beliefs and frontier values are recomputed whenever the strategy changes.

**Strategic state** lives only inside one search and is never stored in the network.

| Item | Value |
|---|---|
| Regret init | R~ = 0 |
| Negative-regret init | 0 |
| Average | 0 |
| Innovation | 0 |
| Clock | t = 1…k, restarting at each search |
| Warm start (`--warm`, default) | p_1 = the evaluator's policy head at the interior public states, with ranges propagated level by level from the prior itself |

A regret seed would be meaningless: PDCFR+'s first discount is d_0 = 0, so it would be erased. The warm start is
therefore exactly "first iterate = NNUE prior".

The played strategy is p_{k+1}. The prediction is applied after the first update, so the prior is **not** the played
strategy unless k = 0. This is tested: `test_zero_iterations_reproduce_prior`. Repeated warm starts carry no
persistent-CFR guarantee.

**Cold start** (`--cold`) uses p_1 = uniform.

**Policy-warm regret seed** (`--regret-scale c --clock0 t0`, added after E1; this is the "R = cπ" warm start of §10):
* The seed is R~ = c·m_I·prior, where m_I is the infoset's counterfactual mass under the prior. With t0 ≥ 1 the
  clock runs from t0+1, so the seed survives the discount d_{t0} > 0.
* `--regret-growth linear` uses c_g = c·g, where g is the generation of the frozen model. The seed then grows like an
  accumulated regret, and the per-generation strategic step shrinks like 1/g.
* This is warm-start semantics: the recurrence, the discount schedule and the averaging are unchanged.
* It inherits no persistent-CFR guarantee.
* The pilot recipe from E3 onward is c = 16, t0 = 1, linear growth, k = 8.

**Persistent-state reference** (`--persistent`, diagnostic only): a tabular store of (p, R~, average, innovation)
rows per infoset plus a clock per root public state, loaded before and written back after each search. It is never
an independent full-game teacher.

**Target semantics.** One strategy σ is chosen:
* `last` (default): the final predictive iterate p_{k+1};
* `avg` (diagnostic): the normalized realization average.

The same σ is:
1. the **played** strategy. The action is sampled from σ's row for the actor's actual type (exploration ε = 0 by
   default);
2. the **policy target**, given by σ's rows at the step's public states for every type with positive counterfactual
   mass;
3. the strategy of a **complete consistent backup**, one more forward/frontier/backward pass under σ.

That backup gives, for each interior public state, the conditional continuation values of both seats:
u_s(k) = Σ chance·opp-reach·v / Σ chance·opp-reach, in 1/scale units. This is the value of σ in the searched model:
σ inside the horizon, the frozen V below it. **It is not the equilibrium value.** The average strategy's rows and
exploitability are logged as diagnostics.

**Normalizations, never interchanged:**

| Quantity | Normalization |
|---|---|
| Range factors (NNUE input) | own reach per type; the NNUE normalizes them |
| Public belief (B target) | C ⊙ r0 ⊗ r1 / Σ |
| Conditional continuation values (V) | per own type, opponent marginalized under the posterior |
| Counterfactual values | conditional value × absolute counterfactual mass, used only in q |

**Re-search.** A new search runs at every new public step (ReBeL style). In matrix games the column decision shares
the row's public step and is played from the root search.

**C. Self-play.** Chance is sampled from the tree, and the action is sampled from σ. Ranges are updated exactly:
r_actor(k) ← r_actor(k)·σ(obs,k)(a). The game runs to the terminal.

**D. Fitting.** The model is fit by supervised learning on the detached records of this generation (`--buffer 1`).
* The optimizer state belongs to the network only and persists across generations.
* The strategic state never touches it.
* The model is frozen (a deep copy, with the parameters asserted unchanged) during all searches of a generation.

## 3. Losses

L = λP·LP + λS·Lsearch + λG·Loutcome + λB·LB, with (λP, λS, λG, λB) = (1, 1, 0.25, 1). The weights are documented,
not tuned. Each term is logged separately.

| Term | Definition |
|---|---|
| LP | KL(σ row ‖ policy head) over legal actions, on the acting seat's rows with positive counterfactual mass |
| Lsearch | Huber (δ = 1) on the search-backed conditional values, masked by counterfactual mass > 0 |
| Loutcome | Huber of u_s(actual own type) at each step's root public state against the realized terminal return (seat-0 payoff/scale; negated for seat 1) |
| LB | KL(exact posterior ‖ predicted joint), from the range factors of the played strategies |

**Loutcome semantics.** The return is a sample of the continuation value of the *actually played* sequence of search
policies, with later searches re-solved. That differs from σ's searched value, so the two terms stay separately
identifiable.

**Beliefs.** The search always passes exact ranges (override). The learned belief head is trained but does not enter
the loop: the exact-belief baseline comes first. Actual private types are used only as Loutcome labels, never as
strategic inputs.

## 4. Categories and information availability

| Category | Teacher | Here |
|---|---|---|
| SL | external targets | E2 only (frozen-target optimizer test) |
| RL-T | own search, tabular frontier estimates | `--model table`: independent per-public-state outputs (values [N,2,T], policy logits, belief logits), same loss and optimizer code. R1 and R2 coincide in this implementation. |
| RL-N | own search, PVB NNUE | `--model nnue`, random init |

| Role | Sees | Never sees |
|---|---|---|
| Actor | its own private type; the public history; σ of the current search | the opponent's type |
| Search | the public state; exact range factors from played strategies; the rules (legality, chance, exact terminal payoffs inside the horizon); the frozen evaluator | the actual deal; exact values below the horizon; BR/LP |
| Trainer | records (search targets, exact posteriors from played strategies); realized types and return as Loutcome labels only | BR, exploitability, LP, A–E checkpoints |
| Privileged evaluator | everything (exact BR via `best_responses`, `Benchmark.targets` for value/belief errors) | — and it feeds nothing back. There is no checkpoint selection: the last generation is reported. |

Isolation is tested: `test_learner_observer_isolation` patches BR, exploitability, exact targets and posteriors to
raise during play and fit.

**Full-depth searches** (no reachable frontier) are counted (`search_full_depth`, `eval_full_depth_searches`).
* Every matrix-game search is full-depth.
* In KP3 with d = 1, the public states at depth 1 after a bet, and those at depth 2, reach the end of the game.

Those targets are model-based, not neural bootstrapping. `records_neural_dependent` counts the records whose backup
touches a reachable neural frontier.

## 5. Depth staircase and sequence

* (d_play, d_train) = (d, d): the same search plays and produces the targets.
* (0,0) is the existing Monte Carlo reference (#151–155).
* The primary path is (1,1) → (2,2) → … .
* Internal records come from depth ≥ 2 searches: public states strictly inside the horizon below the root step. Each
  carries its own ranges, σ context, reach normalization and provenance (`root_obs`, `depth_below_root`, strategy
  label).
* Frontier states never receive targets.
* `--train-records root|root+internal` compares the two at identical search budgets: the same searches, so the same
  nodes, iterations and evaluations.

## 6. Reporting units

Exploitability is `four_quadrant_cfr.exploit`: NashConv/2 in tree payoff units, the native unit of #145. The
thresholds are 0.1 / 0.01 / 0.001 (100 / 10 / 1 mbb).

| Metric | Definition |
|---|---|
| `expl_zero_ply` | the policy head alone, with exact own-strategy ranges propagated level by level |
| `expl_search_current` | the deployed search policy: re-searched at every public state in level order, with ranges from the deployed rows |
| `expl_search_average` | the same searches' average rows |

Work counters per generation:
* games and terminal observations;
* expanded nodes, terminal nodes and frontier nodes in search;
* frontier evaluator calls and rows;
* PDCFR+ iterations;
* root and internal records;
* records depending on the neural frontier;
* outcome targets;
* search forward rows;
* fit forward/backward passes and optimizer steps;
* wall time and peak RSS.

Results tables report first crossings only where they occur. No certification protocol is claimed for any RL result
here.

## 7. Deterministic tests (`python -m unittest test_pvb_rl`)

| Test | Checks |
|---|---|
| `test_full_depth_traversal_parity` | a depth-unlimited search equals full-tree `cfr_optimizer.advance` (MP, RPS, RPS*, KP3, LP3) |
| `test_pdcfr_retained_negative_regret_bookkeeping` | C++ retained vs numba clipped, bitwise every iteration, inside depth-limited searches; negative regret carried |
| `test_depth1_backup_and_target_consistency` | with an exact continuation evaluator, the depth-1 root record equals the exact conditional values of (σ at the root, π below), and the policy target is σ |
| `test_zero_iterations_reproduce_prior` | warm-start semantics |
| `test_belief_and_reach_propagation` | frontier ranges equal `Benchmark.inputs` |
| `test_terminal_payoff_perspective` | matrix values are x'Ay and −x'Ay |
| `test_legal_masking` | NNUE and search rows are zero on illegal actions |
| `test_frozen_network_search` | |
| `test_internal_node_provenance` | |
| `test_learner_observer_isolation` | |

## 8. Future-proofing (interfaces only, not implemented)

The `Search` node arrays use per-node kinds: interior, frontier, terminal and chance. That is where the following
would attach, each as a per-node decision:
* iterative deepening;
* unbalanced or selective expansion and LMR;
* re-search;
* bounded results.

Bounds would enter as interval constraints on frontier kinds, never as fabricated point targets. Nothing here assumes
alpha-beta bounds preserve CFR convergence. There is no Q-head and no recursive query search.

## 9. Experiment log

See `results/rl-reboot/README.md` for the per-experiment tables and the commands.
