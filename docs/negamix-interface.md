# NegamixNNUE inference and checkpoint interface

This interface lets search and evaluation code, such as Codex's transition from the Student of Games reference to Negamix, use trained three-headed NegamixNNUE networks without depending on the training loop's internals. The module is `training/negamix_interface.py`, tested in `training/test_negamix_interface.py`.

## Quick start

```python
from negamix_interface import Negamix, checkpoint_metadata

nx = Negamix.load('results/quantal-logspace/E-quantal-log-1024/leduc-0/checkpoint.pt.gz')
nx.describe()                       # game, topology, setup, rounds, fits, sizes, parameter count
out = nx.infer()                    # belief, values, policy at every public state (learned beliefs)
out = nx.infer(ranges=my_ranges)    # the same with externally supplied range factors [N, 2, T]
pi  = nx.policy('learned')          # deployed (perturbed) behavioural strategy, rows x actions
nx.exploitability('learned')        # exact, original game, native units (Leduc: BB/hand)
nx.save('copy.pt.gz')               # standard checkpoint, resumable by nnue_loop.py
Negamix.load('copy.pt.gz', topology='procedural')   # same run on the rules-engine topology
```

## Reference networks

| Game | Checkpoint | Configuration | Status |
| --- | --- | --- | --- |
| Leduc | `results/quantal-logspace/E-quantal-log-1024/leduc-{0,42}/checkpoint.pt.gz` | phase E, quantal τ = 0.1, ε = 2.324e-4, log space, equal weights | Quantal E milestone: worst of the last 32 fits ≤ 0.25 mBB in all three contexts, **in the perturbed game** |
| KP13 | `results/negamix-nnue/q3/E/kuhn13-{0,42}/checkpoint.pt.gz` | phase E, untrembled | worst of the last 32 fits 0.27 / 0.29 µ |
| MP, RPS, RPS*, KP3 | `results/negamix-nnue/q3/R-E/<game>-{0,42}` (regressions) | phase E, untrembled | see `docs/negamix-nnue.md` |

## Public structure and indexing

- **Public states:** indices 0..N−1, one per public decision state. `game.seat[obs]` is the acting seat; `game.legal[obs]` is the legal-action mask, with width A = `game.width`.
- **Private types:** 0..T−1 per player, with T = `game.channels`: 3 in Leduc, 13 in KP13. `game.chance[obs, i, j]` is the absolute chance mass of the deal (i, j) at the public state (the compatibility C); zero means incompatible.
- **Behavioural-strategy rows:** row k is the information set (`game.row_obs[k]`, `game.row_rank[k]`), meaning the acting seat's type `row_rank` at public state `row_obs`. Row order is the public chart's order and is identical in both topologies. Strategies are `[rows, A]` arrays with zeros beyond each row's action count.
- **Network features:** public only. They come from the public path and observed public bits, two perspectives per public state; no private type ever enters an input.

## Network outputs (`infer`)

| Key | Shape | Meaning |
| --- | --- | --- |
| `learned_ranges` | [N, 2, T] | belief head: each player's normalized range over types (masked by compatibility) |
| `ranges` | [N, 2, T] | the ranges actually consumed: the learned ones, or `ranges=` if supplied |
| `joint` | [N, T, T] | public belief B ∝ C · r0 · r1ᵀ; all zeros when impossible, never renormalized |
| `impossible` | [N] | Σ C r0 r1 = 0 |
| `values` | [N, 2, T] | conditional continuation values u_i(k) of each player's type, own perspective, in units of the game's maximum payoff |
| `policy` | [N, 2, T, A] | **unperturbed** policy head (illegal actions masked) |
| `policy_rows` | [rows, A] | the acting rows of `policy` |

**Derived quantities** (`counterfactual_values`). The scalar public-state value is Σ_k marginal_i(k) u_i(k). The CFVs are cf_mass · u, where the absolute counterfactual mass (chance × opponent reach, excluding own reach) is supplied by the caller's solver.

**Conventions.**
- Values are defined and supervised wherever the counterfactual mass is positive, including types of zero own reach.
- Where the counterfactual mass is zero, values are undefined.

## Belief contexts and perturbation (`policy`, `exploitability`)

| Context | Ranges fed to the strategic layer | Information required |
| --- | --- | --- |
| `'teacher'` | exact posterior of the run's strategy snapshot | exhaustive scaffolding (oracle); teacher-conditioned, not autonomous |
| `'own'` | exact posterior of the network's own deployed policy, propagated level by level in log space | an exhaustive public-tree evaluator |
| `'learned'` | belief head | the network only |

**Perturbation.**
- The network predicts the unperturbed CFR strategy.
- The deployed policy applies the run's perturbation once, externally: σ̃ = (1 − ε)·π + ε·q, with q uniform (#64) or softmax(Q/τ) (#66, the reference). It is computed with log-add-exp.
- `policy(..., perturbed=False)` returns the head under the same contexts.
- **Exploitability is always exact and measured in the original game.**

**Oracle dependency of the quantal component.** Q(I, a) is obtained by exhaustive exact evaluation (`action_values`):
- `'self'` evaluates the network's own unperturbed learned-belief policy: no teacher information, but an exhaustive evaluator.
- `'teacher'` evaluates the strategy snapshot.

The two give identical exploitability to three digits on the reference networks. **Deployment of the quantal reference therefore still depends on an exhaustive evaluator**, and a non-oracle source of Q must replace it before claiming oracle-free deployment. Candidates are the value head at the child public states, or local re-solving. The uniform-tremble configuration (#64) needs no action values.

## Strategic state (`strategic_state`)

The external predictive DCFR+ state, in row form:

| Field | Meaning |
| --- | --- |
| `current` | p, the behaviour; a function of regrets and innovation |
| `regret` | r |
| `average_numerator` | the realization-weighted average numerator |
| `innovation` | the last instantaneous gain |
| `average` | the normalized realization average σ̄ |

In phase E, `current` is the post-batch current iterate, which is both the target and the deployment's strategic counterpart.

## Checkpoint format

Each file is a gzip of a single `torch.save` dictionary, written by `nnue_loop.NNUELoop.save` and `Negamix.save`.

| Key | Content |
| --- | --- |
| `cfg` | `closed_loop_cfr.Experiment`: game, seed, mode, steps, batch, topology, adam |
| `setup` | `nnue_loop.Setup`: phase, recipe, tremble ε, playing steps, freeze-teacher flag, target kind, proposal kind, perturbation, τ, logspace, relative-logit weight, action-value source |
| `state` | tuple (p, r, average numerator, innovation): float64 [rows, A] in public-chart row order |
| `current` | the proposal network's `state_dict` (phases C/D; `None` in B/E) |
| `playing` | NegamixNNUE `state_dict` (float64) |
| `optimizers` | persistent Adam states of the proposal network: {label: {full, sparse}} |
| `playing_optimizers` | persistent Adam states of the playing network: {full, sparse} |
| `progress` | the last `measure` row: exploitability in all contexts, errors, timings |
| `adam_playing`, `fits_done`, `schedule_rounds` | counters; `schedule_rounds` drives the learning-rate schedule |

**Portability.**
- Checkpoints are topology-independent. `Negamix.load(path, topology=...)` and `NNUELoop.restore(path, switch_topology=True)` resume a materialized checkpoint procedurally and vice versa.
- Continuing in either topology is bitwise identical over bounded parity windows: `training/nnue_topology_parity.py`, with results in `results/negamix-nnue/topology-parity` and `results/quantal-logspace/topology-parity`. These are bounded parity tests, not full procedural convergence runs.
- `nnue_loop.py --fork CHECKPOINT` forks with a changed `Setup`, keeping all arrays, networks and Adam moments.

## Scope and guarantees

- Exhaustive games only, so every public state is enumerated. LD6 support for the three-headed network is the next step: the policy-only LD6 quadrants are in rhalbersma/negamix#68.
- Exploitability, targets and the own-strategy context are exact. Floating-point determinism holds with `torch.set_num_threads(1)` and `torch.use_deterministic_algorithms(True)`.
- "Converged" refers to the documented milestones only: the perturbed-game Leduc reference, untrembled KP13 and the regression games. Convergence of the untrembled Leduc game is open.

Boost Software License 1.0.
