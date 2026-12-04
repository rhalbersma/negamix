<!-- SPDX-License-Identifier: BSL-1.0 -->
# ReBeL reference implementation audit (L-series)

This audit is source-grounded. It traces the executable self-play pipeline of the official ReBeL release, in 12 stages.

- **Upstream:** [facebookresearch/rebel](https://github.com/facebookresearch/rebel) at `7960a42750f3407ea9eb2c3333d4c2a7961f6df4` (2022-07-28), Apache-2.0.
- **What this document contains:** citations and short paraphrases only. No upstream code is copied into Negamix.
- **Citation format:** paths are relative to the upstream root, and `ld/` = `csrc/liars_dice/`.
- **Tags:**
  - **[source]**: read in code at the pinned commit;
  - **[run]**: computed by a small independent script (`docs/l-series/rebel-stage-map.json`, sizes below);
  - **[inferred]**: reasoning, or recollection of Brown et al. 2020, "Combining Deep Reinforcement Learning and Search for Imperfect-Information Games".
- **Out of scope:** the mathematics (the regret bounds, PBS value-function theory and SoG soundness). That belongs to the separate ReBeL/SoG mathematical audit. This document records only what the code does and where it differs from what the theory assumes.
- **Machine-readable stage map:** `docs/l-series/rebel-stage-map.json`, mapping stage → files, functions, parameters and semantics, plus the strategy roles.
- **Spot checks:** the coordinator re-read the source lines behind headline findings 1–3 and 7 and the CFR value-target mean. They match.

## 0. Headline findings

1. **The shipped config runs fictitious play (FP), not CFR.**
   - `SubgameSolvingParams::use_cfr` defaults to `false` (`ld/subgame_solving.h:48`), and `conf/c02_selfplay/liars_sp.yaml` never sets it.
   - `build_solver` returns FP unless the flag is set (`ld/subgame_solving.cc:795-799`).
   - The README's training commands add `env.subgame_params.use_cfr=true` (`README.md:40,50`).
   - Released checkpoints exist in both `fp` and `cfr` variants (`scripts/eval_all.py:34,39`). [source]
2. **Self-play and evaluation sample the stopping iteration differently.** [source]
   - **Self-play:** t ~ Uniform{0,…,num_iters}, inclusive (`ld/recursive_solving.cc:168-169`).
   - **Evaluation:** t ∝ i/2+1 over even i < num_iters, and 0 for odd i. The source comment reads "Emulate linear weigting" (`ld/recursive_solving.cc:305-309,315-319`).
3. **Value targets are never last-iterate values.** In both modes the solver always runs all `num_iters`, so the target does not depend on the sampled t (`ld/recursive_solving.cc:175-180`). [source]
   - **CFR:** a linearly weighted running mean of root values under the current iterate, over the player's 512 updates (`ld/subgame_solving.cc:579-590`).
   - **FP:** a linear mean of best-response values against the opponent's average (`ld/subgame_solving.cc:421-438`).
4. **The CFR variant is Linear CFR, with no warm start and no flooring.** [source]
   - Each subgame starts from uniform strategies and zero regrets (`ld/subgame_solving.cc:518-523`).
   - `linear_update` discounts positive and negative regrets alike by n/(n+1) (`:598-600,648-649`).
   - Regret matching works on max(R, 1e-80) (`:628-632`).
   - So it is not CFR+, and it has no prediction or optimism.
5. **The trainer's exploitability log scores the average strategy.**
   - That log is `compute_stats_with_net` → `compute_strategy_recursive_to_leaf` with `use_samplig_strategy=false` (`ld/rela/pybind.cc:63-67`; `ld/recursive_solving.cc:97-102`).
   - Only `recursive_eval --num_repeats` scores the sampled-iterate policy (`ld/recursive_eval.cc:322-386`). That sampled policy is the one the theory concerns. [source]
6. **The training data contains only player-0 roots.** With `sample_leaf=true` and `max_depth=2`, every self-play subgame root has `player_id = 0`.
   - The player flips every ply (`ld/liars_dice.h:127`). [source]
   - Leaf sampling walks two plies down (`ld/recursive_solving.cc:201-229`). [source]
   - The pseudo-leaf queries are also player-0 states. [inferred]
7. **Training needs at least 2 CUDA devices even when generation runs on CPU** (`cfvpy/selfplay.py:186`). [source] This is a blocker for a CPU-only reproduction; see `ld4-upstream-baseline.md`.

## 1. Game initialization and private-state sampling

### Files [source]
- `ld/liars_dice.h:46-155` (`Game`):
  - `get_initial_state`, `get_bid_range`, `act` at `:102-129`;
  - `num_matches` at `:83-91`.
- `ld/subgame_solving.cc:765-789` (`compute_win_probability`).
- `ld/subgame_solving.h:112-117` (`get_initial_beliefs`).
- `ld/recursive_solving.cc:160-163` (`RlRunner::step` reset).

### Parameters
- `env.num_dice=1` and `env.num_faces=4` (yaml lines 8–9).
- `RecursiveSolvingParams.num_dice` and `num_faces` have no code default (`ld/recursive_solving.h:32-33`). [source]

### Encoding [source]
- `num_actions = 1 + 2·D·F` (`ld/liars_dice.h:55`). The liar call is the last action (`:57`).
- Action a is the bid with quantity 1 + a/F and face a mod F (`:74-80`).
- Legal actions:
  - at the start, `[0, A−1)`, so the first action cannot be a liar call;
  - otherwise, the open interval `(last_bid, A)` (`:110-115`).
- A hand is an integer in `[0, F^D)`, one base-F digit per die.
- `num_matches` counts dice that show the bid face or the wild face F−1 (`:58,83-91`).
- Terminal iff `last_bid == liar` (`:117-119`).
- 1x4f sizes [run]:
  - A = 9 actions and H = 4 hands;
  - the full public tree has 511 nodes;
  - the depth-2 root subgame has 45 nodes, 8 terminals and 28 pseudo-leaves.

### Payoff [source]
- At a terminal, `player_id` is the bidder, because `act` flips the player (`ld/liars_dice.h:127`).
- Value = 2·P(win) − Σbelief, negated when the traverser is not the bidder (`ld/subgame_solving.cc:80-98,285-293,765-789`).
- So a true bid (count ≥ quantity) pays the bidder +1 and a false bid pays the challenger +1. The game is zero-sum and single-round.

### The deal [source]
- Self-play has no explicit deal. Root beliefs are uniform 1/H (`ld/recursive_solving.cc:162-163`).
- At each sampled decision, the acting player's hand is drawn from that player's current posterior, then an action is drawn from σ(·|hand) (`:210-215,257-263`).
- Over public trajectories this is equivalent to a single deal, because the sampling beliefs are updated with the same strategy (`:220-226`). [inferred]

### RNG [source]
- One `std::mt19937` per runner, seeded rank·1000 + i (`cfvpy/selfplay.py:250`; `ld/recursive_solving.h:49,85`).
- The replay seed is 10001 + rank (`cfvpy/selfplay.py:224`).
- Torch is seeded only if `cfg.seed` is truthy, and the yaml has `seed: 0`, so torch is unseeded (`cfvpy/selfplay.py:93-95`).
- Thread races make runs non-deterministic in any case. [inferred]

## 2. Public-belief construction and Bayesian updates

- **Public state:** `PartialPublicState{last_bid, player_id}`, with no history (`ld/liars_dice.h:34-44`). [source]
  - The solver's strategy tables are indexed by unrolled-tree node, so strategies are history-indexed (perfect recall).
  - The network input sees only `last_bid`. [source + inferred]
- **PBS:** (last_bid, player_id, b₀[H], b₁[H]), stored as `Pair<std::vector<double>>` (`ld/recursive_solving.h:83`). [source]
- **Reaches inside a subgame:** unnormalized. reach_p(node, h) = b_p(h)·Π σ_p(a|h) over p's own actions (`ld/subgame_solving.cc:52-78`).
  - They are normalized only when written into a query, using ε = 1e-80 (`:116-121`; `ld/subgame_solving.h:34`). [source]
- **Update between subgames:** b′_actor(h) ∝ b_actor(h)·σ(a|h). The non-actor's belief is unchanged.
  - Single-step update: `ld/recursive_solving.cc:267-273`. Leaf-walk update: `:235-245`.
  - Normalization adds 1e-80 to every entry (`:41-44`; `ld/util.h:68-78`). [source]
- **Which strategy updates beliefs:** `get_belief_propogation_strategy()` at the sampled iteration. [source]
  - CFR: `last_strategies`, the current iterate (`ld/subgame_solving.cc:686-688`).
  - FP: the average (`ld/subgame_solving.h:76-83`; `ld/subgame_solving.cc:476-478`).
  - Under ε-exploration, beliefs are still updated with the policy's probability of the action actually taken, not the ε-mixture (`ld/recursive_solving.cc:218-226`).
- **Zero reach:**
  - CFR strategies are floored at 1e-80, so no hand gets exactly zero (`ld/subgame_solving.cc:628-632`). [source]
  - An all-underflow belief normalizes to uniform. [source]
  - The additive ε pulls beliefs near 1e-80 towards uniform. [inferred, from `ld/util.h:72-77`]
  - A pseudo-leaf with zero opponent mass gets value 0 (`ld/subgame_solving.cc:263-268`). [source]

## 3. Subgame construction and depth limits

- **Builder:** `unroll_tree` (`ld/tree.h:49-70`). [source]
  - Breadth-first; a node is expanded iff depth < `max_depth`.
  - Children are contiguous and parent id < child id.
  - The backward pass is a reverse sweep over node ids (`ld/subgame_solving.cc:542`).
- **Depth:** counted in plies. `max_depth: 2` (yaml line 14; code default 2, `ld/subgame_solving.h:46`). [source]
- **Leaf types:** [source]
  - liar terminals get exact values from beliefs (`ld/subgame_solving.cc:285-293`);
  - non-terminal nodes at `max_depth` are pseudo-leaves, valued by the network (`:189-196`);
  - with no network, a non-terminal leaf throws (`:177-186`).
- **Chance:** none in the tree. The only chance event, the deal, is folded into the beliefs.

## 4. Subgame solver: CFR and FP

### Shared state [source]
- `average_strategies`, `sum_strategies` and `last_strategies`, indexed `[node][hand][action]` (double) (`ld/subgame_solving.h:38-39`).

### Initialization: no warm start [source]
- Strategies start uniform over legal actions (`ld/subgame_solving.cc:518-519,718-730`).
- Regrets start at 0 (`:522`).
- `sum_strategies` starts as the uniform strategy weighted by reach (`:125-149`). So σ⁰ enters the average with weight 1 ("We always have uniform strategy, hence +1", `:596`).

### Iterations [source]
- `num_iters: 1024` (yaml line 13; code default 10).
- Updates alternate: `step(iter % 2)`, so each player gets 512 (`:666-670`).

### CFR update (`use_cfr=true`) [source]
- **Regret update** (`update_regrets(p)`, `:538-575`):
  - reaches come from `last_strategies`;
  - leaf values (network and terminal) are recomputed for this traverser;
  - r(I,a) += v(child_a) − Σ_a σ(a)·v(child_a).
- **Discounting** (`:592-617`), with n = num_steps[p] + 1:
  - `linear_update`: pos = neg = strat = n/(n+1);
  - `dcfr`: pos = n^α/(n^α+1), neg = n^β/(n^β+1), strat = (n/(n+1))^γ;
  - `linear_update` and `dcfr` are mutually exclusive (`:533`).
- **Effect:** R_k = Σ_j r_j·j/(k+1), which is LCFR. Negative regrets are never floored. [inferred from source]
- **Policy:** σ(a) = max(R(a), 1e-80)/Σ (`:624-633`).
- **Average:** S ← (n/(n+1))·S + π_p^{σ_new}(I)·σ_new (`:636-659`). The weights are ∝ k+1, plus σ⁰ at weight 1.
  - The strategy added at step k is the one computed after that step's regret update. So the average includes a final strategy that was never played against. [source/inferred]
- **Return values** [source]:
  - `get_strategy()` = the average (`:678-680`);
  - `get_sampling_strategy()` = `get_belief_propogation_strategy()` = `last_strategies` (`:682-688`);
  - `get_hand_values(p)` = `root_values_means[p]`, a linear-weighted (2/(n+2)) running mean of root values under the iterate just played (`:579-590,694-696`).

### FP (the shipped default) [source]
- `step(p)` computes a best response against `average_strategies`, with reaches from the average (`:421-424`; `BRSolver::compute_br` `:316-358`).
- The BR value is folded in with α = 2/(m+1) (`:428-438`).
- `update_sum_strat` adds the reach-weighted BR, which is sequence-form FP (`:390-419`). It is then discounted under `linear_update` and normalized (`:441-461`).
- `optimistic` defaults to false (`:452-455`).
- Returns: the average (`:476-478`) and the linear mean of BR root values (`:484-487`).

## 5. Neural frontier evaluation

- **Query** (`write_query_to`, `ld/subgame_solving.cc:104-123`): float32 [N, 2 + A + 2H], which is [N, 19] for 1x4f. [source, run] The fields are:
  - `player_id` (1);
  - `traverser` (1);
  - one-hot `last_bid` (A; all zeros at the initial state, and the liar slot is never set);
  - normalized b₀ (H);
  - normalized b₁ (H).
- **Output:** float32 [N, H]. These are the traverser's per-hand expected ±1 payoffs, with the opponent drawn from its normalized belief ("returns expected values [batch, belief_size]", `ld/net_interface.h:26-28`). [source]
- **Into CFR:** `query_value_net(p)` writes one row per pseudo-leaf from that leaf's current reaches (`:253-269`). [source]
  - It multiplies each row by Σ_h reach_{1−p}(leaf, h), which turns normalized values into counterfactual values (`:263-268`).
  - This happens every iteration, for that iteration's traverser only (`:539-540`).
  - In FP, the reaches come from the average (`:320-321`).
- **Batching:** one forward pass per iteration per subgame, in chunks of at most 4096 rows (`ld/rela/data_loop.h:29-48`). [source]
  - CPU generation has one model per thread and no cross-thread batching (`cfvpy/selfplay.py:187-220`).

## 6. Solver-iteration sampling and exploration

- **Self-play** (`ld/recursive_solving.cc:166-177`) [source]:
  - draw t ~ U{0..1024} (1025 values, including t = 0 and odd t);
  - run t steps and call `sample_state`;
  - then continue to `num_iters`.
  - Actions are drawn from the sampling strategy after t steps: the CFR current iterate, or the FP average.
- **Evaluation** (`:305-323`): the weights are w_i = 0 for odd i and i/2+1 for even i < num_iters. Each subgame solves exactly t steps. [source]
- **ε-exploration** (`:198-209,250-255`) [source]:
  - once per `sample_state` call, a uniformly chosen player becomes the explorer;
  - at that player's nodes, with probability `random_action_prob`, a uniform legal action is taken;
  - `random_action_prob` is 0.25 in the yaml (line 10) and 1.0 as the code default (`ld/recursive_solving.h:35`).

## 7. Environment action selection and trajectory progression

- **Action choice:** draw a hand from the acting player's sampling belief, then an action from σ[node][hand], with ε as above (`ld/recursive_solving.cc:199-217`). [source]
- **`sample_leaf=true`** (yaml line 11; code default false): [source]
  - the walk continues to a subgame leaf, two plies down or to a terminal (`:201-229`);
  - a second pass recomputes the official beliefs along the path with the belief-propagation strategy (`:235-245`).
- **`sample_leaf=false`:** the walk advances one action (`:248-275`). [source]
- **Episodes:** each episode runs until a terminal, and a new game starts on every `step()` (`:160-182`). [source]
- With `max_depth=2` and `sample_leaf`, roots sit at depths 0, 2, 4, …, so `player_id = 0` always. [inferred]

## 8. Value (and policy) target generation

- **Examples per subgame:** after all `num_iters`, `update_value_network()` adds two examples per subgame root, traverser 0 and traverser 1. [source]
  - Each is `(query(root, p), get_hand_values(p))`, with root reaches equal to the initial beliefs, ε-normalized.
  - Sources: `ld/recursive_solving.cc:179-181`; CFR `ld/subgame_solving.cc:672-676`; FP `:471-474`; `add_training_example` `:220-226`.
  - Shapes: query [2 + A + 2H], values [H], float32 (`ld/rela/types.cc:56-63`).
- **Target semantics:**
  - CFR: the linear mean of current-iterate root values over all 512 own steps;
  - FP: the linear mean of BR values against the opponent's average;
  - neither depends on the sampled t. [source]
- **Bootstrapped:** root values include network outputs at the depth-2 pseudo-leaves, from the actor's possibly stale weights. [source/inferred]
- **Root only, with no policy targets.**
  - Targets come only from subgame roots, never from intermediate nodes.
  - `train_policy` is unset, and its code path uses attributes that `Net2` lacks (`cfvpy/selfplay.py:101,109-117`).
  - The C++ never emits policy examples. [source]

## 9. Replay

- **Buffer:** `rela::PrioritizedReplay<ValueTransition>` with `use_priority=false`, which is asserted (`cfvpy/selfplay.py:406`; yaml line 43). [source]
- **Capacity:** the yaml's 2,000,000 overrides the code default 2²⁰ (`cfvpy/selfplay.py:222-231`). [source]
  - The ring holds 1.25 × capacity (`ld/rela/prioritized_replay.h:238`).
  - Writers block when it is full (`:64-65`).
- **Insertion and eviction:** examples are appended with priority 1 (`ld/rela/data_loop.h:50-55`). Eviction is FIFO, down to capacity, but happens only inside `sample()` (`ld/rela/prioritized_replay.h:473-477`). [source]
- **Sampling:** uniform with replacement (`:451-486`). There are 8 prefetched batches (`:280-293`), so a batch can lag the buffer by up to 8 samples. `alpha` and `beta` are unused. [source]
- **Reuse:** the trainer waits until num_add·`train_gen_ratio` ≥ `train_epoch_size`·(epoch+1) (`cfvpy/selfplay.py:391-405`). [source]
  - That is ≥ 6,400 new examples per 25,600-sample epoch, so at most about 4 reuses per example. [run/inferred]
  - At that rate the 2M buffer covers about 312 epochs of network versions. [run/inferred]
- **Validation:** every 100 epochs, 100 batches drawn from the same buffer, so it is not held out (`cfvpy/selfplay.py:352-362`). [source]
- **Minor bug:** `replay.save` dumps from index 0 rather than from `head_` (`ld/rela/prioritized_replay.h:123-130`). [source]

## 10. Network, loss and optimization

- **Architecture:** `Net2` = [Linear → LayerNorm → GELU] × `n_layers`, then Linear(n_hidden, H). The output layer is scaled by 0.01 at initialization (`cfvpy/models.py:20-94`). [source]
  - Settings: `n_hidden 256`, `n_layers 2` (code default 3), `use_layer_norm true` (yaml lines 28–33).
  - 1x4f: 19 → 256 → 256 → 4, with 72,964 parameters. [run]
- **Input and output:** the raw query in, raw per-hand values out, with no output normalization. [source]
- **Loss** (`cfg.loss=huber`): x² if |x| ≤ 1, else 2|x| − 1 (twice SmoothL1, δ = 1), on target − prediction. It is averaged over hands, then over the batch. There is no masking and no belief or importance weighting (`cfvpy/selfplay.py:135-152`). [source]
- **Optimizer:** Adam, lr 3e-4 (`conf/common/optimizer/adam.yaml`). [source]
  - The lr is halved at epochs 399 and 799, at most twice (`cfvpy/selfplay.py:341-351`).
  - Gradients are clipped to global L2 norm 5.0 (`:434-436,636-651`).
  - Each epoch is 50 steps of batch 512, with `max_epochs` 10,000 (`:295-300`).

## 11. Actor/trainer synchronization and checkpoints

- **Process model:** a single Python process. [source]
  - The trainer runs on `cfg.device or "cuda"` (`cfvpy/selfplay.py:56`).
  - 60 C++ generation threads (`ld/rela/context.h:48-55`) each loop `RlRunner::step()` (`ld/rela/data_loop.h:67-76`).
  - CPU generation uses 60 single-model `ModelLocker`s, each holding a TorchScript-scripted CPU copy of the model (`cfvpy/selfplay.py:187-220`).
- **Weight refresh:** `ModelLocker::updateModel` pops the models, blocking on in-flight forwards, then calls `load_state_dict` from the trainer and pushes them back (`ld/rela/model_locker.h:69-79`). [source]
  - It runs every epoch (`network_sync_epochs: 1`), and unconditionally for epoch < 15 (`cfvpy/selfplay.py:509-512`).
  - There is no export step to the actors.
- **Staleness:** actor weights are at most about one epoch old. [source + inferred]
  - Samples carry no network-version tag.
  - Replay mixes many versions.
  - A single subgame solve can span a weight swap between iterations, because locking is per forward call. [inferred]
- **Periodic outputs** [source]:
  - checkpoints `ckpt/epoch{N}.ckpt` and `.torchscript` every 10 epochs (`:523,549-552`);
  - an exploitability probe every 20 epochs (`:555-570`);
  - a replay dump every 200 epochs (`:364-375`).
- **Multi-node:** SLURM ranks have no gradient all-reduce, so they train independently (`:58-65`). [source]

## 12. Recursive strategy construction and exploitability

### Assembling a full-game strategy [source]
1. **`compute_strategy_recursive`** (`ld/recursive_solving.cc:46-74`) keeps each subgame's root average strategy only. It is used only by pybind `compute_exploitability_with_net` (`ld/rela/pybind.cc:45-55`).
2. **`compute_strategy_recursive_to_leaf`** (`:76-134`) copies the strategy of every internal subgame node, propagates reaches down a BFS, normalizes at the non-terminal leaves, and recurses. The trainer metric uses it with the average strategy (`ld/rela/pybind.cc:57-84`).
3. **`compute_sampled_strategy_recursive_to_leaf`** (`:301-327`) works like (2), but each subgame stops at a sampled t. It copies the sampling strategy and propagates beliefs with the belief-propagation strategy.

### `recursive_eval` (`ld/recursive_eval.cc`) [source]
- **Tabular baseline:** solves the full game without a network for `subgame_iters`, and reports it as "full_tree" (`:273-309`). It uses linear updates unless `--no_linear` or `--dcfr` is given, and CFR when `--cfr` is given (`:248-249,275`).
- **ReBeL policy:**
  - builds `num_repeats` sampled strategies of type (3) in parallel, with seed = index (`:117-191`);
  - combines them as final = Σ_k reach_k·σ_k / (Σ_k reach_k + 1e-6), with own reach including the 1/H prior (`:141-150,350-363`).
  - This is the behavioural form of the uniform mixture. [inferred] The +1e-6 makes very-low-reach nodes slightly sub-stochastic. [inferred]
- **Exploitability:**
  - an exact full-tree best response for each player from uniform root beliefs (`ld/subgame_solving.cc:802-816`);
  - reported as (BR₀ + BR₁)/2 (`:818-821`; `ld/recursive_eval.cc:397-406`), which equals NashConv/2 in this zero-sum game. [inferred]
- **Paper table** (`scripts/eval_all.py`) [source]:
  - covers 1x4f, 1x5f, 1x6f and 2x3f, each with fp and cfr;
  - averages checkpoint epochs 980, 1000 and 1020;
  - flags `--mdp_depth 2 --subgame_iters 1024 --num_repeats 1024` (`:32-36,62-93`); the README uses 4097 (`README.md:69`);
  - reports `full_tree` and `repeated toleaf 1024`, averaged over the epochs (`:128-155`).
  - Averaging a sampled mixture's exploitability over checkpoints is an upward-biased estimate, consistent with the README's "upper bound" wording (`README.md:74`). [inferred]
- **Trainer log:**
  - `exploitability_last` is method (2) with the average strategy (`cfvpy/selfplay.py:555-570`; `ld/rela/pybind.cc:63-67`);
  - it also logs the value MSE against solved subgames at depths `mdp_depth` and 2·`mdp_depth` (`ld/stats.cc:44-153`), whose inner solver always uses the default parameters, i.e. FP (`ld/stats.cc:118-122`).

## Strategy roles

| Role | CFR mode (`use_cfr=true`) | FP mode (shipped yaml) |
|---|---|---|
| **Current** | `last_strategies`, regret matching on floored regrets (`ld/subgame_solving.cc:619-634`) | the step's best response (`:316-358`) |
| **Average** | `average_strategies`: linear weights, with σ⁰ uniform at weight 1 (`:636-659`); returned by `get_strategy` (`:678-680`) | `average_strategies` (`:439-461,476-478`) |
| **Sampled (self-play)** | current iterate after t ~ U{0..1024} (`ld/recursive_solving.cc:168-174`; `ld/subgame_solving.cc:682-684`) | average after t ~ U{0..1024} (`ld/subgame_solving.h:76-78`) |
| **Sampled (eval)** | current iterate after even t, ∝ t/2+1 (`ld/recursive_solving.cc:305-319`) | average after even t |
| **Deployed in self-play** (chooses actions) | sampled current iterate, plus ε = 0.25 for one random player (`:199-217`) | sampled average, plus ε |
| **Generates next-PBS beliefs (self-play)** | current iterate at t (`:235-245`; `ld/subgame_solving.cc:686-688`) | average at t |
| **Generates leaf-query beliefs (inside the solver)** | current-iterate reaches, every iteration (`ld/subgame_solving.cc:539-540`) | average reaches (`:320-321,422-424`) |
| **Generates beliefs in `recursive_eval`** | current iterate at the sampled t (`ld/recursive_solving.cc:100-102,115-121`) | average at t |
| **Generates beliefs for the trainer metric** | average (`ld/recursive_solving.cc:97-102`) | average |
| **Generates training targets** | linear mean of current-iterate root values over all 512 steps (`ld/subgame_solving.cc:579-590`) | linear mean of BR values against the opponent's average (`:421-438`) |
| **Evaluated (paper numbers)** | reach-weighted mixture of 1024 sampled recursive strategies, scored by an exact full-tree BR (`ld/recursive_eval.cc:340-386`) | same |
| **Evaluated (trainer log)** | average-strategy recursive to-leaf strategy (`ld/rela/pybind.cc:63-67`) | same |

## Target stability, read against the LP3 findings

The Negamix result in question is `results/calibration/lp3-e-current/report.md` on #125. Under full-strength PDCFR+ prediction (λ = 1), the current iterate goes through a long period-2 transient. λ ∈ [¼, ¾] removes it within the tested horizon.

1. **ReBeL's targets are never last-iterate values.**
   - The CFR target averages the root values of every played current iterate, with linear weights (`ld/subgame_solving.cc:580-590`).
   - A period-2 current-iterate oscillation would therefore be averaged out of the target, not built into it.
   - The target also does not depend on the sampled t (`ld/recursive_solving.cc:175-180`). [source + inferred]
   - FP targets are averages of best-response values. Each is an upper bound for its player, so FP targets are optimistically biased for both players until FP converges. [inferred]
2. **The CFR variant has no prediction.** LCFR with plain regret matching has no optimism, so the PDCFR+ period-2 mechanism does not arise. [source + inferred]
   - ReBeL never relies on last-iterate convergence.
   - The literal last iterate (t = 1024) is deployed with probability 1/1025 in self-play, and never in eval, where the largest t is 1022.
3. **Random-iteration sampling is what keeps beliefs consistent.** [inferred from source]
   - At iteration t, CFR-D queries leaf values at the PBSs induced by σ_t (`ld/subgame_solving.cc:539-540,253-269`).
   - Deploying σ_t and propagating beliefs with σ_t means the next root PBS is one whose leaf values the solver actually used.
   - Deploying the average, as the trainer metric does, produces leaf beliefs that were never network inputs during that solve.
   - FP is internally consistent: its leaf queries use average-strategy reaches, and it deploys the average.
   - Caveat (train/eval mismatch): self-play samples t uniformly, while the average and eval use linear weights. Self-play also includes odd t, where the two players have unequal update counts.
4. **Where noise and non-stationarity enter.** [source for the mechanisms; inferred for their effects]
   - (a) The actor network is stale by up to about one epoch, and can swap weights mid-solve (`ld/rela/model_locker.h:69-95`).
   - (b) Leaf values are bootstrapped at every depth-2 frontier.
   - (c) FIFO replay mixes about 300 epochs of network versions, unversioned, plus an 8-batch prefetch lag.
   - (d) Each example is reused up to about 4×.
   - (e) The PBS distribution moves with the policy; ε = 0.25 broadens it.
   - (f) The averaged targets carry finite-T bias, including from the near-uniform early iterates.
   - (g) The additive-ε normalization distorts very peaked beliefs (`ld/util.h:72-77`).
   - (h) The Huber loss caps the gradient from large errors.
5. **Implications for Negamix.** [inferred]
   - Using PDCFR+ last-iterate values as targets would import the LP3 instability.
   - Follow ReBeL instead:
     - average the values over iterations;
     - deploy, and propagate beliefs with, a randomly sampled **played** iterate, drawn with the same weights as the value average.
   - With predictive variants, the sampled iterate must be the strategy actually played at that iteration (the one whose leaf queries were evaluated), not the post-update or predicted policy.
   - This is a design constraint on L3, not a recommendation to switch optimizer.

## Hidden assumptions

- **Small public state.** There is no chance after the deal, and the public state is (last_bid, player) with no history. The legal actions depend only on `last_bid` (`ld/liars_dice.h:34-44,110-115`). [source]
- **Independent private hands.** There is no card removal: beliefs are separate per player, and terminal values need only the opponent's marginal (`ld/subgame_solving.cc:765-789`). [source] Leduc, with its shared deck, violates this assumption.
- **Two-player zero-sum ±1.** There is no value-symmetry trick. Each PBS gives two examples (traverser 0 and 1), with no negation or seat-swap augmentation (`ld/subgame_solving.cc:672-676`). [source]
- **Strict alternation.** `player_id` equals depth parity, so with `max_depth=2` the network only ever sees player-0 states. [inferred]
- **Belief scaling.** Values are assumed invariant to belief scale and homogeneous of degree 1 in opponent mass (`ld/subgame_solving.cc:263-268`). [source]
- **Implicit action masking.** Strategy vectors are zero outside the legal range (`ld/subgame_solving.cc:718-730`; `ld/recursive_solving.cc:223,239`). [source]
- **Exact BR is feasible.** The full public tree has 511 nodes for 1x4f and 8,191 for 1x6f and 2x3f. [run]
- **Asserts are live.** CMake sets `-O3` but neither `NDEBUG` nor a build type (`ld/CMakeLists.txt:7-10`). [inferred]
- **Hardware.** Training requires 2 or more GPUs (`cfvpy/selfplay.py:186`), and `create_torchscript_net` defaults to "cuda" (`ld/real_net.cc:130-132`). [source]

## Paper vs code ([inferred] = from memory of the paper)

1. **Iteration sampling.** The paper samples t ~ unif{t_warm+1, T} and plays π^{t−1}. The code uses t_warm = 0 and includes π^T, with uniform t in self-play but linear even t in eval. [inferred / source]
2. **Value averaging.** The paper averages ComputeEV uniformly. The code uses linear weights under `linear_update`. [inferred / source]
3. **Policy network and warm start.** The paper describes them; the code has neither. [inferred / source]
4. **Leaf sampling.** The paper draws a full history from β once. The code resamples the actor's hand at each decision, which is equivalent in distribution. [inferred]
5. **Network output.** The paper outputs infostate values for each player. The code outputs one player's values, selected by a traverser bit. [inferred / source]
6. **Default solver.** The yaml defaults to FP, and CFR-D needs an override. [source]
7. **Loss and optimizer.** In the code: Huber (2× SmoothL1), Adam 3e-4, two lr halvings and clip 5. It is not established whether the paper states these. [source / inferred]
8. **Reported exploitability.** It is a three-checkpoint average of a 1024-repeat sampled mixture, which is upward-biased. [inferred]
9. **Wild face.** The highest face F−1 is wild in the code. [source]

## Unresolved semantic questions

1. The exact hyperparameters of the released checkpoints, including whether `use_cfr` was overridden for the `cfr` files and what `num_iters` and `random_action_prob` were.
2. Whether the uniform-t (self-play) versus linear-even-t (eval) mismatch is intentional, and how much it changes the PBS distribution seen in training.
3. Whether the CFR average is meant to include σ⁰ and the never-played final strategy.
4. Whether mid-solve weight swaps are accepted by design, given that there is no per-solve version pinning.
5. Whether the code's value semantics match the paper's infostate-value definition exactly. In the code the value is per-hand, against the opponent's normalized belief, for one traverser. This includes how player-1 values are represented. (Question for the mathematical audit.)
6. How odd t in self-play (unequal update counts) interacts with the theory. (Question for the mathematical audit.)
7. Whether the +1e-6 sub-stochastic mixing in `recursive_eval` has a measurable effect on reported exploitability.
8. Dead or buggy code off the main path:
   - `compute_exploitability_no_net` never steps the solver (`ld/rela/pybind.cc:86-105`);
   - `cfvpy/utils.py:98-126` calls a non-existent `build/cfr`;
   - the `model.eval()` loop iterates over the wrong list (`cfvpy/selfplay.py:216-217`), which is harmless for `Net2`.
