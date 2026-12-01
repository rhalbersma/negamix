# Search-enhanced self-play in Leduc

## Answer to the principal question

At the search budgets tested here, genuine search-enhanced RL does **not** beat the global-distillation floor of PR #57 (1.4–1.6 mBB/hand). The search does what ReBeL and Student of Games require of it:

1. Local search improves the unsearched network.
2. Training on those improvements strengthens later unsearched policies.
3. Better networks then give stronger search.

The best searched agent reaches 1.8–1.9 × 10⁻² BB/hand with depth-limited predictive DCFR+ and 256 iterations per search. The limit is not the networks. With exact leaf values, the truncated round-1 game converges only as about T^-0.26: its exploitability under the leaf model is 1.8e-2 at T = 16, 1.06e-2 at T = 64 and 8.6e-3 at T = 256. A searched agent with exact leaf values stays near 3 × 10⁻² at T = 64 and T = 256. Predictive DCFR+'s fast convergence on the full game, which reaches 1 mBB in about 300 iterations, does not survive a round boundary whose leaf values are re-solved as the beliefs change.

**Track 1, width.** One matched W128 run of the strongest #57 configuration ends at 1.52 and 1.62 mBB/hand on seeds 42 and 0, against 1.52 and 1.53 at W64. The wider network fits its target slightly more tightly late in training: worst-row TV of 2.4–6.8 × 10⁻⁴ against 5.8–8.3 × 10⁻⁴. The amplified imitation errors that set the floor arise early, with a worst-row TV of about 2 × 10⁻³ around rounds 86–175 at both widths. So width does not move the floor (`results/local-search-rl/width/`).

Exploitability is in BB/hand. Value errors are in pot units.

## Method (`training/local_search.py`, `training/search_rl.py`)

The method follows ReBeL's Algorithm 1 (Brown et al. 2020, Sec. 5–6, App. I–J), read from the paper text, with Student of Games' separation of value and policy targets.

- **Public belief state (PBS).** A public observation plus both seats' exact ranges. The deal posterior is the exact Bayes product chance(o)·r0·r1, so no beliefs are learned or approximated.
- **Search.** Temporary predictive DCFR+ runs on the subgame below the PBS, with alternating updates, discounted regrets, predictive iterates and realization averaging inside the solver. Leaves sit one or two public decisions deep, or at the first decisions of the next betting round. On each iteration, a range-conditioned W64 value network V(o, r0, r1) values the leaf PBSs that the current iterate induces (CFR-D) or that the running average induces (CFR-AVG). The network has an exact frozen Bayes belief layer and DeepStack's zero-sum correction, and returns per-hand values for both seats. The solver state is discarded after each search.
- **Two networks with separate roles.** The range-independent W64 global blueprint π(o, type), which is #57's network at the zero range context, is the unsearched policy. It also provides the search's first iterate. The value network carries all range conditioning, so information-set identity never depends on transient ranges.
- **Targets.** Value targets are the search root's per-hand counterfactual best-response values against the other seat's average. Policy targets are the average policy at every information set of the subgame, weighted by own-range reach. Both go into circular replay buffers (ReBeL, App. E) and are trained with Adam at 3 × 10⁻⁴: Huber loss for values, squared error for policy scores.
- **Self-play.** Draw an iteration t with probability proportional to its averaging weight t^γ. Sample a deal from the exact PBS and walk π^t to a leaf, with one seat exploring uniformly with probability 0.25. Continue from the leaf beliefs induced by π^t (CFR-D) or by the average (CFR-AVG).
- **Diagnostics.** These are exact and never used for training: the blueprint's exploitability, and that of the searched agent. For CFR-D the searched agent is ReBeL's safe test-time procedure (Sec. 6, Theorem 3), evaluated in expectation over iterations: exactly for the leaf-free round-2 searches and with 16 equal-mass iterations at the root. For CFR-AVG it is the deterministic composition. There are no Nash labels, approximate beliefs, MMD or pruning.

Two corrections were needed and are tested:

- **Zero-range hands.** A hand with zero range at a leaf PBS must receive its counterfactual best-response (deviation) value. With these values, the exact-leaf safe agent on KP-3 at depth 1 improves from 0.15 to 2.7e-2.
- **Safe test-time play.** Composing searches with average-induced beliefs under CFR-D is unsafe: with exact leaf values it gives 0.13 on KP-3 and 4.1e-2 on Leduc. ReBeL's random-iteration rule is required.

The tests are in `test_local_search.py`. A full-depth search equals tabular predictive DCFR+ to 10⁻¹⁰, root values equal exact counterfactual best responses, and round-depth subgames partition Leduc's information sets.

## Results (`results/local-search-rl/curves.png`, `summary.json`)

| Run (Leduc, W64) | Episodes | Blueprint | Searched agent (best) | Value error (PBS MAE) | Search work | Wall clock |
| --- | --- | --- | --- | --- | --- | --- |
| Round leaves, CFR-D, T = 16 | 4,096 | 7.0e-2 | 6.9e-2 (6.9e-2) | 5.7e-2 | 9.3e7 | 756 s |
| Round leaves, CFR-D, T = 64, seed 0 | 4,096 | 3.8e-2 | 2.8e-2 (2.8e-2) | 5.6e-2 | 3.5e8 | 1,238 s |
| Round leaves, CFR-D, T = 64, seed 42 | 4,096 | 4.8e-2 | 3.2e-2 (2.9e-2) | 4.8e-2 | 3.6e8 | 1,148 s |
| Round leaves, CFR-D, T = 256 (time limit) | 1,878 | 5.2e-2 | 1.9e-2 (1.8e-2) | 5.5e-2 | 6.4e8 | 1,368 s |
| Round leaves, CFR-AVG, T = 64 | 2,048 | 4.9e-2 | 3.8e-2 (3.8e-2) | 5.8e-2 | 1.8e8 | 571 s |
| Depth 2, CFR-AVG, T = 64 | 2,048 | 1.7e-1 | 5.9e-1 (3.7e-1) | 7.0e-2 | 1.2e8 | 748 s |
| Depth 1, CFR-AVG, T = 64 | 2,048 | 4.3e-1 | 6.2e-1 (2.9e-1) | 7.5e-2 | 7.6e7 | 982 s |

All runs start from random initialization, where both the blueprint and the searched agent are at about 1.2. Search work counts history visits. Adam steps are 16 per episode. Peak RSS is about 0.5 GB.

- **Search improves the unsearched network.** In every CFR-D run with round leaves and T ≥ 64, the searched agent ends below the blueprint: 2.8e-2 against 3.8e-2, 3.2e-2 against 4.8e-2, and 1.9e-2 against 5.2e-2.
- **Training on search improves later unsearched policies.** The blueprint, trained only on search policies, falls from 1.17 to 3.8–7.0 × 10⁻². The value network's held-out round-2 PBS error falls from 0.15 to about 0.05 in every run.
- **Better networks give stronger search.** The searched agent improves as the networks train: 0.58 at initialization, 3–8 × 10⁻² after about 300 episodes, and 1.8 × 10⁻² at T = 256. More search effort helps monotonically with round leaves: T = 16, 64 and 256 end at 6.9e-2, 2.8–3.2e-2 and 1.9e-2.
- **Depth.** Shallower search is worse. With leaves one or two decisions deep, more levels rest on learned values, the value error stays higher (7–7.5 × 10⁻²), and the searched agent ends worse than the blueprint. With one betting round per search, the round-2 searches are exact and only the round-1 search uses network leaves. That split is the right one for Leduc.
- **Matched compute against #57.** Global distillation reached 1.5 mBB with about 2.5 × 10⁸ history visits (32,768 strategic updates of about four traversals each) and 131,072 Adam steps in about 600 s. Search-enhanced RL at a comparable 1.8–3.6 × 10⁸ history visits is at 2.8–3.8 × 10⁻², about 20 times worse.

## Why the search is limited (`raw/trunkgap*.log`, `raw/oracle-*.log`)

Exact leaf values come from solving every leaf PBS to the end of the game, with 256 PDCFR+ iterations each. They isolate the search from the networks.

| Exact-leaf diagnostic (Leduc, round leaves) | T = 16 | T = 64 | T = 256 |
| --- | --- | --- | --- |
| Truncated-game exploitability under the leaf model, CFR-D | 1.78e-2 | 1.06e-2 | 8.6e-3 |
| Same, CFR-AVG | 1.20e-2 | 9.5e-3 | 1.33e-2 |
| Same, CFR+ / DCFR+ | — | 9.7e-3 / 9.2e-3 | — |
| Searched agent, safe (CFR-D) | — | 3.0e-2 | 3.95e-2 (16 iterations) |
| Searched agent, unsafe composition | — | 4.1e-2 | 2.8e-2 |
| Searched agent, CFR-AVG composition | — | 2.65e-2 | — |

The truncated game converges at about T^-0.26 under every schedule. Many hands have zero range at round-2 leaves, for example after round-1 raises. Their deviation values depend on which of the leaf PBS's many equilibria the opponent happens to play, and the opponent's equilibrium ignores those hands. The root search chases these values, so it settles slowly. This is the uniqueness caveat in ReBeL's footnote 8, the same per-hand non-uniqueness measured in #37 (up to 0.14 between equilibria), now appearing as slow convergence.

The learned agent at T = 256 (1.9e-2) is better than the exact-leaf agent at the same T. In these runs the blueprint warm start and the network's smoother values converge better than exact best-response values, which jump with the beliefs.

## Implications and next steps

- **Global blueprint plus search.** In a two-round game the global blueprint is the stronger learner per unit of compute. Search helps only near a good blueprint. ReBeL's App. J warm start, with best-response regrets scaled by 15 and the average seeded from the blueprint, is the natural next test: the search would refine #57's 1.5 mBB blueprint instead of solving from the first iterate.
- **Safe re-solving gadgets.** DeepStack-style re-solving would make the deviation values of zero-range hands explicit constraints instead of arbitrary equilibrium selections. This is the principled fix for the slow truncated-game convergence. Both residual gadgets in #37 already exist.
- **Larger games.** The case for search grows with game size. Leduc's single round boundary is the worst case for its overhead and the best case for a global blueprint.

## Reproduction

~~~sh
cd training
python -m pytest test_local_search.py
python search_rl.py --output OUT --tag leduc-cfrd-round-T64-s0 --config '{"depth": "round", "iterations": 64, "episodes": 4096}'
python search_rl.py --output OUT --tag leduc-cfrd-round-T256-s0 --config '{"depth": "round", "iterations": 256, "episodes": 4096, "time_limit": 1500}'
python search_rl.py --output OUT --tag leduc-avg-d1-T64-s0 --config '{"depth": 1, "iterations": 64, "leaf": "average", "episodes": 2048}'
python run_distill.py --stage width --output OUT
python report_local_search.py --input ../results/local-search-rl/raw --output ../results/local-search-rl
~~~

Each run's configuration is stored in the first row of its JSONL. `results/local-search-rl/checkpoints/` holds the resumable end-of-run checkpoints of the round-leaf CFR-D runs at T = 256 and T = 64 (seed 42). Each contains both networks, both Adam states, statistics and RNG states.

Boost Software License 1.0.
