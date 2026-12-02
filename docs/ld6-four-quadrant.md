# LD6 in the four quadrants

This adds perfect-recall six-sided Liar Die (LD6, [rules and reference](ld6-perfect-recall.md)) as the seventh four-quadrant benchmark. The game is implemented through the repository's generic interfaces and cross-checked against an independent enumeration and sequence-form LP. Nothing is sampled, pruned, cut off or abstracted.

- **Step 1: exact quadrants.** Q1 (materialized) and Q2 (procedural) run with predictive DCFR+, with CFR+ as a control.
- **Step 2: neural quadrants.** Q3 (materialized) and Q4 (procedural) use the unchanged PR #63 policy-only closed loop.

## Result: exact quadrants

- **All reference counts reproduce exactly**, in both the materialized tree and the independent enumeration: 352,945 histories, 3,240 information sets, 3,139 / 1,290 sequences.
- **The independent LP gives 0.36666666666666664 for player 0**, which matches 11/30 within 1e-16. Its half-NashConv is 8.3e-17.
- **The repository's `best_responses` and `exploit` agree with the independent best response** to within 1.1e-16 on six profiles: the LP equilibrium, uniform, and four random profiles.
- **Q1 predictive DCFR+ crosses every threshold through 1e-6 in 132 rounds.** That took 1.13 s after warmup and 10.5 s wall clock, including a 4.4–6.6 s tree build. CFR+ needs 10,606 rounds for 1e-5 and is **censored at 1e-6**: its round-65,536 cap ended at 3.98e-6.
- **Q1 and Q2 are bitwise identical**, using the PR #63 arithmetic order without changes. The four strategic arrays and both best-response seat values match at rounds 1, 2, 17, 64 and 132 for predictive DCFR+, and at rounds 1, 2, 17 and 64 for CFR+. Round 132 is the 1e-6 crossing.
- **LD6 is about 180 times larger than Leduc in histories**, and an exact Q1 round takes about 100 times longer.

## Result: neural quadrants

These runs use the unchanged PR #63 recipe:
- `closed_loop_cfr.py --mode sparse --steps 128 --adam persistent`, with batch 17 and predictive DCFR+;
- the policy-only `BootstrapNNUE` 'P' (public) variant, W64, with a current/proposal network and an average/deployed network;
- seeded Gaussian initialization, seeds 0 and 42.

The LP solution is used only as an evaluation reference, never as a target. Nothing in the learning algorithm, width, learning-rate schedule or fitting budget was changed.

- **Q3 sustains 1e-5 on both seeds and is censored at 1e-6.** "Sustained" means 32 consecutive fits below the threshold.
  - **Cap.** 8,192 fits (139,264 rounds) per seed, about 2.5 h each.
  - **Seed 0** first sustains 1e-2, 1e-3, 1e-4 and 1e-5 at rounds 1,326, 1,921, 3,723 and 5,933.
  - **Seed 42** first sustains them at rounds 1,564, 2,159, 3,111 and 100,164.
  - **Deployed floor.** The deployed network never went below 4.79e-6 (seed 0) or 5.86e-6 (seed 42). The exact realization average reached 2.5e-9 and 4.5e-9, so the deployed network's fit to it is the limiting factor: its worst-row TV is 3e-4 to 8e-4.
- **Q4 is a bounded topology-parity study, not a convergence run.** I ran six 16-fit windows: from random initialization, from the fit-512 Q3 checkpoint, and from the final fit-8,192 Q3 checkpoint, on both seeds.
  - **All six are bitwise identical to Q3.** This covers all 544 seat updates, all 32 policy-target encodings, and all 4,096 gradient and 4,096 Adam steps per window.
  - **Evaluator outputs.** All fit-level outputs agree exactly, as do the final strategic arrays, both networks and both persistent Adam objects per network.
  - **Cost.** Q4 costs 35–36 s per fit in pure Python, against about 1.1 s for Q3. A full 8,192-fit Q4 run would take about 82 hours.

## Milestone: exact LD6 (Q1/Q2) passed

- **Verification is exact.** All counts match the reference: histories, node types, information sets and sequences. The independent LP value is 11/30 to 1e-16, and the independent and repository best responses agree to 1.1e-16.
- **Q1 predictive DCFR+ reaches 1e-6 in 132 rounds.**
- **Q1 and Q2 are bitwise identical** in all four strategic arrays and in the evaluator outputs, for 132 rounds of predictive DCFR+ and 64 rounds of CFR+.
- **The CFR+ control is censored at 1e-6.** It stopped at the 65,536-round cap with half-NashConv 3.978109e-6.
- **Predictive DCFR+ needs about 130 times fewer rounds than CFR+ at 1e-5** (81 vs 10,606).

The full per-round Q1 curves for both optimizers are in `results/ld6-four-quadrant/q1-*/curve.npz` and are plotted in `q1-convergence.png`.

## Encoding (`training/ld6.py`)

- **Public state.** The public state is the tuple of public actions: claims are 1..6 and an accept is 0. For example, `(3, 0, 5)` means claim 3, accept, claim 5. Its length parity is the decision phase: even is claim, odd is respond. Its even positions form the claim tuple. Doubts lead only to terminals, so they never appear in a decision state.
- **Seat.** The acting seat is `((len + 1) // 2) % 2`.
- **Observation.** The observation index is the state's position in the depth-first, action-slot-order enumeration `PUBLIC`, which has 95 decision states. That is 32 claim states and 63 response states.
- **Features.** The feature row has 7 columns: a phase bit, then one indicator per announced claim value. Claims strictly increase, so a phase and a claim set name exactly one public state.
- **Channel.** The private channel is the base-6 index of the acting seat's complete own roll tuple, among the 6^m tuples of its length m. The public state implies m, so the channel ranges over 6, 36 or 216 values depending on phase.
- **Information-set key.** The materialized `info` is `(public, own rolls)`. That equals the doc's (seat, phase, claim tuple, own roll tuple), because the public state determines seat, phase and claims. The opponent's rolls never enter a key or a channel.
- **Distinct pairs.** `compile_tree` requires a distinct (observation, channel) pair per information set. This encoding gives one, since every information set is exactly one (public state, own roll tuple).
- **Action slots.**
  - At a claim node, slot a claims (previous claim + 1 + a).
  - At a response node, slot 0 is doubt and slot 1 is accept.
  - Forced decisions are kept as one-action information sets: claim 6 after a claim of 5, and doubt after a claim of 6.
- **Tree shape.** The materialized tree runs roll (chance, 6 × 1/6), then claim, then response. A response leads to a terminal (doubt) or to the next roll (accept). Terminal utility is +1 or −1 for player 0, with `payoff_units = 1`, so units are native.
- **Procedural Q2.** `LD6Rules` is the procedural rule object. Its `State.cards` holds each seat's own roll tuple and `State.data` holds the latest roll. `LD6Procedural(ImplicitGame)` overrides `info_key` to return the same (observation, channel) pair as the materialized tree. It uses `path_radix = 8`, not the default 16:
  - A full history has up to 18 edges.
  - 16^18 = 2^72 would overflow the signed 64-bit path identity.
  - 8^18 = 2^54 still allows the six alternatives per node.
- **Registration.** `four_quadrant_cfr.py` registers LD6 through `EXACT_GAMES = GAMES + ('ld6',)`, `materialized`, `procedural` and `thresholds`. LD6 is deliberately kept out of `GAMES`, because the neural harnesses label its six entries one by one.
- **Native thresholds.** `NATIVE_THRESHOLDS` holds 1e-2 to 1e-6 and is used for LD6. The other games keep their mBB/µBB labels.
- **Additive changes to the harness.** None of these alters the behaviour of the six existing games:
  - `tabular_run` gains an optional wall-clock cap.
  - It reports training and evaluation seconds and history visits separately.
  - `parity` reports bitwise equality alongside the maximum errors.

## Reusable API

All modules live under `training/`. Run with `PYTHONPATH=training`.

```python
from ld6 import ld6, LD6Rules, LD6Procedural, PUBLIC, OBSERVATION, actions, channel, seat, phase, features
tree = ld6()                 # generic_neural_tree.Tree: materialized histories (352,945)
tree.data                    # (children, owners, info, chance, payoff, seq, reps, parents, counts, seats, width)
tree.groups                  # (observation, channel) per information set; tree.counts, tree.seats
proc = LD6Procedural()       # negamix_implicit.ImplicitGame over LD6Rules (depth-first, no stored histories)
proc.indices[(obs, ch)]      # procedural row; same order as tree.groups
PUBLIC[obs]                  # public action tuple; claims 1..6 and accept 0
OBSERVATION[public]          # its observation index
actions(public)              # slot labels; claim values, or ('doubt', 'accept') / ('doubt',)
channel(rolls)               # base-6 index of an own roll tuple (values 1..6)

from ld6_public import LD6Public    # public-only adapter for the policy-only closed loop
game = LD6Public()           # .tree .game .features .tokens .legal .seat .channels(216) .width(6)
game.dense(p); game.rows(d)  # (infosets x 6) <-> (95 x 216 x 6) policy rows

import ld6_reference as ref         # independent of all of the above
g, A, x, y, summary = ref.reference()   # enumeration, sparse A, LP realization plans, summary dict
ref.security(g, A, x, y)     # (BR0, BR1, half-NashConv) for realization plans x, y
ref.behavioural(g.seats[s], x); ref.realization(g.seats[s], rows)
from ld6_verify import reference_rows, to_generic, from_generic   # key <-> generic-row bridges
from four_quadrant_cfr import materialized, procedural, exploit   # 'ld6' accepted
from closed_loop_cfr import ClosedLoop, Experiment                # Experiment('ld6', seed, 'sparse', 128, adam='persistent')
from ld6_q4_windows import window                                 # bitwise Q3/Q4 operation-level window
```

- **Sequence keys.** In the reference, `g.seats[s].keys` maps (seat, 'claim' | 'respond', claims, own rolls) to an information-set index. Its sequences are `first[i] + slot`, and sequence 0 is the empty sequence.
- **Bridging the reference.** `reference_rows(tree, g)` returns the generic row of each reference information set. It also asserts that slot labels agree.
- **Policy profiles.** A behavioural profile is a `(3240, 6)` array in `tree.groups` order. `generic_neural_tree.best_responses(p, tree.data)` returns the per-seat best-response values, and `exploit` returns half-NashConv in native units.
- **Q2 traversal.** `four_quadrant_cfr.procedural_round` is the Q2 traversal. `closed_loop_graph.ProceduralBackend('ld6', chart).best_responses(p)` is the matched procedural evaluator.

## Verification

`training/ld6_reference.py` re-derives LD6 from the written rules. It does not use the tree adapters or the CFR arrays. It enumerates histories with keys (seat, 'claim'/'respond', claims, own rolls) and allocates sequences, asserting a unique own parent sequence. It then builds the sparse E, F and A matrices and solves both sequence-form LPs with SciPy HiGHS, with primal and dual feasibility tolerances of 1e-9. Behavioural rows come from realization ratios, using a uniform row where the parent realization is zero. The best response traverses own information sets in reverse allocation order.

`training/ld6_verify.py` writes `results/ld6-four-quadrant/verification.json`. It maps every reference key to its generic row, asserting that seat and action labels agree slot by slot and that the map is a bijection. It compares best responses and the root value, and checks procedural discovery against the materialized tree.

| Quantity | Reference (doc) | Materialized tree | Independent enumeration | Pass |
|---|---:|---:|---:|:-:|
| Roll nodes | 16,807 | 16,807 | 16,807 | ✓ |
| Claim nodes | 100,842 | 100,842 | 100,842 | ✓ |
| Response nodes | 117,648 | 117,648 | 117,648 | ✓ |
| Terminal nodes | 117,648 | 117,648 | 117,648 | ✓ |
| Total histories | 352,945 | 352,945 | 352,945 | ✓ |
| Information sets P0 / P1 | 2,292 / 948 | 2,292 / 948 | 2,292 / 948 | ✓ |
| Sequences P0 / P1 (incl. empty) | 3,139 / 1,290 | 3,139 / 1,290 | 3,139 / 1,290 | ✓ |
| Sparse payoff nonzeros | 117,648 | – | 117,648 | ✓ |
| LP value P0 / P1 | 0.36666666666666664 / −0.3666666666666666 | – | 0.36666666666666664 / −0.3666666666666667 | ✓ |
| Independent BR P0 / P1 | 0.36666666666666664 / −0.36666666666666664 | – | 0.3666666666666668 / −0.36666666666666664 | ✓ |
| Half-NashConv | 0.0 | – | 8.3e-17 | ✓ |
| Max flow residual P0 / P1 | 5.6e-17 / 2.2e-16 | – | 1.1e-16 / 8.9e-16 | ✓ |
| Construction + LP + BR time | 0.412 s | – | 0.66 s | – |

Best-response agreement: the independent evaluator against the repository's `best_responses`, `exploit` and `evaluate` root value.

| Profile | Half-NashConv | max \|BR difference\| | \|exploit difference\| | \|root value difference\| |
|---|---:|---:|---:|---:|
| LP equilibrium (zero-parent rows uniform) | 8.3e-17 | 0 | 0 | 5.6e-17 |
| Uniform | 0.61343 | 5.6e-17 | 0 | 1.1e-16 |
| Random 0 / 1 / 2 | 0.67852 / 0.66118 / 0.58361 | ≤ 1.1e-16 | 0 | ≤ 5.6e-17 |
| Random, peaked (u^8) | 0.70465 | 5.6e-17 | 0 | 2.8e-17 |

`training/test_ld6.py` covers the following, all passing:

- the counts above;
- legal actions and forced one-action sets;
- six 1/6 chance children per roll node, summing to 1;
- terminal utilities in {±1} and zero elsewhere;
- the expected terminal mass against the independent A;
- explicit hand-played histories, including that the responder's key excludes the claimant's roll;
- the LP value and half-NashConv to 1e-9;
- best-response agreement to 1e-12;
- procedural discovery: identical keys, counts, seats, parent sequences and per-information-set history occurrences, in the same order;
- two-round bitwise Q1/Q2 parity for CFR+ and predictive DCFR+.

`compile_tree` and `ImplicitGame` additionally validate perfect recall and action-set consistency at every visit.

## Q1 materialized tabular (`results/ld6-four-quadrant/q1-*`)

- **Topology and memory.** The contiguous topology arrays occupy 39,711,280 bytes and the public features 5,320 bytes. The four strategic arrays (3,240 × 6 FP64) occupy 622,080 bytes.
- **Rounds and evaluation.** Each round makes four strategic history passes. After each round, a complete two-seat exact best response of the realization average runs: one forward pass and two terminal scans.
- **Timing columns.**
  - *Wall* includes the tree build (6.6 s, under load) and JIT warmup (2.7 s).
  - *Warm* is the time after warmup, split into training and evaluation.
  - *Visits* are history passes × 352,945.
- **Memory.** Peak RSS was 627 MiB (657,907,712 B) for predictive DCFR+ and 625 MiB for CFR+, flat across crossings. This is the whole process, including imports and JIT.

| Threshold (native) | PDCFR+ rounds | wall s | warm s (train / eval) | train / eval history visits | CFR+ rounds | CFR+ warm s (train / eval) |
|---|---:|---:|---:|---:|---:|---:|
| 1e-2 | 13 | 9.48 | 0.117 (0.071 / 0.046) | 18.4 M / 14.8 M | 29 | 0.26 (0.16 / 0.10) |
| 1e-3 | 47 | 9.76 | 0.398 (0.239 / 0.152) | 66.4 M / 50.8 M | 102 | 0.84 (0.51 / 0.33) |
| 1e-4 | 56 | 9.84 | 0.482 (0.285 / 0.183) | 79.1 M / 60.4 M | 563 | 4.39 (2.71 / 1.68) |
| 1e-5 | 81 | 10.08 | 0.718 (0.428 / 0.269) | 114.4 M / 86.8 M | 10,606 | 79.9 (49.1 / 30.8) |
| 1e-6 | 132 | 10.49 | 1.131 (0.680 / 0.424) | 186.4 M / 140.8 M | **censored** (65,536 cap, final 3.98e-6) | 479.9 (295.5 / 184.3) at cap |

- **Curves.** `curve.npz` in each Q1 directory holds the deployed exploitability after every round: 133 values for PDCFR+ and 65,537 for CFR+. They come from a deterministic rerun whose milestones, power-of-two trace and final arrays are identical to the archived runs. `q1-convergence.png` plots both curves.
- **Round cost.** One exact Q1 round costs 4.7 ms (median of 64; `scale.json`) and one exact evaluation 2.7 ms.
- **Value bracket.** At the 1e-6 crossing, the predictive DCFR+ average has security values BR0 = 0.3666679 and −BR1 = 0.3666659. That interval contains 11/30.
- **Caps.** The predictive run was capped at 65,536 rounds or 3,600 s after warmup and stopped once all thresholds were crossed. The CFR+ control used the same cap and reached the iteration limit after 480 s.

## Q1–Q2 parity (`results/ld6-four-quadrant/parity-*`)

`four_quadrant_cfr.parity` advances the materialized kernel and `procedural_round` from identical uniform starts:

- Q2 uses reverse depth-first sibling order for CFV additions, slot-order local reduction, and absolute-chance-ratio probabilities.
- Own realization reach comes from the unique parent sequence.

| Optimizer | Rounds | Checked rounds | current / regret / average / innovation | BR seat values | Q1 s | Q2 s |
|---|---:|---|---|---|---:|---:|
| PDCFR+ | 132 | 1, 2, 17, 64, 132 | bitwise equal (max error 0.0) | bitwise equal | 3.99 (incl. JIT) | 312.4 |
| CFR+ | 64 | 1, 2, 17, 64 | bitwise equal (max error 0.0) | bitwise equal | 2.63 (incl. JIT) | 146.9 |

Q2 generates 705,888 edges per round (two full depth-first passes), about 2.3 s per round in pure Python. No tolerance is needed: the arithmetic-order conventions of PR #63 carry over to LD6 unchanged.

## Public adapter for the neural quadrants (`training/ld6_public.py`)

`LD6Public` supplies the fields that the policy-only closed loop reads from `Benchmark`. The construction of `Benchmark` assumes a root deal, so LD6 cannot use it.

- **What it provides.** `tree`, `game` (groups, counts, seats), `features`, `tokens`, `legal`, `seat`, `channels = 216`, `width = 6`, `row_obs` and `row_rank` (the observation and channel of each information set), `dense` and `rows`.
- **Features.** These copy `Benchmark.encode`. For each of the 95 public states and each perspective seat, one bag holds a public-path token, a perspective token, and one token per nonzero public bit (the phase and the announced claim values). That gives 208 vocabulary entries. No roll, own or opponent, enters any bag; `test_ld6_neural` checks every bag against its public state.
- **Policy rows.** The policy head scores (public state, own-roll channel). Channels beyond 6^m at a public state are never read.
- **Network size.** Each network has 174,736 FP64 parameters:
  - transform 208 × 256 plus 256 bias;
  - dense layers 512→64 and 64→64;
  - a policy head of 64 → 216 × 6.
- **`valid_deals` placeholder.** The 'P' variant never reads `PublicFeatures.valid_deals`, which masks belief heads only. The adapter stores an empty (95, 0) placeholder rather than a meaningless padded 216 × 216 joint-deal mask.
- **Registration.** `closed_loop_graph.MaterializedBackend('ld6')` uses `LD6Public`. `ProceduralBackend` builds its graph with `four_quadrant_cfr.procedural`, which returns `LD6Procedural` for LD6 and the previous classes for the other games. `closed_loop_cfr.py --game` accepts `EXACT_GAMES`. `GAMES` and the six-game suites are unchanged.
- **Named checkpoints.** `closed_loop_cfr.py --keep-at FIT ...` additionally keeps named boundary checkpoints. This option is additive.

## Q3 materialized policy-only closed loop (`results/ld6-four-quadrant/q3`)

```bash
python training/closed_loop_cfr.py --game ld6 --seed $seed --mode sparse --steps 128 --fits 8192 \
  --adam persistent --snapshot-every 64 --keep-at 512 2048 --output results/ld6-four-quadrant/q3/ld6-$seed
```

- **What is recorded.** Every fit records the native exploitability of the current network, the deployed network, the exact proposal and the exact realization average. It also records the TV fields, work counters, timings and RSS.
- **Gates.** "First crossing" is the first fit with deployed exploitability below the threshold. "Sustained" is the first fit that ends a run of 32 consecutive fits below it, the gate of `quadrant_matrix.gate`.
- **Wall clock.** The wall clock is the run's cumulative elapsed time, split into fitting, exact traversal and exact evaluation. The rest is the network readouts and setup.
- **Interruptions.** The runs were interrupted twice and resumed from their last 64-fit boundary checkpoint: once to lower the cap from 12,288 to 8,192 fits, and once by a container restart. The 47 and 44 recomputed fits matched the interrupted traces in every deterministic field: exploitabilities, TV, Adam steps and pass counters. Discarded partial work is not counted in the elapsed time.

| Seed | Threshold | First crossing: rounds / fits / Adam steps | Wall s (fit / traversal / eval) | Training history visits | Sustained (32 fits): rounds / fits / wall s |
|---|---|---:|---:|---:|---:|
| 0 | 1e-2 | 799 / 47 / 12,032 | 63.6 (46.4 / 6.9 / 4.7) | 1.13e9 | 1,326 / 78 / 126.6 |
| 0 | 1e-3 | 1,394 / 82 / 20,992 | 131.8 (92.7 / 18.2 / 7.0) | 1.97e9 | 1,921 / 113 / 173.0 |
| 0 | 1e-4 | 3,128 / 184 / 47,104 | 252.3 (200.4 / 28.0 / 9.5) | 4.42e9 | 3,723 / 219 / 291.3 |
| 0 | 1e-5 | 4,777 / 281 / 71,936 | 360.2 (297.0 / 36.3 / 11.7) | 6.74e9 | 5,933 / 349 / 482.2 |
| 0 | 1e-6 | **censored** (minimum deployed 4.79e-6 in 8,192 fits) | – | – | – |
| 42 | 1e-2 | 1,037 / 61 / 15,616 | 86.9 (67.6 / 8.7 / 5.2) | 1.46e9 | 1,564 / 92 / 143.8 |
| 42 | 1e-3 | 1,632 / 96 / 24,576 | 149.0 (109.2 / 19.3 / 7.5) | 2.30e9 | 2,159 / 127 / 189.4 |
| 42 | 1e-4 | 2,584 / 152 / 38,912 | 218.0 (170.6 / 24.9 / 8.9) | 3.65e9 | 3,111 / 183 / 248.6 |
| 42 | 1e-5 | 95,744 / 5,632 / 1,441,792 | 6,011 (5,311 / 518 / 127) | 1.35e11 | 100,164 / 5,892 / 6,290.8 |
| 42 | 1e-6 | **censored** (minimum deployed 5.86e-6 in 8,192 fits) | – | – | – |

At the cap (fit 8,192, round 139,264):

| Seed | Deployed | Current net | Exact proposal | Exact average | Deployed vs. average max row TV | Worst deployed, last 32 fits | Best sustained threshold |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 4.80e-6 | 1.43e-5 | 3.89e-8 | 2.51e-9 | 2.96e-4 | 5.33e-6 | 1e-5 (1e-6 censored) |
| 42 | 5.93e-6 | 1.41e-5 | 2.76e-6 | 4.51e-9 | 8.46e-4 | 6.36e-6 | 1e-5 (1e-6 censored) |

- **Totals per seed.**
  - 2,097,152 Adam steps.
  - 557,056 training history passes, or 1.97e11 history visits.
  - 98,316 evaluation passes, or 3.47e10 visits.
- **Wall clock.**
  - Seed 0: 9,295 s, of which 8,261 s fitting, 784 s traversal and 180 s evaluation.
  - Seed 42: 8,820 s, of which 7,781 s fitting, 786 s traversal and 181 s evaluation.
- **Per fit.** About 1.0 s fitting, 0.096 s traversal and 0.022 s evaluation, on the shared host.
- **Memory.** Peak RSS was 688 MB.
- **Interpretation.** The exact strategic scaffold keeps converging. The exact realization average is at about 3e-9 throughout the last part of both runs. The deployed policy-only network stays at about 5e-6, held there by fitting error: the worst-row TV against its target stays at 3e-4 to 8e-4. The same pattern of fitting-limited deployment appeared in PR #63's endurance runs. No recipe change was made.

## Q4 bounded topology-parity windows (`results/ld6-four-quadrant/q4-windows`)

Q4 here is a parity study, not a convergence run. `training/ld6_q4_windows.py` starts the materialized and procedural backends from one state. That state is either the seeded random initialization or a Q3 boundary checkpoint, restored into the procedural backend through the existing `ClosedLoop.restore(..., switch_topology=True)` path. Both then advance 16 fits.

The tool compares SHA-256 digests at every operation:

- **Each seat update.** The root value; the pooled action CFVs, which carry the opponent and chance reach masses; the own-reach-weighted policy, which carries the own realization masses; and the current, regret, average and innovation arrays.
- **Each fit's policy targets.** The exact target and the encoded scores.
- **Each Adam step.** The loss residual and gradients; then the Adam moments, step counters and all weights.

After each fit it compares every evaluator output and TV field exactly. At the end it compares the strategic arrays, both networks and both persistent Adam objects per network. `test_ld6_neural` covers the cross-topology restore and an operation-level window.

| Seed | Start | Rounds | Seat updates / targets / gradient steps / Adam steps compared | Mismatches | Evaluator rows differing | Final state / nets / Adam | Q3 side = long Q3 trace | Q4 s per fit | Deployed during window |
|---|---|---|---|---:|---:|---|---|---:|---|
| 0 | random init (fit 0) | 0–272 | 544 / 32 / 4,096 / 4,096 | 0 | 0 | bitwise | 16 / 16 rows identical | 36.2 | 0.59 → 0.15 |
| 0 | fit 512 | 8,704–8,976 | 544 / 32 / 4,096 / 4,096 | 0 | 0 | bitwise | 16 / 16 rows identical | 36.0 | 5.4e-6 to 6.9e-6 |
| 0 | fit 8,192 (final) | 139,264–139,536 | 544 / 32 / 4,096 / 4,096 | 0 | 0 | bitwise | beyond the run | 35.3 | 4.8e-6 to 5.2e-6 |
| 42 | random init (fit 0) | 0–272 | 544 / 32 / 4,096 / 4,096 | 0 | 0 | bitwise | 16 / 16 rows identical | 36.3 | 0.58 → 0.097 |
| 42 | fit 512 | 8,704–8,976 | 544 / 32 / 4,096 / 4,096 | 0 | 0 | bitwise | 16 / 16 rows identical | 36.0 | 5.8e-5 to 6.5e-5 |
| 42 | fit 8,192 (final) | 139,264–139,536 | 544 / 32 / 4,096 / 4,096 | 0 | 0 | bitwise | beyond the run | 35.8 | 5.8e-6 to 6.4e-6 |

- **No tolerance is needed.** The Q4 traversal is the unoptimized pure-Python procedural recursion.
- **Q4 cost.** Each fit makes 17 rounds × 705,888 generated edges plus four procedural exact evaluations, about 36 s per fit. The window driver's Q3 side, which also hashes every array, costs about 2.2 s per fit.
- **Projected full Q4 run.** Matching the 8,192-fit Q3 run would take about 8,192 × 36 s ≈ 82 h, against 2.5 h for Q3. That full run was not attempted.
- **Next step.** A compiled-versus-compiled comparison of procedural and materialized traversal is a later engineering milestone.

## Scale against KP13 and Leduc (`results/ld6-four-quadrant/scale.json`, `q3-summary.json`)

All three games use predictive DCFR+ on the same host. That host is a shared 4-core machine at a load average of about 4 from other jobs, so absolute times are indicative. Q1 per-round values are medians of 64 rounds after JIT; Q2 values are medians of 4 rounds.

| Game | Histories | Info sets | Public obs. | Topology bytes | Strategic bytes | Q1 build s | Q1 round ms | Q1 eval ms | Q2 round s | Q2 edges / round | PDCFR+ Q1 rounds to 1e-6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KP13 | 1,405 | 52 | 4 | 1,846,272 | 3,328 | 0.008 | 0.021 | 0.015 | 0.0094 | 2,808 | 64 (#62) |
| Leduc | 1,936 | 288 | 96 | 279,424 | 27,648 | 0.025 | 0.048 | 0.042 | 0.0124 | 3,870 | 10,837 (BB/hand; PR #60) |
| LD6 | 352,945 | 3,240 | 95 | 39,711,280 | 622,080 | 4.4 | 4.7 | 2.7 | 2.25 | 705,888 | 132 |

KP13's topology is large for its size because its root has 156 chance children, which sets the width of the children array.

**Neural Q3 versus the PR #63 archives.** The KP13 and Leduc rows come from `results/four-quadrant-completion/q3-persistent`. Those runs used the same recipe but stopped at 128 fits (2,176 rounds). Leduc is measured in BB/hand, so 1e-3 there is 1 mBB/hand. Cells give seed 0 / seed 42. Thresholds not reached within an archive's 2,176 rounds are marked as not reached.

| Game | Sustained 1e-2: rounds (wall s) | Sustained 1e-3: rounds (wall s) | Sustained 1e-4: rounds (wall s) | Fit / traversal / eval s per fit | Parameters per net | Strategic bytes | Topology bytes | Both nets' parameter bytes | Peak RSS |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| KP13 | 663 (19.0) / 680 (17.7) | 1,020 (25.9) / 1,088 (23.9) | 1,173 (28.8) / 1,377 (28.1) | 0.32 / 0.016 / 0.031 | 44,058 | 3,328 | 1,845,440 | 704,928 | 545 MB |
| Leduc | 1,054 (45.8) / 918 (38.1) | 1,768 (73.1) / 1,717 (65.8) | not reached / not reached | 0.63 / 0.015 / 0.029 | 102,857 | 27,648 | 274,816 | 1,645,712 | 551 MB |
| LD6 | 1,326 (126.6) / 1,564 (143.8) | 1,921 (173.0) / 2,159 (189.4) | 3,723 (291.3) / 3,111 (248.6) | 0.98 / 0.096 / 0.022 | 174,736 | 622,080 | 39,659,440 | 2,795,776 | 688 MB |

- **Rounds are similar across games.** LD6 needs about the same number of rounds and fits as KP13 and Leduc to reach the same native thresholds. Its wall clock is 3–7 times higher, mostly in fitting: the policy head has 1,296 outputs.
- **Exact traversal is a small share.** It is about 10% of LD6's per-fit cost, against about 2–5% for the smaller games.
- **Memory.** Peak RSS is the whole process, including Python, Torch, Numba and the 40 MB topology. Strategic memory is the four tabular arrays. Network memory is the parameters of the two FP64 networks; the persistent Adam moments add twice that again.
- **Topology bytes.** These are the history arrays only. The scale table above also counts the information-set groups.

## Reproduction

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=training
out=results/ld6-four-quadrant
python training/ld6_reference.py                               # LP and independent BR summary
python training/ld6_verify.py --output $out/verification.json
python training/four_quadrant_cfr.py tabular --game ld6 --method pdcfr+ --iterations 65536 --max-seconds 3600 --output $out/q1-pdcfr+
python training/four_quadrant_cfr.py tabular --game ld6 --method cfr+ --iterations 65536 --max-seconds 3600 --output $out/q1-cfr+
python training/four_quadrant_cfr.py parity --game ld6 --method pdcfr+ --iterations 132 --output $out/parity-pdcfr+
python training/four_quadrant_cfr.py parity --game ld6 --method cfr+ --iterations 64 --output $out/parity-cfr+
python training/ld6_scale.py --output $out/scale.json
python training/plot_ld6_q1.py $out
for seed in 0 42; do
  python training/closed_loop_cfr.py --game ld6 --seed $seed --mode sparse --steps 128 --fits 8192 --adam persistent \
    --snapshot-every 64 --keep-at 512 2048 --output $out/q3/ld6-$seed
  python training/ld6_q4_windows.py --seed $seed --fits 16 --output $out/q4-windows/ld6-$seed-fit0.json
  python training/ld6_q4_windows.py --seed $seed --fits 16 --warm $out/q3/ld6-$seed/checkpoint-512.pt.gz --output $out/q4-windows/ld6-$seed-fit512.json
  python training/ld6_q4_windows.py --seed $seed --fits 16 --warm $out/q3/ld6-$seed/checkpoint.pt.gz --output $out/q4-windows/ld6-$seed-fit8192.json
done
gzip -k $out/q3/ld6-*/trace.jsonl
python training/ld6_neural_report.py --output $out/q3-summary.json
python training/ld6_neural_report.py --windows $out/q4-windows --output $out/q4-windows-summary.json
cd training && python -m unittest test_ld6 test_ld6_neural test_four_quadrant test_closed_loop_cfr test_quadrant_matrix test_cfr_optimizer test_persistent_fit
```

The Q3 directories hold `trace.jsonl.gz` (one row per fit), the final `checkpoint.pt.gz`, and `checkpoint-512.pt.gz` and `checkpoint-2048.pt.gz`. Each checkpoint stores the strategic arrays, both networks and both persistent Adam objects per network, and resumes bitwise with `--resume`. Each Q1 directory additionally holds `curve.npz`, the deployed exploitability after every round. Its last CFR+ entry is the censored endpoint, 3.978109e-6 at round 65,536.

Each `q1-*` directory holds `run.json`, which contains the milestones, power-of-two trace, byte counts and timing split. It also holds one `.npz` per crossed threshold and `final.npz`. Each checkpoint stores the current, regret, average and innovation arrays, the deployed policy, the (observation, channel) groups, the counts and the seats. Its iteration is the resume clock.

Boost Software License 1.0.
