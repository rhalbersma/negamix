# LD6 in the exact quadrants (Q1 and Q2)

Step 1 of adding perfect-recall six-sided Liar Die (LD6, [rules and reference](ld6-perfect-recall.md)) as the seventh four-quadrant benchmark. The game is implemented through the repository's generic interfaces, cross-checked against an independent enumeration and sequence-form LP, and run in the exact tabular quadrants with predictive DCFR+ (and CFR+ as a control). Nothing is sampled, pruned, cut off or abstracted. No neural code is touched.

## Result

- **All reference counts reproduce exactly**, in both the materialized tree and the independent enumeration: 352,945 histories, 3,240 information sets, 3,139 / 1,290 sequences.
- **The independent LP gives 0.36666666666666664 for player 0**, which matches 11/30 within 1e-16. Its half-NashConv is 8.3e-17.
- **The repository's `best_responses` and `exploit` agree with the independent best response** to within 1.1e-16 on six profiles: the LP equilibrium, uniform, and four random profiles.
- **Q1 predictive DCFR+ crosses every threshold through 1e-6 in 132 rounds.** That took 1.13 s after warmup and 10.5 s wall clock, including a 4.4–6.6 s tree build. CFR+ needs 10,606 rounds for 1e-5 and is **censored at 1e-6**: its round-65,536 cap ended at 3.98e-6.
- **Q1 and Q2 are bitwise identical**, using the PR #63 arithmetic order without changes. The four strategic arrays and both best-response seat values match at rounds 1, 2, 17, 64 and 132 for predictive DCFR+, and at rounds 1, 2, 17 and 64 for CFR+. Round 132 is the 1e-6 crossing.
- **LD6 is about 180 times larger than Leduc in histories**, and an exact Q1 round takes about 100 times longer.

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

## Scale against KP13 and Leduc (`results/ld6-four-quadrant/scale.json`)

All three games use predictive DCFR+ on the same host. That host is a shared 4-core machine at a load average of about 4 from other jobs, so absolute times are indicative. Q1 per-round values are medians of 64 rounds after JIT; Q2 values are medians of 4 rounds.

| Game | Histories | Info sets | Public obs. | Topology bytes | Strategic bytes | Q1 build s | Q1 round ms | Q1 eval ms | Q2 round s | Q2 edges / round | PDCFR+ Q1 rounds to 1e-6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KP13 | 1,405 | 52 | 4 | 1,846,272 | 3,328 | 0.008 | 0.021 | 0.015 | 0.0094 | 2,808 | 64 (#62) |
| Leduc | 1,936 | 288 | 96 | 279,424 | 27,648 | 0.025 | 0.048 | 0.042 | 0.0124 | 3,870 | 10,837 (BB/hand; PR #60) |
| LD6 | 352,945 | 3,240 | 95 | 39,711,280 | 622,080 | 4.4 | 4.7 | 2.7 | 2.25 | 705,888 | 132 |

KP13's topology is large for its size because its root has 156 chance children, which sets the width of the children array.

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
cd training && python -m unittest test_ld6 test_four_quadrant test_closed_loop_cfr test_quadrant_matrix test_cfr_optimizer
```

Each `q1-*` directory holds `run.json`, which contains the milestones, power-of-two trace, byte counts and timing split. It also holds one `.npz` per crossed threshold and `final.npz`. Each checkpoint stores the current, regret, average and innovation arrays, the deployed policy, the (observation, channel) groups, the counts and the seats. Its iteration is the resume clock.

Boost Software License 1.0.
