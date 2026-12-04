<!-- SPDX-License-Identifier: BSL-1.0 -->
# S10d′.1: Brown-style negative-regret retention, representation only

**Base:** `4ffdf2b`, #105's certified pin (the one H1/#112 used).
* Its `optimizer.hpp` and `safeguarded_optimizer.hpp` are byte-identical to #105's head.
* The certified results therefore stay reproducible on the unchanged control path.
* This stage is independent of S9 (#117/#118). #88 is unchanged.

**Scope**
* This stage changes only the representation. Pruning is **not** implemented: there are no windows, catch-up,
  deadlines or skip logic.
* The retained negative regret is carried and checkpointed. **It is never used for play in this stage.**

**Read with:** `docs/c5-predictive-regret-pruning.md` (C5, `d07e319`), §1–2, §5, §6, §8, §9 and §11.

## 1. The construction

The representation is Brown & Sandholm 2015, §4.2, generalized in C5 Theorem 1. The stored regret R̃ evolves as:

| Condition | Update |
|---|---|
| R̃ > 0 | R̃ ← d·R̃ + g |
| R̃ ≤ 0 and g > 0 | R̃ ← g (Brown's reset) |
| otherwise | R̃ ← ν·R̃ + g |

Here d is the control's discount of positive regret: 1 for CFR+, and (t−1)^α/((t−1)^α+1) for DCFR+ and PDCFR+.

* ν = 1 is pure Brown retention; ν = ½ is discounted retention. ν is a runtime parameter (`Retention{nu}`).
* Play reads only Q = [R̃]₊ (numba's select, so every zero is +0). This covers:
  * the policy;
  * the #88 prediction Z = [d_t Q + g]₊, or [d_t Q + ½d_t g]₊ for the half rule;
  * the uniform fallback;
  * the guard's candidates and its monotone fallback.

**Theorem 1 (C5 §2) holds in floating point.**
1. If R̃ > 0, then R̃ = Q, and both representations compute the same fl(d·R̃ + g).
2. If R̃ ≤ 0 < g, then Q = +0, and fl(d·0 + g) = g.
3. Otherwise ν R̃ + g ≤ 0, and both sides clip to +0.

Rounding is monotone, so a sum of non-positive terms stays non-positive.

**Corollary 1** says every other quantity depends on regret only through Q. The quantities are:
* policies and predictions;
* averages and clocks;
* the guard's realized improvement, its acceptances and its fallbacks.

So C reproduces A's entire unpruned trajectory bitwise. The finite-value assumption matters: a NaN regret clips to 0 in
A but is retained in C. No NaN arises in any run here.

## 2. Implementation: new code beside an untouched control

| File | Content |
|---|---|
| `cpp/include/negamix/retained_optimizer.hpp` | `RetainedView` (a distinct type: a signed array cannot reach the clipped control by accident); `retain` (one Theorem 1 step); `apply_seat_retained`; `round_retained` / `advance_retained` (for both topologies); `advance_safeguarded_retained`; `RetainedSnapshot`; the A↔C conversions; a census |
| `cpp/include/negamix/retained_mia.hpp` | `mia::advance_retained`, all six Mia modes |
| `cpp/python/retained.cpp` | `negamix_cpp.retained`: `apply_seat` / `control_apply_seat` on caller-supplied feedback (LP13), `mia_advance`, `clipped` / `from_clipped` |
| `cpp/python/module.cpp` | two **new** `Game` methods, `advance_retained` and `advance_guarded_retained`; the existing methods are unchanged |
| `training/retained_checkpoint.py` | the tagged retained checkpoint format and the explicit A→C conversion |
| `cpp/tests/test_retained.cpp`, `training/test_retained.py` | the parity, rollback and checkpoint fixtures |
| `cpp/bench/bench_retained.cpp` | the ABBA overhead benchmark |

How the control's code is reused:
* The retained guard path calls the control's `select_prediction`, `predict_row` (on a width-sized row of [R̃]₊),
  `realization_from_sequences` and the backends' traversals, all unchanged.
* `mia::advance_retained` is `mia::advance` with only two changes: the two regret updates follow Theorem 1, and
  `predict` receives [R̃]₊.

The control is untouched: `git diff 4ffdf2b -- cpp/include/negamix/optimizer.hpp cpp/include/negamix/safeguarded_optimizer.hpp
cpp/include/negamix/mia.hpp cpp/python/mia.cpp` is empty.

**Storage choice: signed storage replaces clipped storage.** The regret array holds R̃; there is no second array.
* *Why:* Q is a pure function of R̃, so a second array would only duplicate information. It would cost one more
  rows × width × 8 bytes (+25% of the strategic state) and would add a consistency invariant to maintain.
* *Cost:* every reader of regret must clip. That is why the type is distinct (`RetainedView`), and why the checkpoint
  key differs (§5).

## 3. Mapping to C5's optimizers on this base

| C5 term | On this base | Evidence |
|---|---|---|
| CFR+ | `cfr+`, `Schedule<0>`; Mia mode 0 | `optimizer.hpp` `apply_seat`, Kind 0: d = 1, r = [r + g]₊ |
| PDCFR+ (#88, with Z) | `pdcfr+`, `Schedule<3>`; Mia mode 2 | Kind 3: r = [d_{t−1} r + g]₊, p ∝ [d_t r + g]₊, t⁵ average fade |
| — (half prediction) | `h-pdcfr+`, `Schedule<4>`; Mia mode 3 | p ∝ [d_t r + ½ d_t g]₊ |
| **R-PDCFR+** | **`b-pdcfr+` and `bh-pdcfr+`**, `advance_safeguarded`; **Mia modes 4 (`b`) and 5 (`bh`)** | see below |
| DCFR (signed; mechanism B) | `dcfr`, Kind 1 | not a retention target: it already stores signed regret. Rejected by the retained API |
| — | `dcfr+`, Kind 2; Mia mode 1 | also clipped with d = (t−1)^1.5/((t−1)^1.5+1); retained and checked as an extra |

**Why b-/bh-pdcfr+ are C5's R-PDCFR+.** C5 §5 defines R-PDCFR+ as PDCFR+ with a realized-improvement guard, an optimizer
inequality Σ w r ≥ 0 with seat-faced accumulation, whose fallbacks are transactional. In `safeguarded_optimizer.hpp`
(`advance_safeguarded`), each round does the following:
1. Seat 0 is updated. Its candidate x_{t+1} is the PDCFR+ prediction: rule `full` for b-, `half` for bh-.
2. `realization_from_sequences` gives the candidate's sequence weights w(x_{t+1}).
3. The improvement is Σ_{seat-0 rows, a} w(x_{t+1})(I,a) · g_t(I,a), with g_t = q − ⟨x_t, q⟩ (the `innovation`
   array). This is the realized gain of the candidate against the seat-1 policy faced at t.
4. `select_prediction` accepts a rule when fade_t · account + improvement ≥ 0, where fade_t = ((t−1)/t)⁵ is the
   average clock's fade. It tries the preferred rule, then the other, then the monotone multiplier
   (`monotone_multiplier`). The monotone fallback raises only on a deficit beyond 64ε·magnitude, and otherwise
   clamps it to 0.
5. Seat 1 is updated against the accepted candidate (`evaluate_candidate`).

The schedules are selected by name:
* in `module.cpp` `advance_guarded`, by schedule name: `b-pdcfr+` / `bh-pdcfr+`;
* in `calibration_native_teacher.py`, `SCHEDULES = {'pdcfr+', 'b': 'b-pdcfr+', 'bh': 'bh-pdcfr+'}`.

Mia's `advance` has the same guard on the roller (`guarded = mode >= 4`): the occupation flux of the proposal × the
roller gains, fade · account, then preferred, other, and the per-row protection multiplier, with the same clamp. In
both engines the guard acts on seat 0 (the roller in Mia) only.

## 4. Parity (bitwise `==`, every round)

The oracle is the unmodified control A. In every case, A and C run side by side, each traversing its own policy. After
every round (every DAG step for Mia) the comparison covers:
* current and predictive policies;
* [R̃]₊ against Q;
* average accumulators;
* innovations (the gains entering Z);
* zero-mass (uniform-fallback) rows, recomputed independently from each representation;
* clocks.

For R-PDCFR+ it also covers:
* the budget account (bitwise);
* clocks and mode;
* per-rule acceptances (full / half / monotone);
* the work counters: attempts per rule, interventions, candidate rows.

For Mia it also covers the guard choices, clamps, maximum deficit, backed-up values and continuations of all 61 keys.

**Result: the sign of zero never differed (0 cases), and nothing else differed.**

| Optimizer | MP | RPS | RPS* | KP3 | KP13 | LP3 | LP13 | LD6 | Mia |
|---|---|---|---|---|---|---|---|---|---|
| CFR+ | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| PDCFR+ (Z) | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |
| R-PDCFR+ `b` | PASS | PASS | PASS | PASS | PASS | PASS | N/A¹ | PASS | PASS |
| R-PDCFR+ `bh` | PASS | PASS | PASS | PASS | PASS | PASS | N/A¹ | PASS | PASS |
| h-PDCFR+ (extra) | PASS | PASS | PASS | PASS | PASS | PASS | PASS² | PASS | PASS |
| DCFR+ (extra) | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS |

Every PASS holds for both ν = 1 and ν = ½.

¹ LP13 has no guarded engine on this base:
* the native registry has no LP13 rules (`registry.hpp`: pennies, rps, perturbed, kuhn, kuhn13, leduc, ld6);
* `advance_guarded` needs a native engine;
* the Python `cfr_optimizer` has no guard;
* `calibration_native_teacher` maps only `lp3` → `leduc`.

² `cfr_optimizer.SCHEDULES` has no h-pdcfr+, so this cell is checked against the C++ control kernel only. The other LP13
cells are checked against both the numba control (`cfr_optimizer.apply_seat`) and the C++ control kernel, on the same
numba traversal (`generic_neural_tree.forward/evaluate/realization`).

**How each game is constructed**
* *Native games:* `rules_named`. KP3 = `kuhn`, LP3 = `leduc`, topology materialized. LD6 is procedural.
* *LP13:* `four_quadrant_cfr.materialized('lp13')`, i.e. `generic_leduc_games.load_game` with 13 ranks: 5148 rows,
  width 3, 166,336 histories.
* *Mia:* `mia_autonomous.Learner(mode, 'depth-first')` over the 61-key DAG of `mia.states()`, with
  `mia_native.advance` (A) or `negamix_cpp.retained.mia_advance` (C) as the kernel. The C++ suite also covers a
  synthetic 3×6 Mia turn in all six modes.

**Lengths and starts**

| Games | Rounds |
|---|---|
| MP, RPS, RPS*, KP3 | 600 |
| KP13, LP3 | 300 |
| LD6 | 32 (about a minute in all) |
| LP13 | 200 |
| Mia | 300 DAG steps |

The native games use three starts:
* uniform;
* a random policy with exact zeros;
* "propose", where the same random proposal is written into both current policies before every second round, as the
  closed loop writes a neural proposal.

The random starts move the matrix games off their equilibrium. Proposals drive the guard off its preferred rule.

**The retained branches are exercised.** The C++ suite checks that each random-start run drops some regret below zero.
Per-run counts of drops, Brown resets and carried negatives are in `results/s10d/retention/`. For example, LP3 PDCFR+
from uniform has 4000 drops and 3728 resets in 300 rounds, and LP13 PDCFR+ has 72,199 drops and 67,485 resets in 200
rounds.

**The guard is exercised, but thinly.** In 36,384 guarded native rounds it intervened 14 times: 12 monotone fallbacks
and 2 accepted alternative rules (one per ν). All were in MP (random and proposal starts) and RPS (proposal start). It never intervened in KP3, KP13, LP3 or LD6, nor
on the Mia DAG (18,300 local guarded rounds per mode). This agrees with C5 §5, which saw no fallbacks in KP13 or
Leduc. The selector itself is the control's unchanged `select_prediction`, which `test_prediction_budget` drives
adversarially.

### Rollback (item 6; cf. F103, without pruning)

The C++ suite runs every native game with cfr+, pdcfr+, h-pdcfr+, b-pdcfr+ and bh-pdcfr+, for both ν and 120 rounds
(32 for LD6). Three runs go side by side:
* the control A;
* a retained run C that, every third round, snapshots (`RetainedSnapshot`: four arrays and the budget), writes a
  random proposal, advances one speculative round, rejects it and restores;
* a retained run C′ that never speculates.

After every committed round:
* C equals C′ bitwise in all four arrays, signed regret included, and in the budget;
* C equals A in the positive part.

The suite also checks that the rejected rounds really did change retained coordinates, which were then restored.

In Python, Mia (cfr+, pdcfr+, b, bh) and LP13 (cfr+, pdcfr+) run the same protocol, with a copy snapshot of the learner
state and of the arrays respectively.

**Result: EXACT in all cases.** A retained snapshot costs exactly as much as a control snapshot.

### Checkpoint round trip (item 7)

`training/retained_checkpoint.py` stores:
* the signed regret under the key `retained_regret`;
* a `representation` tag, ν, the schedule, the clocks and the guard budget.

It has **no** `regret` and no positional `arr_*` keys. A control loader therefore fails on it with a `KeyError` (tested)
instead of reading R̃ as Q. A retained checkpoint with a different ν or schedule is rejected: its negative history was
accumulated under another rule.

The tests run on the native games × {cfr+, pdcfr+, b-pdcfr+, bh-pdcfr+} × ν, on Mia × {cfr+, pdcfr+, b, bh} × ν, and on
LP13 × {cfr+, pdcfr+} × ν.

| Check | Result |
|---|---|
| save mid-run → load into a fresh engine → continue ≡ uninterrupted run (all arrays, signed regret, budget) | EXACT |
| retained negatives survive the round trip (counted and asserted > 0, e.g. LP3 260, LD6 849, Mia 18,466, LP13 4431) | EXACT |
| an old-format A checkpoint still loads in A unchanged and continues ≡ uninterrupted A | EXACT |
| an A checkpoint loaded into C | **rejected by default** (`ValueError`) |
| an A checkpoint loaded into C with `convert_clipped=True` (R̃ := Q) → continues ≡ A | EXACT; the negatives are lost, asserted min ≥ 0 |
| a retained Mia checkpoint (version `retained-1`) given to `mia_native.load` | rejected ("unsupported Mia checkpoint version") |

Two A layouts were tested:
* `np.savez(path, *state, account=…, rt=…, …)`, the pattern of `test_native_prediction_budget`;
* `four_quadrant_cfr.save`'s keys `current` / `regret` / `average` / `innovation`.

Mia uses `mia_native.save` / `load` (version 1).

**Conversion is explicit and truthful.** R̃ := Q is a valid retained state because Q ≥ 0 gives [R̃]₊ = Q at the restart.
Theorem 1's induction then runs from that point, so the continued trajectory is A's exactly. The conversion refuses any
negative or NaN entry, because such an entry cannot be clipped regret. The reverse export Q := [R̃]₊ is lossy.

## 5. Stepanov's Law of Useful Return: what the retained information is, and when it is valid

The control computes R̃'s negative part on every update and then discards it. Retention returns it to the caller at no
extra arithmetic. It is a **history statistic**: the signed, ν-discounted regret of the actual iterates against the
actual feedback since the last reset.

**Validity conditions (C5 §6).** The statistic is exact only while the game version it was accumulated on is unchanged.

| Change | Retained negative regret |
|---|---|
| an opponent plan added | **stays exact**: the plan had zero probability in every past iterate, so past own gains are unchanged |
| a searcher plan added | the other entries stay exact; the new action needs a completion (a BR), and has no history |
| entry ranges changed | **stale** (C5 F102: 6 retained negatives become positive under replay in KP13) |
| continuation evaluation replaced | **stale** (C5 F101: 2 flips) |
| frontier expanded / gadget changed | invalid (transport cases F/G) |
| game version changed | invalid |

The checkpoint records ν and the schedule but not a game, range or evaluation version. Nothing in this stage consumes
the statistic, so nothing can act on a stale one. S10d′.2 must tag it with the versions C5 §6 lists before using it.

**It is never used for policy in this stage.** Every policy-relevant read goes through [R̃]₊, and the parity above is
the proof. What ν does:
* ν changes only the negative part. Compare the Leduc minima, −72 at ν = 1 against −0.98 at ν = ½.
* ν cannot change play.

## 6. Overhead with pruning disabled

### Memory

The persistent extra state is **0 bytes per row**: the signed regret replaces the clipped regret in the same array.

| Game | Rows × width | Strategic state, A and C (bytes) | Alternative: separate negative array (bytes) |
|---|---|---|---|
| MP | 2 × 2 | 128 | +32 |
| RPS / RPS* | 2 × 3 | 192 | +48 |
| KP3 | 12 × 2 | 768 | +192 |
| KP13 | 52 × 2 | 3,328 | +832 |
| LP3 | 288 × 3 | 27,648 | +6,912 |
| LP13 | 5,148 × 3 | 494,208 | +123,552 |
| LD6 | 3,240 × 6 | 622,080 | +155,520 |
| Mia (61 keys, 33,012 regret entries) | — | 792,288 (x, y, rx, ry, ax, ay) | +264,096 |

The alternative would cost width × 8 bytes per row: +25% of the native strategic state, +33% for Mia.

Transient memory:

| Item | Size |
|---|---|
| guarded path | one row of [R̃]₊, width × 8 bytes (16–48 B) per call (`RetainedPredictionScratch`) |
| Mia | [R̃]₊ copies of rx and ry per `advance_retained` call: at most 1,512 doubles (12 KB) for the largest turn, freed at return, beside the control's own per-call vectors |
| snapshots and checkpoints | the same size as the control's |

### Runtime

**Setup**
* Release build (`gcc-release`, `-O3 -DNDEBUG -ffp-contract=off`), `nice -n 19`, one pinned core (`taskset -c 1`).
* Another agent's single-threaded job was running on a different core. Load average was about 1.2 on 4 cores; host
  details are in `bench_host.txt`.
* A and C were warmed for the same number of rounds from uniform: 64, or 8 for LD6. C therefore carries its negatives
  at the timed state:
  * KP3: 7;
  * KP13: 35;
  * LP3: about 260 of 672 legal coordinates;
  * LD6: about 800 of 4,427.

  The matrix games are at equilibrium from the uniform start and carry none, so their rows time the representation
  without a negative history.
* Each block copies the warm state (untimed) and times N rounds, with N chosen so that a block lasts about 0.2 s.
* Blocks ran in ABBA order (A C C A / C A A C), 9 repeats.
* The table reports the median and range of ns per unit, and the median and range of the per-repeat ratio C/A.

There are two scopes:
* `round`: one full iteration, traversal plus update for both seats, which is what an iteration costs;
* `update`: both seats' `apply_seat` alone on fixed feedback, which is the only code that differs.

Raw output: `results/s10d/retention/bench_retained.jsonl`. Tables: `results/s10d/retention/tabulate.py`.

| game | schedule | A ns/round median [min, max] | C ns/round median [min, max] | C/A median [min, max] |
|---|---|---|---|---|
| pennies | cfr+ | 114 [109, 123] | 112 [106, 122] | 0.988 [0.907, 1.058] |
| pennies | pdcfr+ | 162 [154, 201] | 159 [153, 214] | 0.993 [0.790, 1.094] |
| pennies | b-pdcfr+ | 187 [179, 210] | 189 [176, 210] | 1.014 [0.899, 1.118] |
| rps | cfr+ | 163 [160, 166] | 162 [160, 192] | 1.000 [0.964, 1.202] |
| rps | pdcfr+ | 215 [209, 233] | 224 [218, 239] | 1.021 [0.966, 1.133] |
| rps | b-pdcfr+ | 220 [213, 236] | 229 [223, 276] | 1.054 [1.015, 1.168] |
| perturbed | cfr+ | 161 [158, 166] | 166 [165, 173] | 1.042 [1.006, 1.065] |
| perturbed | pdcfr+ | 218 [215, 251] | 220 [217, 288] | 1.020 [0.875, 1.319] |
| perturbed | b-pdcfr+ | 225 [210, 244] | 225 [220, 233] | 1.019 [0.939, 1.081] |
| kuhn | cfr+ | 814 [782, 844] | 819 [768, 882] | 0.985 [0.952, 1.083] |
| kuhn | pdcfr+ | 906 [853, 1051] | 888 [857, 999] | 0.990 [0.822, 1.100] |
| kuhn | b-pdcfr+ | 816 [799, 945] | 806 [789, 970] | 0.985 [0.853, 1.214] |
| kuhn13 | cfr+ | 16870 [16146, 18032] | 15845 [15617, 16311] | 0.946 [0.877, 1.001] |
| kuhn13 | pdcfr+ | 15976 [15413, 19939] | 17160 [15700, 18682] | 1.029 [0.866, 1.185] |
| kuhn13 | b-pdcfr+ | 13550 [13154, 14038] | 12774 [12483, 13890] | 0.956 [0.908, 1.045] |
| leduc | cfr+ | 25475 [24441, 27053] | 27486 [26044, 28364] | 1.075 [1.023, 1.138] |
| leduc | pdcfr+ | 24675 [23966, 28841] | 25379 [24186, 29228] | 1.026 [0.915, 1.185] |
| leduc | b-pdcfr+ | 22204 [21523, 24649] | 22588 [22116, 25499] | 1.017 [0.921, 1.122] |
| ld6 | cfr+ | 21117752 [20516517, 22493626] | 21430794 [20610350, 22987744] | 1.013 [0.916, 1.080] |
| ld6 | pdcfr+ | 21044308 [20418636, 23712536] | 20842666 [20699916, 22831997] | 1.001 [0.875, 1.100] |
| ld6 | b-pdcfr+ | 20792924 [20290050, 22058352] | 20756716 [20424963, 22422548] | 0.999 [0.943, 1.049] |
| mia-turn-3x20 | cfr+ | 7735 [7251, 9874] | 8992 [8319, 10865] | 1.163 [0.878, 1.405] |
| mia-turn-3x20 | pdcfr+ | 7244 [7115, 7500] | 8450 [8344, 8834] | 1.167 [1.145, 1.193] |
| mia-turn-3x20 | b | 8299 [8001, 9204] | 9717 [9292, 10743] | 1.167 [1.068, 1.332] |

| game | schedule | A ns/update median [min, max] | C ns/update median [min, max] | C/A median [min, max] |
|---|---|---|---|---|
| pennies | cfr+ | 27 [25, 35] | 28 [26, 42] | 1.037 [0.888, 1.177] |
| pennies | pdcfr+ | 85 [80, 105] | 87 [78, 97] | 0.982 [0.871, 1.150] |
| rps | cfr+ | 31 [29, 43] | 31 [29, 44] | 0.988 [0.727, 1.444] |
| rps | pdcfr+ | 90 [84, 109] | 86 [85, 94] | 0.973 [0.787, 1.058] |
| perturbed | cfr+ | 31 [30, 32] | 39 [39, 41] | 1.309 [1.242, 1.345] |
| perturbed | pdcfr+ | 87 [85, 96] | 88 [87, 100] | 1.020 [0.985, 1.096] |
| kuhn | cfr+ | 195 [187, 222] | 196 [186, 200] | 0.985 [0.858, 1.063] |
| kuhn | pdcfr+ | 234 [225, 245] | 236 [229, 275] | 1.013 [0.954, 1.145] |
| kuhn13 | cfr+ | 817 [799, 890] | 814 [779, 842] | 0.991 [0.895, 1.046] |
| kuhn13 | pdcfr+ | 895 [872, 950] | 864 [847, 933] | 0.971 [0.937, 1.027] |
| leduc | cfr+ | 3870 [3683, 3983] | 4476 [4329, 4618] | 1.163 [1.139, 1.190] |
| leduc | pdcfr+ | 4440 [3970, 4778] | 4906 [4583, 5728] | 1.115 [1.022, 1.379] |
| ld6 | cfr+ | 34970 [30855, 37755] | 32470 [31080, 38103] | 0.928 [0.860, 1.079] |
| ld6 | pdcfr+ | 32943 [32451, 33077] | 28799 [28196, 30061] | 0.880 [0.854, 0.911] |

**Reading.**
* *Per iteration, tree games:* the ratio medians are 0.95–1.08 (KP3 0.99, KP13 0.95–1.03, LP3 1.02–1.08,
  LD6 1.00–1.01). Almost every range contains 1; LP3 CFR+ (1.02–1.14) is the exception. The update is a small share
  of a round there, and the traversal is unchanged.
* *Per iteration, matrix games:* the ratio medians are 0.99–1.05.
* *Update alone:*
  * LP3 costs **+12% to +16%**, with ranges excluding 1.
  * RPS* CFR+ costs **+31%**, on a 30 ns update.
  * The others are within noise.
  * LD6's update measured *faster* in C (0.88–0.93). That is not a real speedup: the arithmetic per coordinate is
    the control's plus one more comparison. It is most likely code-layout noise and is not claimed.
* *Mia turn (3 × 20):* the medians are **+16% to +17% per round** in all three modes. The PDCFR+ range is 1.15–1.19. Mia's round is linear in the table with no tree
  traversal, so the extra regret pass and the [R̃]₊ copies are a visible share.
* *Branch-free variant:* a select-based `retain` (`bench_retained_select_variant.jsonl`) did not change the picture:
  LP3 update +14–19%, Mia +15–17%. The simpler branching form was kept.

**Conclusion.** Retention is free in memory. With pruning disabled it costs:
* a few per cent per iteration in the tree games, at the noise floor;
* up to +16% of the update kernel;
* about +16% of a Mia round.

With pruning disabled the retained information has **no return**: no work is skipped, and play is bitwise unchanged.
The economic case rests entirely on the S10d′.2 pruning study, which is not done here. No speedup is claimed.

## 7. Limitations

* Pruning is not implemented. The retained information has **no return yet**. Any economic case rests on the S10d′.2
  pruning study.
* LP13 R-PDCFR+ is N/A on this base (§4, note 1).
* Guard coverage is thin in real games (14 interventions in 36,384 rounds; none on the Mia DAG). The paths are
  exercised and equal, but on few events.
* Mia rollback and the Python LP13 rollback use copy snapshots of the Python-side state. The native C++ path uses
  `RetainedSnapshot`.
* Floating-point parity assumes finite values; NaN handling differs (§1).
* The retained checkpoint does not yet carry game, range or evaluation versions (§5).
