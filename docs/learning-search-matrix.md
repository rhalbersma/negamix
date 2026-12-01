# Learning × search scaling with frozen NNUE checkpoints

SPDX-License-Identifier: BSL-1.0

This milestone measures how much playing strength additional computation
buys along two independent axes:

* **neural training**: complete strategic training iterations of the NNUE;
* **decision-time search**: strategic refinement iterations with frozen
  network weights.

It covers the six-game ladder MP → RPS → RPS* → KP-3 → KP-13 → LP. It also
completes the practical-tolerance, recursive-allocation and Nash–Ivey studies
that the revised priorities requested. Gradient-based capacity scaling resumes
afterwards (Section 9).

SUMMARY

## 1. Protocol

**Budgets.** Training and search budgets are 0, 1, 2, 4, …, 1,024 iterations.
Each cell of a 12 × 12 matrix is the **exact exploitability of the complete
strategy actually deployed**, for both seats: half the sum of the two exact
best-response values. Units are BB/hand in Leduc and native payoff units
elsewhere. Where a pinned-root loss is reported, it is seat 0's root loss Δ,
computed by the exact LP oracle. The per-seat best-response values (one-sided
whole-strategy security) are archived in every cell as `r0` and `r1`.

**Training rows.**

* MP, RPS, RPS*, KP-3 and LP use Codex's width-64 analytic NNUE (PR #49
  architecture and projection; PR #50 recurrences). Two optimizers
  (predictive DCFR+ and CFR+) and two seeds (0, 42) are run.
* His trainer (`nnue_cfr_optimizer.train`, imported byte-for-byte) is run to
  horizons 1, 2, 4, … with its own exact resume, and the file saved at each
  horizon is kept (`matrix_checkpoints.py`). Iteration 0 is the seed's fresh
  network.
* KP-13 cannot use that learner, which is wired to three private types.
  `selfplay_net.analytic_fit` generalises Codex's analytic construction to T
  types: a separate low-rank belief sub-chart, plus his compensated
  belief-to-trunk coupling. The architecture, recurrences, width, seeds and
  conventions are otherwise identical (`matrix_generic.py`).
* The same generic pipeline reruns KP-3 and LP as a cross-check against
  Codex's learner (§2.5).
* Each training iteration is one exact CFR-family update of the network's
  own play plus one analytic projection.

**Search families (columns).** The network is frozen and search state is
discarded after the decision.

| family | what is deployed | certified |
|---|---|---|
| `cfr+`, `pdcfr+` | average of a full-width search from the blueprint (blueprint as first behaviour, regret pseudomass 0.1, fresh clocks: the "fresh" lane of PR #50) | no |
| `cfr+-current` | current policy of that CFR+ search | no |
| `certified` | `cfr+` average, replacing each seat's strategy only if an exact best response certifies a smaller contribution | exact, per seat |
| `nested-d1`, `nested-d2` | PR #37 recursive nested search, regions of balanced depth 1 or 2, k CFR+ iterations per region invocation, blueprint continuation values at cutoffs | windows |
| `resume` | search warm-started from the network's **own stored optimizer state** (regret and average readouts, current predicted policy) with clocks continuing at t | no |
| `resume-certified` | `resume` average under exact per-seat certification | exact, per seat |

**Accounting.** All online work is charged in history visits:

* a full-width search iteration costs 4|H|;
* a certification best response costs 2|H|;
* nested search reports its own counters, including map construction and
  certification;
* a training iteration costs 7|H| plus one analytic projection (Codex's
  accounting).

Neural inference of the blueprint is one deployment pass per decision; it is
negligible next to search and recorded in the timings. Wall-clock time is
archived for every cell.

Search iterations are cheaper than training iterations because they need no
projection, and their cost recurs at every decision while training is
amortised. Combined-cost minima below must be read with that in mind.

## 2. The matrices

All numerical matrices are published as CSV in
`results/learning-search/matrices/`. The heatmaps, with iso-exploitability
contours at 10 mBB, 1 mBB, 100 µBB, 10 µBB and 1 µBB, are
`matrix-<game>-<method>.png`. The curves of exploitability against search work
per checkpoint, and against training per search budget, are
`curves-<game>.png`.

MATRIX_TABLES

### 2.1 How much search compensates for a less-trained network?

SUBST_1

### 2.2 How much training substitutes for search?

SUBST_2

### 2.3 Diminishing returns and economic cutoffs

SUBST_3

### 2.4 Do certification costs overwhelm refinement?

SUBST_4

### 2.5 Cross-check of the generic learner

CROSSCHECK

## 3. Practical tolerance and stopping (natural neural residuals)

TOLERANCE

## 4. Recursive allocation

ALLOCATION

## 5. Nash–Ivey adversarial search

IVEY

## 6. Gradient-training restart: accumulator initialisation

INIT

## 7. Negative results

NEGATIVE

## 8. Reproduction

REPRO

## 9. Next: gradient capacity scaling

NEXT
